"""Isaac Sim stages: headless RTX renders of the scene (+ deformed overlay).

Runs inside the current python (venv_sim) by booting SimulationApp on demand.
"""

import json
from pathlib import Path

import numpy as np

from infrasim.config import output_dir
from infrasim.manifest import StageRun


def run_visualize(cfg: dict, action: str, gui: bool = False, scenario: str | None = None) -> dict:
    if action == "render":
        return _render(cfg, gui=gui, scenario=scenario)
    if action == "animate":
        raise NotImplementedError("animation stage lands in M4")
    raise ValueError(action)


def run_author(cfg: dict) -> dict:
    """Launch Isaac Sim GUI with scene loaded and the InfraSim authoring extension."""
    import os
    from pathlib import Path

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    out_root = output_dir(cfg)
    scene = out_root / "usd" / "scene.usda"
    if not scene.exists():
        raise FileNotFoundError("run `infrasim usd` first")
    os.environ["INFRASIM_ARTIFACTS"] = str(out_root)

    ext_root = Path(__file__).resolve().parents[1] / "isaac_ext" / "exts"

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": False})
    try:
        import omni.kit.app
        import omni.usd

        mgr = omni.kit.app.get_app().get_extension_manager()
        mgr.add_path(str(ext_root))
        mgr.set_extension_enabled_immediate("infrasim.author", True)
        omni.usd.get_context().open_stage(str(scene))
        print("=== InfraSim authoring GUI ready ===", flush=True)
        while app.is_running():
            app.update()
    finally:
        app.close()
    return {"authored": True}


def _render(cfg, gui=False, scenario=None) -> dict:
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    out_root = output_dir(cfg)
    scene = out_root / "usd" / "scene.usda"
    if not scene.exists():
        raise FileNotFoundError("run `infrasim usd` first")
    out = out_root / "renders"
    rcfg = cfg["visualize"]["isaac"]["renders"]
    res = rcfg.get("resolution", [1600, 1000])

    from isaacsim.simulation_app import SimulationApp

    app = SimulationApp({"headless": not gui, "width": res[0], "height": res[1]})
    try:
        import omni.usd
        from isaacsim.core.utils.viewports import set_camera_view

        ctx = omni.usd.get_context()
        ctx.open_stage(str(scene))
        stage = ctx.get_stage()
        _add_lighting(stage)

        # optional deformation overlay: bake displaced points for max step
        overlay = None
        if scenario:
            try:
                overlay = _apply_deformation(cfg, out_root, stage, scenario)
            except Exception as e:  # noqa: BLE001 — render undeformed rather than abort
                import traceback
                print("[render] deformation overlay failed:", e, flush=True)
                traceback.print_exc()

        # scene bbox -> camera poses
        from pxr import Usd, UsdGeom

        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(
            stage.GetDefaultPrim()).ComputeAlignedBox()
        mn, mx = np.array(bbox.GetMin()), np.array(bbox.GetMax())
        # when a deformation overlay exists, frame on the responding elements
        if overlay and overlay.get("focus"):
            mn = np.array(overlay["focus"]["min"]) - 3.0
            mx = np.array(overlay["focus"]["max"]) + 3.0
        c = (mn + mx) / 2
        d = max(float(np.linalg.norm(mx - mn)), 1.0)

        # frame tight on the structure so thin members fill the view
        cams = {
            "top": ([c[0], c[1] - 0.01 * d, c[2] + d * 0.7], c),
            "front": ([c[0], c[1] - d * 0.7, c[2] + d * 0.1], c),
            "persp": ([c[0] + d * 0.45, c[1] - d * 0.5, c[2] + d * 0.32], c),
        }
        with StageRun(out, "visualize.render",
                      {"cameras": rcfg["cameras"], "resolution": res,
                       "scenario": scenario}) as run:
            out.mkdir(parents=True, exist_ok=True)
            for _ in range(30):  # let RTX settle
                app.update()
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

            vp = get_active_viewport()
            files = []
            for name in rcfg["cameras"]:
                eye, target = cams[name]
                set_camera_view(eye=list(map(float, eye)), target=list(map(float, target)))
                for _ in range(60):  # settle RTX for this view
                    app.update()
                f = out / f"{cfg['project']['name']}_{name}.png"
                if f.exists():
                    f.unlink()
                capture_viewport_to_file(vp, str(f))
                # capture is async: pump updates until the file lands on disk
                for _ in range(400):
                    app.update()
                    if f.exists() and f.stat().st_size > 0:
                        break
                files.append(str(f))
                run.add_output(f)
            run.meta = {"files": files, "deform_overlay": overlay}
        return {"files": files, "out": str(out)}
    finally:
        app.close()


def _apply_deformation(cfg, out_root, stage, scenario_name):
    """Displace mesh points by the scenario's max-deflection step + bake colormap."""
    res_dir = out_root / "results" / scenario_name
    manifest = json.loads((res_dir / "scenario_manifest.json").read_text())
    step = manifest["max_at_step"]
    u = np.load(res_dir / f"step_{step:04d}.npz")["u"]
    scale = manifest.get("deform_scale", 50.0)

    mesh_info = json.loads((out_root / "usd" / "viewer_mesh.json").read_text())
    from pxr import Gf, UsdGeom, Vt

    umax = float(np.abs(u[:, 2]).max()) or 1e-9
    focus_min, focus_max = None, None
    for el in mesh_info["elements"]:
        prim = _find_prim_by_guid(stage, el["guid"])
        if prim is None:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.array([[p[0], p[1], p[2]] for p in mesh.GetPointsAttr().Get()])
        seg = u[el["v_start"]:el["v_start"] + el["v_count"]]
        responded = bool(np.abs(seg[:, 2]).max() > 0.01 * umax)
        pts = pts + seg * scale
        mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts.tolist()])
        # colormap only elements that actually respond; others stay neutral
        try:
            if responded:
                cols = [Gf.Vec3f(*(float(c) for c in _viridis(float(abs(z)) / umax)))
                        for z in seg[:, 2]]
                mn, mx = pts.min(0), pts.max(0)
                focus_min = mn if focus_min is None else np.minimum(focus_min, mn)
                focus_max = mx if focus_max is None else np.maximum(focus_max, mx)
            else:
                cols = [Gf.Vec3f(0.72, 0.72, 0.72)] * len(pts)
            pv = mesh.CreateDisplayColorPrimvar("vertex")
            pv.Set(Vt.Vec3fArray(cols))
        except Exception as e:  # noqa: BLE001 — colormap is cosmetic, never fail the render
            print(f"[render] colormap skip for {el['guid']}: {e}", flush=True)
    focus = None
    if focus_min is not None:
        focus = {"min": focus_min.tolist(), "max": focus_max.tolist()}
    return {"step": step, "scale": scale, "focus": focus}


def _viridis(t):
    stops = [(0.267, 0.005, 0.329), (0.231, 0.322, 0.545), (0.128, 0.567, 0.551),
             (0.369, 0.789, 0.383), (0.993, 0.906, 0.144)]
    t = min(1.0, max(0.0, t)) * (len(stops) - 1)
    i = min(len(stops) - 2, int(t))
    f = t - i
    return tuple(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f for k in range(3))


def _add_lighting(stage):
    """Dome + key distant light so meshes are visible in RTX."""
    from pxr import Gf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(800.0)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(2500.0)
    key.CreateAngleAttr(1.5)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 20.0, 0.0))


def _find_prim_by_guid(stage, guid):
    for prim in stage.Traverse():
        if prim.GetCustomDataByKey("ifc_guid") == guid:
            return prim
    return None
