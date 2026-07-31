"""Scenario <-> USD layer <-> JSON round-trip. Import-safe outside Isaac.

USD layout (source of truth):
  /World/Scenarios/<name>            (Scope) with customData: timeline, env
    /loads/<id>                      (Xform) with customData: load spec
      marker geometry (arrow)        added by the GUI ext; ignored here
"""

import json
from pathlib import Path


def scenario_to_dict(name: str, timeline: dict, loads: list[dict], env: dict) -> dict:
    return {"name": name, "timeline": timeline, "loads": loads, "env": env or {}}


def write_json(scenario: dict, path: Path):
    Path(path).write_text(json.dumps(scenario, indent=2))


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# ---- USD authoring (only imports pxr when actually called) ----

def write_usd_layer(scenario: dict, usd_path: Path, origin_offset=(0, 0, 0)):
    """Author the scenario as prims under /World/Scenarios/<name>."""
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(usd_path))
    root = f"/World/Scenarios/{_safe(scenario['name'])}"
    scope = UsdGeom.Scope.Define(stage, root).GetPrim()
    scope.SetCustomDataByKey("timeline", json.dumps(scenario["timeline"]))
    scope.SetCustomDataByKey("env", json.dumps(scenario.get("env", {})))
    for i, load in enumerate(scenario["loads"]):
        lp = UsdGeom.Xform.Define(stage, f"{root}/loads/load_{i}").GetPrim()
        lp.SetCustomDataByKey("load", json.dumps(load))
    stage.SetMetadata("customLayerData", {"infrasim_origin_offset": list(origin_offset)})
    stage.GetRootLayer().Save()
    return str(usd_path)


def read_usd_layer(usd_path: Path) -> dict:
    """Reconstruct the scenario dict from a scenario.usda layer."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(usd_path))
    for prim in stage.Traverse():
        if prim.GetPath().pathString.startswith("/World/Scenarios/") and prim.GetTypeName() == "Scope":
            name = prim.GetName()
            timeline = json.loads(prim.GetCustomDataByKey("timeline") or "{}")
            env = json.loads(prim.GetCustomDataByKey("env") or "{}")
            loads = []
            for child in prim.GetChildren():
                if child.GetName() == "loads":
                    for lp in child.GetChildren():
                        spec = lp.GetCustomDataByKey("load")
                        if spec:
                            loads.append(json.loads(spec))
            return scenario_to_dict(name, timeline, loads, env)
    raise ValueError(f"no scenario scope found in {usd_path}")


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in s)
