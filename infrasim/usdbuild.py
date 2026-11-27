"""USD scene assembly + viewer mesh export.

Outputs: <output_dir>/usd/scene.usda (+ layer files), <output_dir>/usd/viewer_mesh.json
Viewer mesh keeps per-element vertex ranges stable so displacement fields map 1:1.
"""

import json

import numpy as np

from infrasim.config import output_dir
from infrasim.manifest import StageRun


def run_usd(cfg: dict) -> dict:
    out_root = output_dir(cfg)
    ing = out_root / "ingest"
    out = out_root / "usd"
    if not (ing / "elements.json").exists():
        raise FileNotFoundError("run `infrasim ingest` first")

    elements = json.loads((ing / "elements.json").read_text())
    meshes = np.load(ing / "meshes.npz") if (ing / "meshes.npz").exists() else {}
    meshes = dict(meshes)  # mutable copy

    # optional refinement: subdivide coarse meshes (e.g., 8-vertex IFC slabs) so
    # simulation fields have interior vertices to live on
    refine = cfg["data"]["usd"].get("refine", {})
    if refine.get("guids"):
        import trimesh

        max_edge = float(refine.get("max_edge", 1.0))
        for guid in refine["guids"]:
            vk, fk = f"{guid}_v", f"{guid}_f"
            if vk not in meshes:
                continue
            tm = trimesh.Trimesh(vertices=meshes[vk], faces=meshes[fk], process=False)
            v2, f2 = trimesh.remesh.subdivide_to_size(tm.vertices, tm.faces, max_edge)
            meshes[vk] = np.asarray(v2, dtype=np.float64)
            meshes[fk] = np.asarray(f2, dtype=np.int32)

    with StageRun(out, "usd", {"up_axis": cfg["data"]["usd"]["up_axis"]},
                  [str(ing / "elements.json")]) as run:
        # local-origin offset: center of all vertices (mandatory for projected CRS)
        allv = [meshes[f"{el['guid']}_v"] for el in elements if f"{el['guid']}_v" in meshes]
        offset = np.zeros(3) if not allv else np.concatenate(allv).mean(axis=0).astype(np.float64)
        offset[2] = 0.0  # keep true elevations

        scene_path = out / "scene.usda"
        _write_usd(scene_path, elements, meshes, offset, cfg)
        run.add_output(scene_path)

        viewer = _viewer_mesh(elements, meshes, offset)
        (out / "viewer_mesh.json").write_text(json.dumps(viewer))
        run.add_output(out / "viewer_mesh.json")
        run.meta["origin_offset"] = offset.tolist()

    return {"scene": str(scene_path), "origin_offset": offset.tolist(),
            "n_elements": len(elements)}


def _write_usd(path, elements, meshes, offset, cfg):
    from pxr import Gf, Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, cfg["data"]["usd"]["units_m"])
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetMetadata("customLayerData",
                      {"infrasim_origin_offset": Gf.Vec3d(*offset.tolist())})

    for el in elements:
        guid = el["guid"]
        vkey, fkey = f"{guid}_v", f"{guid}_f"
        if vkey not in meshes:
            continue
        verts = (meshes[vkey].astype(np.float64) - offset).astype(np.float32)
        faces = meshes[fkey]
        prim_path = f"/World/BIM/{_safe(el['class'])}/g_{_safe(guid)}"
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in verts.tolist()])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
        prim = mesh.GetPrim()
        prim.SetCustomDataByKey("ifc_guid", guid)
        prim.SetCustomDataByKey("ifc_class", el["class"])
        for k, v in list(el.get("props", {}).items())[:64]:
            prim.SetCustomDataByKey(f"pset:{k}", v)

    stage.GetRootLayer().Save()


def _viewer_mesh(elements, meshes, offset):
    """Concatenated mesh with per-element vertex ranges (stable ordering)."""
    verts, faces, ranges = [], [], []
    base = 0
    for el in elements:
        vkey, fkey = f"{el['guid']}_v", f"{el['guid']}_f"
        if vkey not in meshes:
            continue
        v = meshes[vkey].astype(np.float64) - offset
        f = meshes[fkey] + base
        ranges.append({"guid": el["guid"], "class": el["class"], "name": el["name"],
                       "v_start": base, "v_count": int(len(v))})
        base += len(v)
        verts.append(v)
        faces.append(f)
    return {
        "positions": np.concatenate(verts).astype(np.float32).round(5).flatten().tolist() if verts else [],
        "indices": np.concatenate(faces).flatten().tolist() if faces else [],
        "elements": ranges,
        "origin_offset": offset.tolist(),  # add back for source-frame queries
    }


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in s)
