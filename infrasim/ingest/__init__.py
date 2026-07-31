"""Ingest stage: parse heterogeneous inputs into normalized artifacts.

Artifact layout: <output_dir>/ingest/
  elements.json   — per-element metadata (guid, class, name, props, mesh ref)
  meshes.npz      — vertex/face arrays keyed by guid
  alignment.json  — sampled 3D centerlines
  terrain.npz     — DTM mesh
  fem/            — normalized FEM cases + loads
  ingest_report.json
"""

import json

import numpy as np

from infrasim.config import output_dir, resolve_path
from infrasim.manifest import StageRun


def run_ingest(cfg: dict, ifc=None, landxml=None, dxf=None) -> dict:
    data = cfg["data"]
    ifc_files = ifc if ifc is not None else data["ifc"]
    lx_files = landxml if landxml is not None else data["landxml"]
    dxf_files = dxf if dxf is not None else data["dxf_dtm"]
    mesh_files = data.get("mesh_json", [])

    out = output_dir(cfg) / "ingest"
    report = {"sources": [], "warnings": []}
    elements: list[dict] = []
    meshes: dict[str, np.ndarray] = {}

    inputs = [str(resolve_path(cfg, f)) for f in ifc_files + lx_files + dxf_files + mesh_files]
    with StageRun(out, "ingest", {"n_ifc": len(ifc_files), "n_landxml": len(lx_files),
                                  "n_dxf": len(dxf_files)}, inputs) as run:
        for f in ifc_files:
            from infrasim.ingest.ifc import parse_ifc

            els, ms, rep = parse_ifc(resolve_path(cfg, f))
            elements += els
            meshes.update(ms)
            report["sources"].append(rep)

        for f in mesh_files:
            from infrasim.ingest.meshjson import parse_mesh_json

            els, ms, rep = parse_mesh_json(resolve_path(cfg, f))
            elements += els
            meshes.update(ms)
            report["sources"].append(rep)

        alignments = []
        for f in lx_files:
            from infrasim.ingest.landxml import parse_landxml

            al, rep = parse_landxml(resolve_path(cfg, f))
            alignments += al
            report["sources"].append(rep)

        terrain = None
        for f in dxf_files:
            from infrasim.ingest.dxf import parse_dxf_dtm

            terrain, rep = parse_dxf_dtm(resolve_path(cfg, f))
            report["sources"].append(rep)

        fem_meta = None
        fem_cfg = data.get("fem_cases", {})
        if fem_cfg.get("dir"):
            from infrasim.ingest.fem import parse_fem_cases

            fem_meta, rep = parse_fem_cases(
                resolve_path(cfg, fem_cfg["dir"]),
                resolve_path(cfg, fem_cfg["loads_json"]) if fem_cfg.get("loads_json") else None,
                out / "fem",
            )
            report["sources"].append(rep)

        # write artifacts
        (out / "elements.json").write_text(json.dumps(elements, indent=1))
        run.add_output(out / "elements.json")
        if meshes:
            np.savez_compressed(out / "meshes.npz", **meshes)
            run.add_output(out / "meshes.npz")
        if alignments:
            (out / "alignment.json").write_text(json.dumps(alignments, indent=1))
            run.add_output(out / "alignment.json")
        if terrain is not None:
            np.savez_compressed(out / "terrain.npz", **terrain)
            run.add_output(out / "terrain.npz")

        report["n_elements"] = len(elements)
        (out / "ingest_report.json").write_text(json.dumps(report, indent=2))
        run.add_output(out / "ingest_report.json")
        run.meta["n_elements"] = len(elements)
        run.meta["has_fem"] = fem_meta is not None

    return {"n_elements": len(elements), "fem": fem_meta, "out": str(out)}
