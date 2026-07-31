"""FEM case ingestion.

Expected layout in `dir`:
  case_<id>.csv   columns: node_id,x,y,z,ux,uy,uz[,stress]
loads JSON: {"cases": [{"id": "<id>", "loads": [{...}], "env": {...}}, ...]}
Normalized output: <out>/cases.npz + cases_meta.json
"""

import csv
import json
from pathlib import Path

import numpy as np


def parse_fem_cases(fem_dir: Path, loads_json: Path | None, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(fem_dir).glob("case_*.csv"))
    if not files:
        raise ValueError(f"no case_*.csv files in {fem_dir}")

    loads_meta = {}
    if loads_json and Path(loads_json).exists():
        for c in json.loads(Path(loads_json).read_text())["cases"]:
            loads_meta[str(c["id"])] = c

    arrays, meta = {}, []
    for f in files:
        cid = f.stem.replace("case_", "")
        rows = list(csv.DictReader(open(f)))
        coords = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows],
                          dtype=np.float32)
        disp = np.array([[float(r["ux"]), float(r["uy"]), float(r["uz"])] for r in rows],
                        dtype=np.float32)
        arrays[f"{cid}_xyz"] = coords
        arrays[f"{cid}_u"] = disp
        meta.append({"id": cid, "n_nodes": len(rows),
                     "loads": loads_meta.get(cid, {}).get("loads", []),
                     "env": loads_meta.get(cid, {}).get("env", {})})

    np.savez_compressed(out / "cases.npz", **arrays)
    (out / "cases_meta.json").write_text(json.dumps(meta, indent=1))
    report = {"dir": str(fem_dir), "type": "fem", "n_cases": len(files),
              "labeled": sum(1 for m in meta if m["loads"])}
    return {"n_cases": len(files), "out": str(out)}, report
