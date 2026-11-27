"""Reproduce the coordinate-precision round-trip table (Table 1).

Runs the real pipeline (ingest -> usd -> re-read scene.usda via pxr) on a
synthetic slab translated to four coordinate magnitudes, and reports the
maximum 3D Euclidean vertex error between the source float64 vertices and
the world-space vertices reconstructed from the USD file (points + the
origin offset recorded in the usd stage manifest).

Two input variants per magnitude:
  after  - vertices written to mesh JSON at full float64 (current pipeline)
  before - vertices cast to float32 before the offset is subtracted,
           replicating the parse-time cast removed in commit 7dc3db6;
           the rest of the pipeline is identical

Usage:  python precision_roundtrip.py <workdir>
Writes <workdir>/precision_roundtrip.json and prints the table.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

MAGNITUDES = [1_000.0, 100_000.0, 200_000.0, 500_000.0]  # 2e5 ~ Korean TM easting


def slab_vertices():
    # 20 m x 5 m slab, 0.25 m grid. Sinusoidal jitter keeps every coordinate
    # a generic float: a plain grid step can be an exact multiple of the
    # float32 ULP at large magnitudes, which would hide the cast entirely.
    xs = np.arange(0.0, 20.0 + 1e-9, 0.25)
    ys = np.arange(0.0, 5.0 + 1e-9, 0.25)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gx = gx + 0.01 * np.sin(3.7 * gy + 0.3)
    gy = gy + 0.01 * np.cos(2.9 * gx + 0.7)
    gz = 0.3 * np.sin(gx / 3.0) + 0.1 * np.cos(gy / 1.5)
    v = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    nx, ny = len(xs), len(ys)
    f = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            f += [[a, a + ny, a + 1], [a + ny, a + ny + 1, a + 1]]
    return v, np.array(f, dtype=np.int32)


def run_case(work: Path, tag: str, verts: np.ndarray, faces: np.ndarray,
             reference: np.ndarray):
    case = work / tag
    case.mkdir(parents=True, exist_ok=True)
    mesh = {"elements": [{"guid": f"slab_{tag}", "class": "IfcSlab", "name": "slab",
                          "props": {}, "verts": verts.tolist(),
                          "faces": faces.tolist()}]}
    (case / "mesh.json").write_text(json.dumps(mesh))
    cfg = {"project": {"name": tag, "output_dir": "artifacts"},
           "data": {"mesh_json": ["mesh.json"]}}
    (case / "config.json").write_text(json.dumps(cfg))
    for stage in ("ingest", "usd"):
        subprocess.run([sys.executable, "-m", "infrasim.cli", stage,
                        "--config", "config.json"],
                       cwd=case, check=True, capture_output=True)
    manifest = json.loads((case / "artifacts" / "usd" / "manifest.json").read_text())
    offset = np.array(manifest["meta"]["origin_offset"], dtype=np.float64)

    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(case / "artifacts" / "usd" / "scene.usda"))
    pts = None
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    world = pts + offset
    return float(np.linalg.norm(world - reference, axis=1).max() * 1000.0)  # mm


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("precision_work")
    base_v, faces = slab_vertices()
    rows = []
    for mag in MAGNITUDES:
        src = base_v + np.array([mag, mag * 0.7, 0.0])
        after = run_case(work, f"after_{int(mag)}", src, faces, src)
        degraded = src.astype(np.float32).astype(np.float64)  # pre-fix parse cast
        # both variants are scored against the true float64 source
        before = run_case(work, f"before_{int(mag)}", degraded, faces, src)
        rows.append({"magnitude_m": mag, "vmax_mm_before": before,
                     "vmax_mm_after": after})
        print(f"{mag:>10.0f} m   before {before:10.4f} mm   after {after:8.4f} mm")
    out = {"metric": "max 3D Euclidean vertex error, source float64 vs "
                     "USD points + origin_offset",
           "geometry": "20x5 m slab, 0.25 m grid, sinusoidal jitter and relief",
           "rows": rows}
    (work / "precision_roundtrip.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
