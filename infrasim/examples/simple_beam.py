"""Generate the `simple_beam` example dataset.

A 20 m simply-supported box girder. "FEM" labels come from the Euler-Bernoulli
closed-form solution for a point load P at position a:

  w(x) = P*b*x*(L^2 - b^2 - x^2) / (6*L*E*I)          for x <= a  (b = L - a)
  w(x) = P*a*(L-x)*(2*L*x - a^2 - x^2) / (6*L*E*I)    for x >  a

Outputs under examples/simple_beam/: mesh JSON, FEM case CSVs, loads JSON,
config.json ready for the full pipeline.

Usage: python -m infrasim.examples.simple_beam [--out DIR] [--cases N]
"""

import argparse
import json
from pathlib import Path

import numpy as np

L = 20.0        # span (m)
E = 35e9        # concrete (Pa)
I = 0.35        # section inertia (m^4)
GUID = "GIRDER0000000000000001"
WIDTH, DEPTH = 3.0, 1.5
NX = 81         # nodes along span


def deflection(x, P, a):
    """Closed-form w(x) (downward positive magnitude, returned as -z)."""
    b = L - a
    w = np.where(
        x <= a,
        P * b * x * (L**2 - b**2 - x**2) / (6 * L * E * I),
        P * a * (L - x) * (2 * L * x - a**2 - x**2) / (6 * L * E * I),
    )
    return -w  # deflection in -z


def beam_mesh():
    """Box girder as a hex-strip mesh; vertex order stable for deformation mapping."""
    xs = np.linspace(0, L, NX)
    ys = np.array([-WIDTH / 2, WIDTH / 2])
    zs = np.array([-DEPTH, 0.0])
    verts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float32)
    # index helper: v(ix, iy, iz)
    def vid(ix, iy, iz):
        return ix * 4 + iy * 2 + iz

    faces = []
    for ix in range(NX - 1):
        for (a1, b1, c1, d1) in [
            (vid(ix, 0, 1), vid(ix + 1, 0, 1), vid(ix + 1, 1, 1), vid(ix, 1, 1)),  # top
            (vid(ix, 1, 0), vid(ix + 1, 1, 0), vid(ix + 1, 0, 0), vid(ix, 0, 0)),  # bottom
            (vid(ix, 0, 0), vid(ix + 1, 0, 0), vid(ix + 1, 0, 1), vid(ix, 0, 1)),  # -y side
            (vid(ix, 1, 1), vid(ix + 1, 1, 1), vid(ix + 1, 1, 0), vid(ix, 1, 0)),  # +y side
        ]:
            faces += [[a1, b1, c1], [a1, c1, d1]]
    # end caps
    faces += [[vid(0, 0, 0), vid(0, 0, 1), vid(0, 1, 1)], [vid(0, 0, 0), vid(0, 1, 1), vid(0, 1, 0)]]
    n = NX - 1
    faces += [[vid(n, 0, 0), vid(n, 1, 0), vid(n, 1, 1)], [vid(n, 0, 0), vid(n, 1, 1), vid(n, 0, 1)]]
    return verts, np.array(faces, dtype=np.int32)


def main(out_dir="examples/simple_beam", n_cases=200, seed=7):
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "fem").mkdir(parents=True, exist_ok=True)

    # mesh JSON (direct mesh input path)
    verts, faces = beam_mesh()
    mesh = {"elements": [{
        "guid": GUID, "class": "IfcBeam", "name": "Box girder 20m",
        "props": {"Pset_BeamCommon.Span": L, "Material.E_Pa": E, "Section.I_m4": I},
        "verts": verts.tolist(), "faces": faces.tolist(),
    }]}
    (out / "beam_mesh.json").write_text(json.dumps(mesh))

    # FEM cases: nodes along the top centerline
    xs = np.linspace(0, L, NX)
    cases = []
    for i in range(n_cases):
        P = float(rng.uniform(5e4, 5e5))     # 50 kN .. 500 kN
        a = float(rng.uniform(0.05 * L, 0.95 * L))
        w = deflection(xs, P, a)
        with open(out / "fem" / f"case_{i:04d}.csv", "w") as f:
            f.write("node_id,x,y,z,ux,uy,uz\n")
            for j, x in enumerate(xs):
                f.write(f"{j},{x:.4f},0,0,0,0,{w[j]:.8e}\n")
        cases.append({"id": f"{i:04d}",
                      "loads": [{"type": "point", "target_guid": GUID,
                                 "position_x": a, "force_n": [0, 0, -P]}],
                      "env": {}})
    (out / "load_cases.json").write_text(json.dumps({"cases": cases}, indent=1))

    # pipeline config
    config = {
        "project": {"name": "simple_beam", "output_dir": "artifacts"},
        "data": {
            "mesh_json": ["beam_mesh.json"],
            "fem_cases": {"dir": "fem", "loads_json": "load_cases.json"},
        },
        "train": {
            "model": {"type": "pinn", "hidden": [128, 128, 128]},
            "loss": {"lambda_physics": 0.05},
            "fit": {"epochs": 800, "lr": 1e-3, "batch_size": 8192},
            "registry_name": "simple_beam_deflection",
        },
        "simulate": {
            "engine": "surrogate",
            "model": "simple_beam_deflection:latest",
            "query_mapping": "beam_x",  # deflection is a function of station x only
            "deform_scale": 200.0,
            "scenarios": [{
                "name": "truck_pass",
                "timeline": {"t_start": 0.0, "t_end": 10.0, "dt": 0.2},
                "loads": [{
                    "type": "moving_point", "target_guid": GUID,
                    "position_x_of_t": "1.5 + 1.7*t", "force_n": [0, 0, -392000],
                    "time_fn": "const",
                }],
                "thresholds": {"deflection_limit_m": 0.05},
            }],
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"simple_beam example written to {out} ({n_cases} FEM cases)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/simple_beam")
    ap.add_argument("--cases", type=int, default=200)
    args = ap.parse_args()
    main(args.out, args.cases)
