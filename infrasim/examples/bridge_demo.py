"""Generate the `bridge_demo` example: real Infra-Bridge.ifc + analytic FEM cases.

The road-river-bridge deck (IfcSlab) is treated as a simply-supported span along
its principal axis. FEM labels come from the Euler-Bernoulli closed form, with
nodes on the deck centerline in real source coordinates. The scenario applies a
moving load along that axis, restricted to the deck element (target_guids).

Usage: python -m infrasim.examples.bridge_demo [--out DIR] [--cases N]
"""

import argparse
import json
from pathlib import Path

import numpy as np

E = 35e9      # concrete (Pa)
I = 0.15      # effective deck inertia (m^4) — demo value
N_NODES = 61
DECK_NAME_HINT = "bridge deck"


def deflection(s, P, a, L):
    b = L - a
    w = np.where(
        s <= a,
        P * b * s * (L**2 - b**2 - s**2) / (6 * L * E * I),
        P * a * (L - s) * (2 * L * s - a**2 - s**2) / (6 * L * E * I),
    )
    return -w


def find_deck(ifc_path):
    """Parse the IFC and return (guid, centerline origin, unit axis, span L)."""
    from infrasim.ingest.ifc import parse_ifc

    elements, meshes, _ = parse_ifc(ifc_path)
    deck = next((el for el in elements if DECK_NAME_HINT in (el["name"] or "").lower()), None)
    if deck is None:
        raise ValueError(f"no element matching '{DECK_NAME_HINT}' in {ifc_path}")
    v = meshes[f"{deck['guid']}_v"].astype(np.float64)
    centroid = v.mean(axis=0)
    # principal axis in plan (PCA on xy)
    xy = v[:, :2] - centroid[:2]
    cov = xy.T @ xy
    w, vec = np.linalg.eigh(cov)
    d2 = vec[:, np.argmax(w)]
    axis = np.array([d2[0], d2[1], 0.0])
    axis /= np.linalg.norm(axis)
    s = (v - centroid) @ axis
    L = float(s.max() - s.min())
    origin = centroid + axis * float(s.min())  # station 0 at deck start
    origin[2] = float(v[:, 2].mean())
    return deck["guid"], origin, axis, L


def main(out_dir="examples/bridge_demo", n_cases=200, seed=11,
         ifc="data/samples/Infra-Bridge.ifc"):
    rng = np.random.default_rng(seed)
    root = Path(__file__).resolve().parents[2]
    out = Path(out_dir) if Path(out_dir).is_absolute() else root / out_dir
    (out / "fem").mkdir(parents=True, exist_ok=True)
    ifc_path = Path(ifc) if Path(ifc).is_absolute() else root / ifc

    guid, origin, axis, L = find_deck(ifc_path)
    print(f"deck {guid}: L={L:.2f} m, axis=({axis[0]:.3f},{axis[1]:.3f}), "
          f"origin=({origin[0]:.1f},{origin[1]:.1f},{origin[2]:.1f})")

    # FEM cases: nodes along the real deck centerline
    ss = np.linspace(0, L, N_NODES)
    nodes = origin[None, :] + ss[:, None] * axis[None, :]
    cases = []
    for i in range(n_cases):
        P = float(rng.uniform(5e4, 5e5))
        a = float(rng.uniform(0.05 * L, 0.95 * L))
        wz = deflection(ss, P, a, L)
        with open(out / "fem" / f"case_{i:04d}.csv", "w") as f:
            f.write("node_id,x,y,z,ux,uy,uz\n")
            for j in range(N_NODES):
                f.write(f"{j},{nodes[j,0]:.4f},{nodes[j,1]:.4f},{nodes[j,2]:.4f},"
                        f"0,0,{wz[j]:.8e}\n")
        cases.append({"id": f"{i:04d}",
                      "loads": [{"type": "point", "target_guid": guid,
                                 "position_x": a, "force_n": [0, 0, -P]}],
                      "env": {}})
    (out / "load_cases.json").write_text(json.dumps({"cases": cases}, indent=1))

    config = {
        "project": {"name": "bridge_demo", "output_dir": "../../output/bridge_demo"},
        "data": {
            "ifc": [str(ifc_path)],
            "fem_cases": {"dir": "fem", "loads_json": "load_cases.json"},
            "usd": {"refine": {"guids": [guid], "max_edge": 0.5}},
        },
        "train": {
            "model": {"type": "pinn", "hidden": [128, 128, 128]},
            "loss": {"lambda_physics": 0.05},
            "fit": {"epochs": 800, "lr": 1e-3, "batch_size": 8192},
            "registry_name": "bridge_deck_deflection",
        },
        "simulate": {
            "engine": "surrogate",
            "model": "bridge_deck_deflection:latest",
            "query_mapping": "axis_project",
            "axis": {"origin": origin.tolist(), "dir": axis.tolist(), "length": L},
            "target_guids": [guid],
            "deform_scale": 400.0,
            "scenarios": [{
                "name": "truck_pass",
                "timeline": {"t_start": 0.0, "t_end": 10.0, "dt": 0.2},
                "loads": [{
                    "type": "moving_point", "target_guid": guid,
                    "position_x_of_t": f"{0.06*L:.3f} + {0.088*L:.4f}*t",
                    "force_n": [0, 0, -392000], "time_fn": "const",
                }],
                "thresholds": {"deflection_limit_m": 0.05},
            }],
        },
        "visualize": {
            "isaac": {"headless": True,
                      "renders": {"cameras": ["top", "front", "persp"],
                                   "resolution": [1600, 1000]}},
            "webapp": {"host": "0.0.0.0", "port": 8088, "theme": "dark"},
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"bridge_demo written to {out} ({n_cases} FEM cases)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/bridge_demo")
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--ifc", default="data/samples/Infra-Bridge.ifc")
    args = ap.parse_args()
    main(args.out, args.cases, ifc=args.ifc)
