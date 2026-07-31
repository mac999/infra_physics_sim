"""Dataset builder: (query point + load params) -> displacement labels.

Feature vector X per row: [x, y, z, P_total, load_x, load_y, load_z_dir...]
v1 supports single point-load cases: X = [x, y, z, load_pos_x, P].
Split is by FEM case to avoid leakage.
"""

import json
from pathlib import Path

import numpy as np

FEATURES = ["x", "y", "z", "load_pos_x", "P"]
LABELS = ["ux", "uy", "uz"]


def build_dataset(ingest_dir: Path, out: Path, split=(0.8, 0.1, 0.1), seed=42) -> dict:
    fem = ingest_dir / "fem"
    meta = json.loads((fem / "cases_meta.json").read_text())
    arrays = np.load(fem / "cases.npz")

    rows_x, rows_y, case_ids = [], [], []
    for m in meta:
        if not m["loads"]:
            continue
        load = m["loads"][0]  # v1: single point load per case
        P = abs(float(load["force_n"][2]))
        a = float(load.get("position_x", 0.0))
        xyz = arrays[f"{m['id']}_xyz"]
        u = arrays[f"{m['id']}_u"]
        feats = np.column_stack([xyz, np.full(len(xyz), a), np.full(len(xyz), P)])
        rows_x.append(feats)
        rows_y.append(u)
        case_ids.append(np.full(len(xyz), int(m["id"])))

    X = np.concatenate(rows_x).astype(np.float32)
    Y = np.concatenate(rows_y).astype(np.float32)
    cid = np.concatenate(case_ids)

    # case-level split
    rng = np.random.default_rng(seed)
    cases = np.unique(cid)
    rng.shuffle(cases)
    n_tr = int(len(cases) * split[0])
    n_va = int(len(cases) * split[1])
    sets = {"train": cases[:n_tr], "val": cases[n_tr:n_tr + n_va], "test": cases[n_tr + n_va:]}
    masks = {k: np.isin(cid, v) for k, v in sets.items()}

    # z-score normalization from train split only
    mu_x, sd_x = X[masks["train"]].mean(0), X[masks["train"]].std(0) + 1e-12
    mu_y, sd_y = Y[masks["train"]].mean(0), Y[masks["train"]].std(0) + 1e-12

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "dataset.npz",
        X=X, Y=Y, cid=cid,
        train=masks["train"], val=masks["val"], test=masks["test"],
        mu_x=mu_x, sd_x=sd_x, mu_y=mu_y, sd_y=sd_y,
    )
    card = {
        "features": FEATURES, "labels": LABELS,
        "n_rows": int(len(X)), "n_cases": int(len(cases)),
        "split_cases": {k: int(len(v)) for k, v in sets.items()},
        "valid_range": {f: [float(X[:, i].min()), float(X[:, i].max())]
                        for i, f in enumerate(FEATURES)},
        "normalize": "zscore",
    }
    (out / "dataset_card.json").write_text(json.dumps(card, indent=2))
    return card
