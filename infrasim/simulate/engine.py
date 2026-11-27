"""Scenario execution engines. v1: surrogate (batch inference) and fem_replay."""

import json
from pathlib import Path

import numpy as np

from infrasim.config import output_dir
from infrasim.manifest import StageRun
from infrasim.simulate.scenario import eval_load, pick_scenario, timeline_steps


def run_simulate(cfg: dict, scenario_name: str | None = None) -> dict:
    out_root = output_dir(cfg)
    sc = pick_scenario(cfg, scenario_name)
    engine = cfg["simulate"]["engine"]
    out = out_root / "results" / sc["name"]

    mesh = json.loads((out_root / "usd" / "viewer_mesh.json").read_text())
    query = np.array(mesh["positions"], dtype=np.float64).reshape(-1, 3)
    # viewer coords are origin-offset; surrogate features live in the source frame
    query = query + np.array(mesh.get("origin_offset", [0, 0, 0]), dtype=np.float64)

    steps = timeline_steps(sc["timeline"])
    with StageRun(out, "simulate", {"engine": engine, "scenario": sc["name"],
                                    "n_steps": len(steps)}) as run:
        if engine == "surrogate":
            fields, warn, spatial_out = _surrogate(cfg, out_root, sc, steps, query, mesh)
        elif engine == "fem_replay":
            raise NotImplementedError("fem_replay lands with real FEM scenario data")
        else:
            raise ValueError(f"unknown engine: {engine}")

        max_abs, max_step = 0.0, 0
        for i, u in enumerate(fields):
            np.savez_compressed(out / f"step_{i:04d}.npz", u=u.astype(np.float32))
            m = float(np.abs(u[:, 2]).max())
            if m > max_abs:
                max_abs, max_step = m, i

        limit = sc.get("thresholds", {}).get("deflection_limit_m")
        summary = {
            "scenario": sc["name"], "engine": engine,
            "steps": steps, "n_query_points": int(len(query)),
            "max_abs_uz_m": max_abs, "max_at_step": max_step,
            "threshold_m": limit,
            "pass": bool(limit is None or max_abs <= limit),
            "extrapolation_warnings": warn,
            "query_points_out_of_range": spatial_out,
            "deform_scale": cfg["simulate"]["deform_scale"],
        }
        (out / "scenario_manifest.json").write_text(json.dumps(summary, indent=2))
        run.meta = {k: summary[k] for k in ("max_abs_uz_m", "pass",
                                            "extrapolation_warnings",
                                            "query_points_out_of_range")}
    return summary


def _surrogate(cfg, out_root, sc, steps, query, mesh):
    import torch

    from infrasim.train.runner import load_model

    model, norm, card = load_model(cfg, out_root)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    mu_x = np.array(norm["mu_x"], dtype=np.float64)
    sd_x = np.array(norm["sd_x"], dtype=np.float64)
    mu_y = np.array(norm["mu_y"], dtype=np.float32)
    sd_y = np.array(norm["sd_y"], dtype=np.float32)
    vr = card["valid_range"]

    # Query mappings (beam kinematics: w depends on station along the span only):
    #  - beam_x: span along +x -> evaluate at (x, 0, 0)
    #  - axis_project: arbitrary span axis -> project each vertex onto the
    #    centerline defined by simulate.axis {origin, dir} and evaluate there.
    qmode = cfg["simulate"].get("query_mapping", "direct")
    qpts = query.copy()
    if qmode == "beam_x":
        qpts[:, 1] = 0.0
        qpts[:, 2] = 0.0
    elif qmode == "axis_project":
        ax = cfg["simulate"]["axis"]
        o = np.array(ax["origin"], dtype=np.float64)
        d = np.array(ax["dir"], dtype=np.float64)
        d = d / np.linalg.norm(d)
        s = (query - o) @ d  # station of each vertex
        qpts = o[None, :] + s[:, None] * d[None, :]

    # optional restriction: apply response only to targeted elements
    target_guids = set(cfg["simulate"].get("target_guids", []))
    mask = None
    if target_guids:
        mask = np.zeros(len(query), dtype=bool)
        for el in mesh["elements"]:
            if el["guid"] in target_guids:
                mask[el["v_start"]:el["v_start"] + el["v_count"]] = True

    # Spatial guard: query coordinates must lie in the trained range too,
    # otherwise the prediction is an extrapolation whatever the load is.
    # Only points whose response is kept are counted; points on untargeted
    # elements are zeroed later and their projection is meaningless.
    # Tolerance is geometric, not numerical: sub-mm deviations come from mesh
    # rounding and from features whose training range collapsed to a point.
    # Genuine extrapolation is metres away, so 1 mm is a safe floor.
    kept = qpts if mask is None else qpts[mask]
    bad = np.zeros(len(kept), dtype=bool)
    for i, f in enumerate(("x", "y", "z")):
        lo, hi = vr[f]
        tol = max((hi - lo) * 1e-4, 1e-3)
        bad |= (kept[:, i] < lo - tol) | (kept[:, i] > hi + tol)
    spatial_out = int(bad.sum())

    load = sc["loads"][0]  # v1: single load per scenario
    fields, warnings = [], 0
    for t in steps:
        lv = eval_load(load, t)
        X = np.column_stack([qpts,
                             np.full(len(qpts), lv["position_x"], dtype=np.float64),
                             np.full(len(qpts), lv["P"], dtype=np.float64)])
        # extrapolation guard against model_card valid ranges
        if not (vr["load_pos_x"][0] <= lv["position_x"] <= vr["load_pos_x"][1]
                and vr["P"][0] <= lv["P"] <= vr["P"][1]):
            warnings += 1
        with torch.no_grad():
            xn = torch.tensor((X - mu_x) / sd_x, dtype=torch.float32, device=dev)
            u = model(xn).cpu().numpy() * sd_y + mu_y
        u *= lv["sign"] * -1.0  # training labels are for downward loads
        if mask is not None:
            u[~mask] = 0.0
        fields.append(u)
    return fields, warnings, spatial_out
