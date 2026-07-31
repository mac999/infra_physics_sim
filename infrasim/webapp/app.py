"""Flask web app: visualization-first UI + pipeline control API."""

import json
import threading
import traceback
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from infrasim.config import output_dir

_status = {"stage": None, "state": "idle", "detail": "", "log": []}


def create_app(cfg: dict) -> Flask:
    static_dir = Path(__file__).parent / "static"
    app = Flask("infrasim", static_folder=str(static_dir), static_url_path="/static")
    out_root = output_dir(cfg)

    @app.get("/")
    def index():
        return send_from_directory(static_dir, "index.html")

    @app.get("/api/project")
    def project():
        scenarios = [s["name"] for s in cfg["simulate"]["scenarios"]]
        results = {}
        for name in scenarios:
            mf = out_root / "results" / name / "scenario_manifest.json"
            if mf.exists():
                results[name] = json.loads(mf.read_text())
        eval_rep = out_root / "train" / "eval_report.json"
        return jsonify({
            "name": cfg["project"]["name"],
            "theme": cfg["visualize"]["webapp"]["theme"],
            "scenarios": scenarios,
            "results": results,
            "deform_scale": cfg["simulate"]["deform_scale"],
            "eval": json.loads(eval_rep.read_text()) if eval_rep.exists() else None,
            "status": _status,
        })

    @app.get("/api/mesh")
    def mesh():
        f = out_root / "usd" / "viewer_mesh.json"
        if not f.exists():
            return jsonify({"error": "no mesh; run ingest+usd"}), 404
        return send_from_directory(f.parent, f.name)

    @app.get("/api/element/<guid>")
    def element(guid):
        els = json.loads((out_root / "ingest" / "elements.json").read_text())
        for el in els:
            if el["guid"] == guid:
                return jsonify(el)
        return jsonify({"error": "not found"}), 404

    @app.get("/api/results/<name>/step/<int:i>")
    def step(name, i):
        f = out_root / "results" / name / f"step_{i:04d}.npz"
        if not f.exists():
            return jsonify({"error": "no such step"}), 404
        u = np.load(f)["u"]
        return jsonify({"u": np.round(u, 7).flatten().tolist()})

    @app.post("/api/predict")
    def predict():
        """Quick probe: uz at query points for a given (position_x, P)."""
        import torch

        from infrasim.train.runner import load_model

        body = request.get_json(force=True)
        model, norm, card = load_model(cfg, out_root)
        pts = np.array(body.get("points", [[0, 0, 0]]), dtype=np.float32)
        X = np.column_stack([pts, np.full(len(pts), float(body["position_x"])),
                             np.full(len(pts), float(body["P"]))])
        mu_x, sd_x = np.array(norm["mu_x"]), np.array(norm["sd_x"])
        mu_y, sd_y = np.array(norm["mu_y"]), np.array(norm["sd_y"])
        with torch.no_grad():
            u = model(torch.tensor((X - mu_x) / sd_x, dtype=torch.float32)).numpy() * sd_y + mu_y
        vr = card["valid_range"]
        extrap = not (vr["P"][0] <= float(body["P"]) <= vr["P"][1])
        return jsonify({"u": u.tolist(), "extrapolation": extrap})

    @app.post("/api/pipeline/<stage>")
    def pipeline(stage):
        if _status["state"] == "running":
            return jsonify({"error": "busy", "status": _status}), 409
        t = threading.Thread(target=_run_stage, args=(cfg, stage), daemon=True)
        t.start()
        return jsonify({"started": stage})

    @app.get("/api/status")
    def status():
        return jsonify(_status)

    @app.get("/api/report")
    def report():
        f = out_root / "report.md"
        return jsonify({"markdown": f.read_text() if f.exists() else "(no report yet)"})

    return app


def _run_stage(cfg, stage):
    _status.update({"stage": stage, "state": "running", "detail": "", "log": []})
    try:
        if stage == "ingest":
            from infrasim.ingest import run_ingest
            r = run_ingest(cfg)
        elif stage == "usd":
            from infrasim.usdbuild import run_usd
            r = run_usd(cfg)
        elif stage in ("train.build", "train.fit", "train.eval"):
            from infrasim.train.runner import run_train
            r = run_train(cfg, stage.split(".")[1])
        elif stage == "simulate":
            from infrasim.simulate.engine import run_simulate
            r = run_simulate(cfg)
        elif stage == "report":
            from infrasim.report import run_report
            r = run_report(cfg)
        else:
            raise ValueError(f"unknown stage {stage}")
        _status.update({"state": "done", "detail": json.dumps(r, default=str)[:2000]})
    except Exception:  # noqa: BLE001
        _status.update({"state": "error", "detail": traceback.format_exc()[-2000:]})


def run_serve(cfg: dict):
    app = create_app(cfg)
    w = cfg["visualize"]["webapp"]
    print(f"[infrasim] serving on http://{w['host']}:{w['port']}")
    app.run(host=w["host"], port=w["port"], debug=False)
    return {"served": True}
