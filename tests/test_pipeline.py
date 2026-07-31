"""Smoke tests for the InfraSim pipeline (no Isaac/GPU required for most)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BEAM = ROOT / "examples" / "simple_beam"


@pytest.fixture(scope="session")
def beam_example(tmp_path_factory):
    """Generate a small beam example in a temp dir and return its config path."""
    out = tmp_path_factory.mktemp("beam")
    subprocess.run([sys.executable, "-m", "infrasim.examples.simple_beam",
                    "--out", str(out), "--cases", "40"], cwd=ROOT, check=True)
    return out / "config.json"


def _run(cmd, cfg):
    r = subprocess.run([sys.executable, "-m", "infrasim.cli", *cmd,
                        "--config", str(cfg), "--json"],
                       cwd=cfg.parent, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.splitlines()[-1])


def test_config_defaults():
    from infrasim.config import load_config

    cfg = load_config(None)
    assert cfg["visualize"]["webapp"]["port"] == 8087
    assert cfg["train"]["model"]["type"] == "mlp"


def test_ingest_usd(beam_example):
    r = _run(["ingest"], beam_example)
    assert r["ok"] and r["result"]["n_elements"] == 1
    r = _run(["usd"], beam_example)
    assert r["ok"]
    assert (beam_example.parent / "artifacts" / "usd" / "scene.usda").exists()
    mesh = json.loads((beam_example.parent / "artifacts" / "usd" / "viewer_mesh.json").read_text())
    assert len(mesh["elements"]) == 1
    assert len(mesh["positions"]) > 0


def test_landxml_parser():
    from infrasim.ingest.landxml import parse_landxml

    sample = ROOT / "data" / "samples" / "road_alignment.xml"
    if not sample.exists():
        pytest.skip("landxml sample missing")
    al, rep = parse_landxml(sample)
    assert rep["type"] == "landxml"


def test_dxf_dtm():
    from infrasim.ingest.dxf import parse_dxf_dtm

    sample = ROOT / "data" / "samples" / "terrain_dtm.dxf"
    if not sample.exists():
        pytest.skip("dtm sample missing")
    terr, rep = parse_dxf_dtm(sample)
    assert terr["verts"].shape[1] == 3 and len(terr["faces"]) > 0


def test_scenario_timefn():
    from infrasim.simulate.scenario import eval_load, timeline_steps

    steps = timeline_steps({"t_start": 0, "t_end": 1, "dt": 0.5})
    assert steps == [0.0, 0.5, 1.0]
    lv = eval_load({"type": "moving_point", "position_x_of_t": "2*t",
                    "force_n": [0, 0, -1000], "time_fn": "const"}, 3.0)
    assert lv["position_x"] == 6.0 and lv["P"] == 1000.0


@pytest.mark.slow
def test_train_simulate(beam_example):
    """Full train+simulate (GPU/CPU torch). Marked slow."""
    _run(["ingest"], beam_example)
    _run(["usd"], beam_example)
    _run(["train", "build"], beam_example)
    # short fit for test speed
    cfg = json.loads(beam_example.read_text())
    cfg["train"]["fit"]["epochs"] = 60
    cfg["simulate"]["query_mapping"] = "beam_x"
    beam_example.write_text(json.dumps(cfg))
    _run(["train", "fit"], beam_example)
    ev = _run(["train", "eval"], beam_example)
    # smoke threshold: short 60-epoch/40-case fit; full run reaches R²≈0.998
    assert ev["result"]["r2_uz"] > 0.5
    sim = _run(["simulate"], beam_example)
    assert sim["result"]["max_abs_uz_m"] > 0
