"""Scenario round-trip: dict <-> JSON <-> USD layer (the GUI/headless contract)."""

import json

from infrasim.isaac_ext.scenario_io import (
    read_json,
    read_usd_layer,
    scenario_to_dict,
    write_json,
    write_usd_layer,
)

SC = scenario_to_dict(
    "authored_test",
    {"t_start": 0.0, "t_end": 2.0, "dt": 0.5},
    [{"type": "point", "target_guid": "GUID123", "position_x": 4.0,
      "force_n": [0.0, 0.0, -100000.0], "time_fn": "const"}],
    {"delta_t_celsius": 5.0},
)


def test_json_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    write_json(SC, p)
    got = read_json(p)
    assert got == SC


def test_usd_roundtrip(tmp_path):
    p = tmp_path / "s.usda"
    write_usd_layer(SC, p)
    got = read_usd_layer(p)
    assert got["name"] == SC["name"]
    assert got["timeline"] == SC["timeline"]
    assert got["env"] == SC["env"]
    assert len(got["loads"]) == 1
    assert got["loads"][0]["target_guid"] == "GUID123"


def test_authored_scenario_feeds_simulate_schema():
    """An authored scenario must match the fields simulate/scenario.py expects."""
    from infrasim.simulate.scenario import eval_load

    load = SC["loads"][0]
    lv = eval_load(load, 0.0)
    assert lv["P"] == 100000.0 and lv["position_x"] == 4.0
