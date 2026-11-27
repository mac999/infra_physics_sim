"""Config loading: defaults < config.json < CLI overrides."""

import copy
import json
from pathlib import Path

DEFAULTS = {
    "project": {"name": "untitled", "output_dir": "artifacts"},
    "data": {
        "ifc": [],
        "landxml": [],
        "dxf_dtm": [],
        "mesh_json": [],  # direct mesh input (supplementary path)
        "fem_cases": {"dir": "", "mapping": "", "loads_json": ""},
        "georef": {"crs": "", "origin_mode": "auto_center"},
        "usd": {"up_axis": "Z", "units_m": 1.0, "max_props_per_element": 0},
    },
    "train": {
        "dataset": {"query_points": "fem_nodes", "split": [0.8, 0.1, 0.1], "normalize": "zscore"},
        "model": {"type": "mlp", "hidden": [128, 128, 128], "activation": "tanh"},
        "loss": {"lambda_physics": 0.0, "lambda_bc": 0.0},
        "fit": {"epochs": 500, "lr": 1e-3, "batch_size": 4096, "seed": 42, "patience": 50},
        "registry_name": "model",
    },
    "simulate": {
        "engine": "surrogate",
        "model": "",
        "scenarios": [],
        "deform_scale": 50.0,
    },
    "visualize": {
        "isaac": {
            "headless": True,
            "renders": {"cameras": ["top", "front", "persp"], "resolution": [1600, 1000]},
            "animation": {"enabled": False, "fps": 30},
        },
        "webapp": {"host": "0.0.0.0", "port": 8087, "theme": "dark"},
    },
    "logging": {"level": "INFO"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        user = json.loads(p.read_text())
        cfg = _merge(cfg, user)
        cfg["_config_path"] = str(p.resolve())
        cfg["_config_dir"] = str(p.resolve().parent)
    else:
        cfg["_config_path"] = ""
        cfg["_config_dir"] = str(Path.cwd())
    return cfg


def resolve_path(cfg: dict, rel: str) -> Path:
    """Resolve a possibly-relative input path against the config dir."""
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_config_dir"]) / p


def output_dir(cfg: dict) -> Path:
    out = resolve_path(cfg, cfg["project"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    return out
