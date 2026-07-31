"""Scenario schema helpers: timeline, load time-functions, target resolution."""

import math

TIME_FNS = {
    "const": lambda t, p: 1.0,
    "ramp": lambda t, p: min(1.0, t / max(p.get("ramp_s", 1.0), 1e-9)),
    "pulse": lambda t, p: 1.0 if p.get("t0", 0) <= t <= p.get("t1", 1) else 0.0,
    "sine": lambda t, p: math.sin(2 * math.pi * p.get("hz", 1.0) * t),
}


def timeline_steps(tl: dict) -> list[float]:
    t0, t1, dt = tl.get("t_start", 0.0), tl.get("t_end", 1.0), tl.get("dt", 0.1)
    n = int(round((t1 - t0) / dt)) + 1
    return [round(t0 + i * dt, 9) for i in range(n)]


def eval_load(load: dict, t: float) -> dict:
    """Resolve a load spec at time t -> {position_x, P} (v1 point/moving_point)."""
    scale = TIME_FNS[load.get("time_fn", "const")](t, load)
    fz = load["force_n"][2] * scale
    if load["type"] == "moving_point":
        # position_x_of_t: simple arithmetic expression in t (trusted config input)
        x = eval(load["position_x_of_t"], {"__builtins__": {}}, {"t": t, "math": math})
    else:
        x = load.get("position_x", 0.0)
    return {"position_x": float(x), "P": abs(float(fz)), "sign": -1.0 if fz < 0 else 1.0}


def pick_scenario(cfg: dict, name: str | None) -> dict:
    scenarios = cfg["simulate"]["scenarios"]
    if not scenarios:
        raise ValueError("no scenarios defined in config")
    if name is None:
        return scenarios[0]
    for s in scenarios:
        if s["name"] == name:
            return s
    raise ValueError(f"scenario not found: {name}")
