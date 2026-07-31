"""Surrogate models: MLP baseline and PINN (physics-residual regularized MLP)."""

import torch
import torch.nn as nn

ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: list[int], activation: str = "tanh"):
        super().__init__()
        act = ACT[activation]
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def physics_residual_beam(model, x_norm, stats, ei: float = 35e9 * 0.35):
    """Euler-Bernoulli residual EI * d4w/dx4 = 0 away from the load point.

    Sampled at random x along the span; 4th derivative via autograd.
    x_norm columns follow dataset FEATURES order: [x, y, z, load_pos_x, P].
    """
    mu_x, sd_x = stats
    x = x_norm.clone().requires_grad_(True)
    w = model(x)[:, 2:3]  # uz (normalized)
    g = w
    for _ in range(4):
        g = torch.autograd.grad(g.sum(), x, create_graph=True)[0][:, 0:1]
    # d4w/dx4 in normalized space; scale back: d4w/dx4_phys = g * sd_y/sd_x^4 — constant
    # factor irrelevant for a zero-target residual, so penalize normalized curvature directly.
    return (g ** 2).mean()


def make_model(cfg_model: dict, n_in: int, n_out: int) -> nn.Module:
    t = cfg_model["type"]
    if t in ("mlp", "pinn"):  # same net; pinn differs by loss
        return MLP(n_in, n_out, cfg_model["hidden"], cfg_model.get("activation", "tanh"))
    raise ValueError(f"unknown model type: {t}")
