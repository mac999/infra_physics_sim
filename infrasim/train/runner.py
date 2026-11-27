"""Train module runner: build | fit | eval. Registry under <output_dir>/models/."""

import json
import time
from pathlib import Path

import numpy as np

from infrasim.config import output_dir
from infrasim.manifest import StageRun


def run_train(cfg: dict, action: str) -> dict:
    out_root = output_dir(cfg)
    if action == "build":
        from infrasim.train.dataset import build_dataset

        with StageRun(out_root / "train", "train.build", cfg["train"]["dataset"]) as run:
            card = build_dataset(out_root / "ingest", out_root / "train",
                                 split=cfg["train"]["dataset"]["split"],
                                 seed=cfg["train"]["fit"]["seed"])
            run.meta = card
        return card
    if action == "fit":
        return _fit(cfg, out_root)
    if action == "eval":
        return _eval(cfg, out_root)
    raise ValueError(action)


def _registry_dir(cfg, out_root) -> Path:
    name = cfg["train"]["registry_name"]
    d = out_root / "models" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fit(cfg, out_root) -> dict:
    import torch

    fit_cfg, model_cfg, loss_cfg = cfg["train"]["fit"], cfg["train"]["model"], cfg["train"]["loss"]
    torch.manual_seed(fit_cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ds = np.load(out_root / "train" / "dataset.npz")
    Xn = (ds["X"] - ds["mu_x"]) / ds["sd_x"]
    Yn = (ds["Y"] - ds["mu_y"]) / ds["sd_y"]
    X = torch.tensor(Xn, dtype=torch.float32, device=dev)
    Y = torch.tensor(Yn, dtype=torch.float32, device=dev)
    tr, va = torch.tensor(ds["train"], device=dev), torch.tensor(ds["val"], device=dev)

    from infrasim.train.models import make_model, physics_residual_beam

    model = make_model(model_cfg, X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=fit_cfg["lr"])
    lam_p = loss_cfg.get("lambda_physics", 0.0) if model_cfg["type"] == "pinn" else 0.0

    Xtr, Ytr = X[tr], Y[tr]
    n = len(Xtr)
    bs = min(fit_cfg["batch_size"], n)
    best, best_state, patience_left = float("inf"), None, fit_cfg.get("patience", 50)
    hist = []
    t0 = time.time()

    with StageRun(out_root / "train", "train.fit",
                  {"model": model_cfg, "fit": fit_cfg, "loss": loss_cfg, "device": dev}) as run:
        for epoch in range(fit_cfg["epochs"]):
            model.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb, yb = Xtr[idx], Ytr[idx]
                pred = model(xb)
                loss = torch.nn.functional.mse_loss(pred, yb)
                if lam_p > 0:
                    loss = loss + lam_p * physics_residual_beam(
                        model, xb, (ds["mu_x"], ds["sd_x"]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            model.eval()
            with torch.no_grad():
                vl = torch.nn.functional.mse_loss(model(X[va]), Y[va]).item()
            hist.append({"epoch": epoch, "train_loss": tot / n, "val_loss": vl})
            if vl < best - 1e-7:
                best, patience_left = vl, fit_cfg.get("patience", 50)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        model.load_state_dict(best_state)

        reg = _registry_dir(cfg, out_root)
        version = time.strftime("%Y%m%d_%H%M%S")
        vd = reg / version
        vd.mkdir()
        torch.save({"state_dict": model.state_dict(), "model_cfg": model_cfg,
                    "norm": {k: ds[k].tolist() for k in ("mu_x", "sd_x", "mu_y", "sd_y")}},
                   vd / "checkpoint.pt")
        card = {
            "name": cfg["train"]["registry_name"], "version": version,
            "model": model_cfg, "loss": loss_cfg,
            "epochs_run": len(hist), "best_val_loss": best,
            "elapsed_s": round(time.time() - t0, 1), "device": dev,
            "features": json.loads((out_root / "train" / "dataset_card.json").read_text())["features"],
            "valid_range": json.loads((out_root / "train" / "dataset_card.json").read_text())["valid_range"],
        }
        (vd / "model_card.json").write_text(json.dumps(card, indent=2))
        (reg / "latest").write_text(version)
        (out_root / "train" / "fit_history.json").write_text(json.dumps(hist))
        run.meta = {"version": version, "best_val_loss": best, "epochs": len(hist)}
    return card


def load_model(cfg, out_root, ref: str | None = None):
    """Resolve 'name:version|latest' -> (torch model, norm stats, card)."""
    import torch

    ref = ref or cfg["simulate"]["model"] or f"{cfg['train']['registry_name']}:latest"
    name, _, ver = ref.partition(":")
    reg = out_root / "models" / name
    if ver in ("", "latest"):
        ver = (reg / "latest").read_text().strip()
    vd = reg / ver
    ckpt = torch.load(vd / "checkpoint.pt", map_location="cpu", weights_only=False)
    from infrasim.train.models import make_model

    n_in = len(ckpt["norm"]["mu_x"])
    n_out = len(ckpt["norm"]["mu_y"])
    model = make_model(ckpt["model_cfg"], n_in, n_out)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    card = json.loads((vd / "model_card.json").read_text())
    return model, ckpt["norm"], card


def _eval(cfg, out_root) -> dict:
    import torch

    ds = np.load(out_root / "train" / "dataset.npz")
    model, norm, card = load_model(cfg, out_root, f"{cfg['train']['registry_name']}:latest")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    te = ds["test"]
    Xn = torch.tensor((ds["X"][te] - ds["mu_x"]) / ds["sd_x"],
                     dtype=torch.float32, device=dev)
    with torch.no_grad():
        pred = model(Xn).cpu().numpy() * ds["sd_y"] + ds["mu_y"]
    true = ds["Y"][te]

    err = pred - true
    metrics = {
        "n_test_rows": int(te.sum()),
        "mae_m": {c: float(np.abs(err[:, i]).mean()) for i, c in enumerate(("ux", "uy", "uz"))},
        "rmse_uz_m": float(np.sqrt((err[:, 2] ** 2).mean())),
        "max_deflection_err_pct": float(
            100 * np.abs(err[:, 2]).max() / (np.abs(true[:, 2]).max() + 1e-12)),
        "r2_uz": float(1 - (err[:, 2] ** 2).sum() /
                       (((true[:, 2] - true[:, 2].mean()) ** 2).sum() + 1e-12)),
    }
    with StageRun(out_root / "train", "train.eval", {"model": card["version"]}) as run:
        (out_root / "train" / "eval_report.json").write_text(json.dumps(metrics, indent=2))
        run.meta = metrics
    return metrics
