"""Train the ITER REDF U-Net (src/iter_ml_model.py) on data/processed/iter_ml/.

Usage: python scripts/iter_train_ml.py [--seeds 0 1 2 3 4] [--epochs 25]
Each seed is one ensemble member -> results/iter/ml/unet_seed{N}.pt (git-ignored).
EXPERIMENTAL: synthetic ITER configuration.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.iter_hxr import CASES, calibrate_efficiency, forward_operator, load_case, load_detector_response
from src.iter_ml_model import InputNormalizer, TrainConfig, UNet1D, loss_fn, save_checkpoint, scale_target

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "processed" / "iter_ml"
OUT = REPO / "results" / "iter" / "ml"


def nominal_operator() -> np.ndarray:
    """H at the reconstruction pitch (0.1 rad), our calibrated eta, counts/s per unit density."""
    k, det = load_detector_response()
    tm = calibrate_efficiency([load_case(n) for n in CASES])
    return forward_operator(k, tm, det)


def train_one(seed: int, epochs: int, h: np.ndarray, device: torch.device) -> Path:
    cfg = TrainConfig(seed=seed, epochs=epochs)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = np.load(DATA / "train.npz"), np.load(DATA / "val.npz")
    norm = InputNormalizer.fit(tr["y"])
    xt = torch.from_numpy(norm(tr["y"])).to(device)
    yt = torch.from_numpy(tr["y"]).to(device)
    tt = torch.from_numpy(tr["x_shape"]).to(device)
    xv = torch.from_numpy(norm(va["y"])).to(device)
    yv = torch.from_numpy(va["y"]).to(device)
    tv = torch.from_numpy(va["x_shape"]).to(device)
    st = torch.from_numpy(scale_target(tr["x_shape"], tr["y"], h, tr["live_time"], tr["frac_in_range"])).to(device)
    sv = torch.from_numpy(scale_target(va["x_shape"], va["y"], h, va["live_time"], va["frac_in_range"])).to(device)
    hd = torch.from_numpy(h.astype(np.float32)).to(device)

    model = UNet1D(base=cfg.base_channels, depth=cfg.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * int(np.ceil(len(xt) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    history = {"train": [], "val": [], "val_parts": []}
    best, best_state = np.inf, None
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        run = 0.0
        for i in range(0, len(xt), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            loss, _ = loss_fn(model(xt[idx]), tt[idx], yt[idx], hd, st[idx], cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl, parts = 0.0, {"kl": 0.0, "tail": 0.0, "phys": 0.0, "scale": 0.0}
            for i in range(0, len(xv), 1024):
                l, p = loss_fn(model(xv[i : i + 1024]), tv[i : i + 1024], yv[i : i + 1024], hd, sv[i : i + 1024], cfg)
                n = len(xv[i : i + 1024])
                vl += l.item() * n
                for key in parts:
                    parts[key] += p[key] * n
            vl /= len(xv)
            parts = {key: v / len(xv) for key, v in parts.items()}
        history["train"].append(run / len(xt))
        history["val"].append(vl)
        history["val_parts"].append(parts)
        if vl < best:
            best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"  seed {seed} epoch {ep + 1:3d} | train {run / len(xt):.4f} | val {vl:.4f} "
                  f"(kl {parts['kl']:.4f} tail {parts['tail']:.3f} phys {parts['phys']:.3f} scale {parts['scale']:.4f}) | {time.time() - t0:.0f}s")
    model.load_state_dict(best_state)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"unet_seed{seed}.pt"
    save_checkpoint(path, model.cpu(), norm, h, cfg, history)
    print(f"  saved {path} (best val {best:.4f})")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    h = nominal_operator()
    for s in args.seeds:
        train_one(s, args.epochs, h, device)


if __name__ == "__main__":
    main()
