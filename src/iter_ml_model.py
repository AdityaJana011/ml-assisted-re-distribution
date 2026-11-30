"""ML REDF reconstruction model for the ITER HXR monitor (research code).

Model: 1D U-Net, measured counts y (256 deposited-energy bins) -> REDF shape p (256 RE-energy
bins, softmax, sums to 1). Absolute scale is not learned: it follows from count matching
through the physical operator, alpha = sum(y) / sum(H p), exactly as ML-EM conserves counts.

Loss = KL(x || p)                      shape match
     + w_log * |log(p+eps) - log(x+eps)|  tails (E_RE^max depends on them)
     + w_phys * Poisson deviance of y under mu = alpha * H p   (physics consistency, H x ~ y)

EXPERIMENTAL / RESEARCH: not a production replacement for ML-EM (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrainConfig:
    base_channels: int = 16
    depth: int = 4
    epochs: int = 30
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    w_log: float = 0.05
    w_phys: float = 0.5
    log_eps: float = 1e-5
    seed: int = 0


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, 5, padding=2),
        nn.GroupNorm(8, c_out),
        nn.GELU(),
        nn.Conv1d(c_out, c_out, 5, padding=2),
        nn.GroupNorm(8, c_out),
        nn.GELU(),
    )


class UNet1D(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        chans = [base * 2**i for i in range(depth)]
        self.down = nn.ModuleList()
        c = in_ch
        for ch in chans:
            self.down.append(_block(c, ch))
            c = ch
        self.mid = _block(c, c * 2)
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        c = c * 2
        for ch in reversed(chans):
            self.upconv.append(nn.ConvTranspose1d(c, ch, 2, stride=2))
            self.up.append(_block(ch * 2, ch))
            c = ch
        self.head = nn.Conv1d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = F.max_pool1d(x, 2)
        x = self.mid(x)
        for upc, blk, s in zip(self.upconv, self.up, reversed(skips)):
            x = blk(torch.cat([upc(x), s], dim=1))
        return self.head(x).squeeze(1)  # logits (B, N)


class InputNormalizer:
    """log1p counts standardised per bin + count-normalised shape + log total counts."""

    def __init__(self, mu: np.ndarray, sd: np.ndarray):
        self.mu = np.asarray(mu, np.float32)
        self.sd = np.asarray(sd, np.float32)

    @classmethod
    def fit(cls, y: np.ndarray) -> "InputNormalizer":
        ly = np.log1p(y)
        return cls(ly.mean(0), ly.std(0) + 1e-3)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, np.float32)
        tot = y.sum(1, keepdims=True).clip(1.0, None)
        f1 = (np.log1p(y) - self.mu) / self.sd
        f2 = np.log1p(1e3 * y / tot) / np.log1p(1e3)
        f3 = np.broadcast_to((np.log10(tot) - 4.5) / 1.5, y.shape)
        return np.stack([f1, f2, f3], axis=1).astype(np.float32)


def physics_deviance(p: torch.Tensor, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Mean per-count Poisson deviance of y under mu = alpha H p (alpha from count matching)."""
    hp = p @ h.T  # (B, M)
    mu = hp * (y.sum(1, keepdim=True) / hp.sum(1, keepdim=True).clamp_min(1e-30))
    mu = mu.clamp_min(1e-12)
    term = torch.where(y > 0, y * torch.log(y.clamp_min(1e-12) / mu), torch.zeros_like(y)) - (y - mu)
    return (2 * term.sum(1) / y.sum(1).clamp_min(1.0)).mean()


def loss_fn(logits, x, y, h, cfg: TrainConfig) -> tuple[torch.Tensor, dict]:
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    kl = (x * (torch.log(x.clamp_min(1e-30)) - logp)).sum(1).mean()
    tail = (torch.log(p + cfg.log_eps) - torch.log(x + cfg.log_eps)).abs().mean()
    phys = physics_deviance(p, y, h)
    total = kl + cfg.w_log * tail + cfg.w_phys * phys
    return total, {"kl": kl.item(), "tail": tail.item(), "phys": phys.item()}


def absolute_density(p: np.ndarray, y: np.ndarray, h: np.ndarray, live_time: np.ndarray) -> np.ndarray:
    """Shape -> RE density per bin (m^-3 for live_time in s; n_RE units for synthetic data)."""
    hp = p @ h.T
    alpha = y.sum(1) / hp.sum(1).clip(1e-30, None)
    return p * (alpha / np.asarray(live_time, float))[:, None]


def save_checkpoint(path, model: UNet1D, norm: InputNormalizer, h: np.ndarray, cfg: TrainConfig, history: dict) -> None:
    torch.save(
        {"state_dict": model.state_dict(), "mu": norm.mu, "sd": norm.sd, "h": h, "cfg": asdict(cfg), "history": history},
        path,
    )


def load_checkpoint(path, device="cpu") -> tuple[UNet1D, InputNormalizer, np.ndarray, TrainConfig]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ck["cfg"])
    model = UNet1D(base=cfg.base_channels, depth=cfg.depth).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, InputNormalizer(ck["mu"], ck["sd"]), ck["h"], cfg


@torch.no_grad()
def predict_shape(models: list[UNet1D], norm: InputNormalizer, y: np.ndarray, device="cpu", batch: int = 512) -> np.ndarray:
    """Ensemble predictions, shape (n_models, n_samples, N)."""
    xin = norm(y)
    out = []
    for m in models:
        preds = []
        for i in range(0, len(xin), batch):
            preds.append(F.softmax(m(torch.from_numpy(xin[i : i + batch]).to(device)), dim=1).cpu().numpy())
        out.append(np.concatenate(preds))
    return np.stack(out)
