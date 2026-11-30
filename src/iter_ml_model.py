"""ML REDF reconstruction model for the ITER HXR monitor (research code).

Model: 1D U-Net, measured counts y (256 deposited-energy bins) -> REDF shape p (256 RE-energy
bins, softmax, sums to 1) plus a scalar log-yield correction s.

Absolute scale: count matching through the nominal operator H (pitch 0.1 rad),
alpha = sum(y) / sum(H p), exactly as ML-EM conserves counts, times exp(s). The correction
is needed because the photon yield per electron seen at 90 deg depends strongly on the
pitch-angle spread (+3 % at 0.13 rad, +18 % at 0.23 rad, +74 % at 0.36 rad for avalanche
REDFs), which a fixed-pitch H cannot know. s is learned from the spectrum shape; it is the
training-prior estimate of that pitch effect, not a measured pitch.

Loss = KL(x || p)                      shape match
     + w_log * |log(p+eps) - log(x+eps)|  tails (E_RE^max depends on them)
     + w_phys * Poisson deviance of y under mu = alpha * H p   (physics consistency, H x ~ y)
     + w_scale * (s - s_true)^2,  s_true = log(true in-range density / count-matched density)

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
    epochs: int = 25
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    w_log: float = 0.05
    w_phys: float = 0.5
    log_eps: float = 1e-5
    w_scale: float = 1.0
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
        self.scale_head = nn.Sequential(nn.Linear(c * 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        c = c * 2
        for ch in reversed(chans):
            self.upconv.append(nn.ConvTranspose1d(c, ch, 2, stride=2))
            self.up.append(_block(ch * 2, ch))
            c = ch
        self.head = nn.Conv1d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (shape logits (B, N), log-yield correction (B,))."""
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = F.max_pool1d(x, 2)
        x = self.mid(x)
        log_yield = self.scale_head(x.mean(dim=2)).squeeze(1)
        for upc, blk, s in zip(self.upconv, self.up, reversed(skips)):
            x = blk(torch.cat([upc(x), s], dim=1))
        return self.head(x).squeeze(1), log_yield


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


def loss_fn(out, x, y, h, s_true, cfg: TrainConfig) -> tuple[torch.Tensor, dict]:
    """``out`` = model output (logits, log_yield); ``s_true`` = scale_target(...)."""
    logits, log_yield = out
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    kl = (x * (torch.log(x.clamp_min(1e-30)) - logp)).sum(1).mean()
    tail = (torch.log(p + cfg.log_eps) - torch.log(x + cfg.log_eps)).abs().mean()
    phys = physics_deviance(p, y, h)
    scale = ((log_yield - s_true) ** 2).mean()
    total = kl + cfg.w_log * tail + cfg.w_phys * phys + cfg.w_scale * scale
    return total, {"kl": kl.item(), "tail": tail.item(), "phys": phys.item(), "scale": scale.item()}


def absolute_density(
    p: np.ndarray, y: np.ndarray, h: np.ndarray, live_time: np.ndarray, log_yield: np.ndarray | None = None
) -> np.ndarray:
    """Shape -> RE density per bin (m^-3 for live_time in s; n_RE units for synthetic data).

    Count matching through ``h``; ``log_yield`` (if given) applies the learned pitch-yield correction.
    """
    hp = p @ h.T
    alpha = y.sum(1) / hp.sum(1).clip(1e-30, None) / np.asarray(live_time, float)
    if log_yield is not None:
        alpha = alpha * np.exp(np.asarray(log_yield, float))
    return p * alpha[:, None]


def scale_target(x_shape: np.ndarray, y: np.ndarray, h: np.ndarray, live_time: np.ndarray, frac_in_range: np.ndarray) -> np.ndarray:
    """log(true in-range density / density from count matching the TRUE shape through h)."""
    matched = absolute_density(x_shape, y, h, live_time).sum(1)
    return np.log(np.asarray(frac_in_range, float) / matched.clip(1e-30, None)).astype(np.float32)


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
def predict(models: list[UNet1D], norm: InputNormalizer, y: np.ndarray, device="cpu", batch: int = 512):
    """Ensemble predictions: shapes (n_models, n_samples, N) and log-yields (n_models, n_samples)."""
    xin = norm(y)
    shapes, yields = [], []
    for m in models:
        ps, ls = [], []
        for i in range(0, len(xin), batch):
            logits, ly = m(torch.from_numpy(xin[i : i + batch]).to(device))
            ps.append(F.softmax(logits, dim=1).cpu().numpy())
            ls.append(ly.cpu().numpy())
        shapes.append(np.concatenate(ps))
        yields.append(np.concatenate(ls))
    return np.stack(shapes), np.stack(yields)


def predict_shape(models: list[UNet1D], norm: InputNormalizer, y: np.ndarray, device="cpu", batch: int = 512) -> np.ndarray:
    """Ensemble shape predictions only, (n_models, n_samples, N)."""
    return predict(models, norm, y, device, batch)[0]
