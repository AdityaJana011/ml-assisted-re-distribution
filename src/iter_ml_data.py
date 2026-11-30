"""Synthetic training data for ML REDF reconstruction (ITER HXR monitor configuration).

Each sample: random REDF (one of the paper's families, random parameters and pitch)
-> rebuilt R_B (src/iter_hxr.py) with a random smooth efficiency perturbation
-> supervisor's D_det -> scale to a random total count -> drop bins < 1 count -> Poisson.

Families (Patel et al. 2023, fig. 16 / eqs. 8-11), parameter ranges widened around the paper's values:
  bump       A: exponential bulk + Gaussian bump (eq. 8)
  gaussian   B/C: Gaussian beam (eqs. 9-10), narrow to broad
  avalanche  D: analytic avalanche f(p_par, p_perp) (eq. 11), 2D in energy and pitch;
             the supervisor's avalanche case is reproduced by this form (log-residual median 3.5 %)

The efficiency perturbation (default +-5 %) stands in for the ~7 % mismatch between our
R_B and the supervisor's generator, so models do not overfit our exact operator.

EXPERIMENTAL: synthetic ITER configuration, not ADITYA-U.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.iter_hxr import (
    CASES,
    DEFAULT_PITCH_RAD,
    ME_MEV,
    calibrate_efficiency,
    extrapolate_low_energy,
    gyro_kernel,
    load_case,
    load_detector_response,
    redf_metrics,
)

FAMILIES = ("bump", "gaussian", "avalanche")
E_FINE = np.round(np.arange(0.1, 35.0 + 1e-9, 0.1), 10)  # generation grid (as supervisor)
PITCH_GRID = np.concatenate([[0.005], np.geomspace(0.01, 1.4, 31)])  # kernel pitch nodes, rad
METRIC_KEYS = ("E_max_MeV", "beam_energy_MeV_m3", "n_RE_m3", "I_RE_A")


@dataclass(frozen=True)
class GeneratorConfig:
    counts_range: tuple[float, float] = (1e3, 1e6)  # log-uniform total counts
    pitch_range: tuple[float, float] = (0.05, 0.25)  # rad, for 1D families
    eta_jitter: float = 0.05  # std of smooth log-efficiency perturbation
    family_probs: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)


class ForwardModel:
    """Precomputed pieces for fast sampling: kernels on (pitch node, E_FINE, k)."""

    def __init__(self) -> None:
        self.k, self.det = load_detector_response()
        cases = [load_case(n) for n in CASES]
        self.transport = calibrate_efficiency(cases)
        self.dk = np.gradient(self.k)
        self.kernels = np.stack([gyro_kernel(E_FINE, self.k, np.array([th])) for th in PITCH_GRID])
        self.t_rec = self.k.copy()  # reconstruction / target grid (paper: 256 bins, 0.5-30 MeV)
        dt = float(self.t_rec[1] - self.t_rec[0])
        self.rec_edges = np.concatenate([self.t_rec - dt / 2, [self.t_rec[-1] + dt / 2]])

    def pitch_weights_1d(self, theta: float) -> np.ndarray:
        """Linear interpolation weights of a single pitch on PITCH_GRID."""
        w = np.zeros(len(PITCH_GRID))
        j = int(np.clip(np.searchsorted(PITCH_GRID, theta) - 1, 0, len(PITCH_GRID) - 2))
        f = (theta - PITCH_GRID[j]) / (PITCH_GRID[j + 1] - PITCH_GRID[j])
        w[j], w[j + 1] = 1 - f, f
        return w

    def measured_rate(self, dens2d: np.ndarray, eta_scale: np.ndarray | None = None) -> np.ndarray:
        """``dens2d[e, g]``: RE density per (E_FINE bin, pitch node). Returns counts/s per deposited bin."""
        photons = np.einsum("eg,gek->k", dens2d, self.kernels)
        eta = self.transport.eta if eta_scale is None else self.transport.eta * eta_scale
        return (photons * eta * self.dk) @ self.det

    def rebin_to_rec(self, density_fine: np.ndarray) -> np.ndarray:
        """Per-bin density on E_FINE (0.1 MeV bins) -> per-bin density on the 256-bin target grid."""
        cum = np.concatenate([[0.0], np.cumsum(density_fine)])
        edges = np.concatenate([[E_FINE[0] - 0.05], E_FINE + 0.05])
        return np.diff(np.interp(self.rec_edges, edges, cum))


# ---------------------------------------------------------------------------
# REDF families (all return density per E_FINE bin, any normalisation)
# ---------------------------------------------------------------------------


def redf_bump(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    t_bulk = rng.uniform(0.5, 3.0)
    e_switch = rng.uniform(3.0, 12.0)
    e_bump = e_switch + rng.uniform(0.5, 8.0)
    w_bump = rng.uniform(0.5, 3.0)
    ratio = np.exp(rng.uniform(np.log(0.05), np.log(5.0)))
    # paper eq. 8: 2 exp(-E) below 6 MeV, exp(-(E-8)^2/2) above (t_bulk=1, e_switch=6, e_bump=8, ratio=0.5)
    e = E_FINE
    bulk = np.exp(-e / t_bulk)
    bump = ratio * np.exp(-((e - e_bump) ** 2) / (2 * w_bump**2))
    u = np.where(e < e_switch, bulk, bump)
    return u, dict(t_bulk=t_bulk, e_switch=e_switch, e_bump=e_bump, w_bump=w_bump, ratio=ratio)


def redf_gaussian(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    e0 = rng.uniform(1.0, 25.0)
    sigma = np.exp(rng.uniform(np.log(0.3), np.log(4.0)))
    return np.exp(-((E_FINE - e0) ** 2) / (2 * sigma**2)), dict(e0=e0, sigma=sigma)


def redf_avalanche_2d(e_hat: float, slope: float, e_max: float, s_p: float) -> np.ndarray:
    """Paper eq. 11 on (E_FINE, PITCH_GRID): density per (energy bin, pitch node).

    ``e_hat`` = (E/Ec - 1)/(1 + Zeff); ``slope`` = C_Z ln(Lambda) (momentum e-folding, m_e c);
    ``e_max`` sets p_max; ``s_p`` the cutoff width (m_e c).
    """
    p = np.sqrt((1 + E_FINE / ME_MEV) ** 2 - 1)
    gam = 1 + E_FINE / ME_MEV
    p_max = np.sqrt((1 + e_max / ME_MEV) ** 2 - 1)
    th = PITCH_GRID
    dth = np.gradient(th)
    pp, tt = np.meshgrid(p, th, indexing="ij")
    p_par = pp * np.cos(tt)
    p_perp = pp * np.sin(tt)
    with np.errstate(over="ignore"):
        f = (1 / p_par) * np.exp(-p_par / slope - e_hat * p_perp**2 / (2 * p_par)) / (np.exp((pp - p_max) / s_p) + 1)
    jac = 2 * np.pi * pp**2 * np.sin(tt) * (gam / p / ME_MEV)[:, None] * 0.1 * dth[None, :]
    return np.nan_to_num(f * jac)


def redf_avalanche(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    params = dict(
        e_hat=np.exp(rng.uniform(np.log(1.0), np.log(20.0))),
        slope=rng.uniform(10.0, 60.0),
        e_max=rng.uniform(5.0, 35.0),
        s_p=rng.uniform(0.5, 3.0),
    )
    return redf_avalanche_2d(**params), params


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def smooth_eta_perturbation(k: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """exp(sum of 4 broad Gaussians in log k) with log-amplitude std ``sigma``."""
    if sigma <= 0:
        return np.ones_like(k)
    lk = np.log(k)
    centres = np.linspace(lk.min(), lk.max(), 4)
    width = (lk.max() - lk.min()) / 3
    amps = rng.normal(0.0, sigma, len(centres))
    return np.exp(sum(a * np.exp(-((lk - c) ** 2) / (2 * width**2)) for a, c in zip(amps, centres)))


def target_metrics(fm: ForwardModel, density_fine: np.ndarray) -> dict:
    """Truth metrics, computed exactly as for reconstructions (0.5-30 MeV + constant extrapolation)."""
    e, n = extrapolate_low_energy(fm.t_rec, fm.rebin_to_rec(density_fine), 0.05)
    return redf_metrics(e, n)


def sample_one(fm: ForwardModel, cfg: GeneratorConfig, rng: np.random.Generator) -> dict:
    family = rng.choice(FAMILIES, p=cfg.family_probs)
    if family == "avalanche":
        dens2d, params = redf_avalanche(rng)
        pitch = float(np.average(PITCH_GRID, weights=dens2d.sum(0)))
    else:
        u, params = redf_bump(rng) if family == "bump" else redf_gaussian(rng)
        pitch = rng.uniform(*cfg.pitch_range)
        dens2d = u[:, None] * fm.pitch_weights_1d(pitch)[None, :]
    dens2d = dens2d / dens2d.sum()  # n_RE = 1 (shape only; scale is set by counts)
    density_fine = dens2d.sum(axis=1)

    rate = fm.measured_rate(dens2d, smooth_eta_perturbation(fm.k, cfg.eta_jitter, rng))
    n_counts = float(np.exp(rng.uniform(*np.log(cfg.counts_range))))
    lam = rate * n_counts / rate.sum()
    lam = np.where(lam >= 1.0, lam, 0.0)
    y = rng.poisson(lam).astype(np.float32)

    target = fm.rebin_to_rec(density_fine)
    return dict(
        y=y,
        live_time=n_counts / float(rate.sum()),  # converts counts/s per unit n_RE -> counts
        x_shape=(target / target.sum()).astype(np.float32),
        frac_in_range=float(target.sum()),  # fraction of REs inside 0.5-30 MeV
        counts=n_counts,
        pitch=pitch,
        family=family,
        params=params,
        metrics=target_metrics(fm, density_fine),
    )


def generate(fm: ForwardModel, n: int, seed: int, cfg: GeneratorConfig = GeneratorConfig()) -> dict:
    rng = np.random.default_rng(seed)
    rows = [sample_one(fm, cfg, rng) for _ in range(n)]
    return dict(
        y=np.stack([r["y"] for r in rows]),
        x_shape=np.stack([r["x_shape"] for r in rows]),
        frac_in_range=np.array([r["frac_in_range"] for r in rows]),
        counts=np.array([r["counts"] for r in rows]),
        live_time=np.array([r["live_time"] for r in rows]),
        pitch=np.array([r["pitch"] for r in rows]),
        family=np.array([r["family"] for r in rows]),
        params=np.array([repr(r["params"]) for r in rows]),
        **{f"true_{k}": np.array([r["metrics"][k] for r in rows]) for k in METRIC_KEYS},
        t_rec=fm.t_rec,
    )


def save_dataset(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
