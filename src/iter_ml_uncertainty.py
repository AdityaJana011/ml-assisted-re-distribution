"""Calibrated uncertainty for ML REDF reconstruction (research code).

Two ingredients:
1. Predictive samples = ensemble members x Poisson resamples of the measured spectrum.
   The ensemble alone only measures model disagreement and ignored counting noise, so its
   +-2 sigma interval covered the truth in only ~53 % of test samples.
2. Split-conformal calibration on held-out validation data: for each metric, the
   nonconformity score z = |prediction - truth| / sigma; the interval is
   prediction +- q * sigma, with q the (1 - alpha) empirical quantile of z (finite-sample
   corrected). On data from the same generator this guarantees >= 1 - alpha coverage.
   On shifted data (e.g. the supervisor's generator) coverage is measured, not guaranteed.

Positive quantities (beam energy, n_RE, I_RE) are handled in log space, so intervals are
multiplicative. E_RE^max is handled linearly, with sigma floored at half a bin width.
Resampling an already noisy spectrum (y* ~ Poisson(y)) roughly doubles the noise variance;
conformal calibration corrects that scale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.iter_hxr import ITERReconConfig, extrapolate_low_energy, redf_metrics
from src.iter_ml_data import METRIC_KEYS
from src.iter_ml_model import absolute_density, predict

LOG_METRICS = ("beam_energy_MeV_m3", "n_RE_m3", "I_RE_A")


def predictive_samples(models, norm, h, y, live_time, n_resample: int = 8, seed: int = 0) -> np.ndarray:
    """Absolute RE density samples, shape (n_spectra, n_models * n_resample, N)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, np.float32)
    live_time = np.asarray(live_time, float)
    out = []
    for _ in range(n_resample):
        ys = rng.poisson(y).astype(np.float32)
        shapes, log_yields = predict(models, norm, ys)  # (M, n, N), (M, n)
        for j in range(len(models)):
            out.append(absolute_density(shapes[j], ys, h, live_time, log_yields[j]))
    return np.stack(out, axis=1)


def metric_samples(t: np.ndarray, samples: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for every sample, dict metric -> (n_spectra, S)."""
    e_floor = ITERReconConfig().e_floor_mev
    n, s, _ = samples.shape
    out = {k: np.zeros((n, s)) for k in METRIC_KEYS}
    for i in range(n):
        for j in range(s):
            e, d = extrapolate_low_energy(t, samples[i, j], e_floor)
            m = redf_metrics(e, d)
            for k in METRIC_KEYS:
                out[k][i, j] = m[k]
    return out


def _center_sigma(key: str, values: np.ndarray, bin_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Point estimate and spread per spectrum (log space for LOG_METRICS)."""
    if key in LOG_METRICS:
        lv = np.log(np.clip(values, 1e-300, None))
        return lv.mean(1), lv.std(1, ddof=1).clip(1e-3, None)
    return values.mean(1), np.sqrt(values.var(1, ddof=1) + (bin_width / 2) ** 2)


def _truth_value(key: str, truth: np.ndarray) -> np.ndarray:
    return np.log(truth) if key in LOG_METRICS else np.asarray(truth, float)


COUNT_EDGES = (1e4, 1e5)  # Mondrian strata on total recorded counts (observable)


def count_stratum(counts) -> np.ndarray:
    return np.searchsorted(np.asarray(COUNT_EDGES), np.asarray(counts, float), side="right")


@dataclass
class ConformalCalibration:
    """Mondrian split-conformal: one sigma multiplier per (metric, count stratum).

    A single global multiplier over-covered high-count spectra (99 % for E_max) and
    under-covered low-count ones (85 %); stratifying by the recorded counts fixes that.
    """

    alpha: float
    q: dict[str, list[float]]  # metric -> multiplier per count stratum
    bin_width: float

    def _q(self, key: str, counts) -> np.ndarray:
        return np.asarray(self.q[key])[count_stratum(counts)]

    def interval(self, key: str, values: np.ndarray, counts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(point, lower, upper) in physical units for each spectrum."""
        c, s = _center_sigma(key, values, self.bin_width)
        q = self._q(key, counts)
        lo, hi = c - q * s, c + q * s
        if key in LOG_METRICS:
            return np.exp(c), np.exp(lo), np.exp(hi)
        return c, lo, hi

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"alpha": self.alpha, "q": self.q, "bin_width": self.bin_width,
                                    "count_edges": list(COUNT_EDGES)}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ConformalCalibration":
        d = json.loads(Path(path).read_text())
        return cls(alpha=d["alpha"], q=d["q"], bin_width=d["bin_width"])


def _conformal_quantile(z: np.ndarray, alpha: float) -> float:
    n = len(z)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(z, level, method="higher"))


def fit_conformal(metrics: dict[str, np.ndarray], truth: dict[str, np.ndarray], counts, bin_width: float,
                  alpha: float = 0.05) -> ConformalCalibration:
    strata = count_stratum(counts)
    q = {}
    for key in METRIC_KEYS:
        c, s = _center_sigma(key, metrics[key], bin_width)
        z = np.abs(c - _truth_value(key, truth[key])) / s
        q[key] = [_conformal_quantile(z[strata == g], alpha) for g in range(len(COUNT_EDGES) + 1)]
    return ConformalCalibration(alpha=alpha, q=q, bin_width=bin_width)


def coverage(cal: ConformalCalibration, metrics: dict[str, np.ndarray], truth: dict[str, np.ndarray], counts,
             q_override: float | None = None) -> dict[str, float]:
    """Fraction of spectra whose truth lies inside the interval (q_override=2 gives raw +-2 sigma)."""
    out = {}
    for key in METRIC_KEYS:
        c, s = _center_sigma(key, metrics[key], cal.bin_width)
        q = cal._q(key, counts) if q_override is None else q_override
        out[key] = float(np.mean(np.abs(c - _truth_value(key, truth[key])) <= q * s))
    return out
