"""MLEM / Richardson-Lucy core used by the DeGaSum reconstruction.

References
----------
- Khilkevitch et al., Tech. Phys. Lett. 39(1), 63-67 (2013): MLEM with
  non-negativity, periodic smoothing, true-grid interpolation, narrowed DRF.
- Shevelev et al., Nucl. Fusion 53, 123004 (2013): DeGaSum details --
  initial guess, residual-stabilisation stopping rule, smoothing period
  l = 10-20 for discrete spectra (5-10 for continuous HXR spectra),
  Monte-Carlo uncertainty.

Mathematical notes
------------------
* The update ``x <- x / s * H^T (y / Hx)`` with ``s = H^T 1`` is the
  Shepp-Vardi ML-EM step. It increases the Poisson likelihood monotonically
  and conserves counts: ``sum_i s_i x_i = sum_j y_j`` after every step.
* Only channels in ``fit_mask`` enter the likelihood. Channels that were never
  measured (below the MCA discriminator, or beyond the MCA range when ``y`` is
  zero-padded) must be excluded, not treated as observed zeros.
* Periodic smoothing makes the iteration a heuristic regulariser (EMS-like);
  it no longer maximises the plain likelihood.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MLEMResult:
    x: np.ndarray
    chi2: np.ndarray
    relative_l2: np.ndarray | None
    n_iter_used: int
    residual_norm: np.ndarray | None = None
    fit_mask: np.ndarray | None = None


def smooth_121(values: np.ndarray) -> np.ndarray:
    """Three-point [1/4, 1/2, 1/4] smoothing with reflecting boundaries.

    Reflection (``v[-1] := v[0]``, ``v[n] := v[n-1]``) makes the operator
    count-conserving: ``smooth_121(v).sum() == v.sum()`` exactly, and it
    preserves constant vectors.
    """

    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"smooth_121 expects a 1-D vector, got shape {values.shape}")
    if len(values) < 2:
        return values.copy()

    padded = np.concatenate(([values[0]], values, [values[-1]]))
    return 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]


def data_region_mask(y_obs: np.ndarray, fit_mask: np.ndarray | None = None) -> np.ndarray:
    """Channels used to score a fit: from the first to the last non-zero count.

    Channels above the last recorded count (and zero-padding beyond the MCA
    range) carry no information about the fit but would dilute a reduced
    chi-square, so they are excluded from goodness-of-fit metrics.
    """

    y_obs = np.asarray(y_obs, dtype=float)
    mask = np.zeros(y_obs.shape, dtype=bool)
    nonzero = np.flatnonzero(y_obs > 0)
    if nonzero.size:
        mask[nonzero[0] : nonzero[-1] + 1] = True
    if fit_mask is not None:
        mask &= np.asarray(fit_mask, dtype=bool)
    return mask


def chi2_reduced(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    n_params: int = 0,
    mask: np.ndarray | None = None,
) -> float:
    """Pearson reduced chi-square over the data region.

    Variance is the predicted count floored at 1. By default only the data
    region (first..last non-zero channel of ``y_obs``) is scored; pass
    ``mask`` to choose the channels explicitly.
    """

    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_obs.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_obs={y_obs.shape}, y_pred={y_pred.shape}")
    if mask is None:
        mask = data_region_mask(y_obs)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0

    yo, yp = y_obs[mask], y_pred[mask]
    residual = (yo - yp) ** 2 / np.clip(yp, 1.0, None)
    dof = max(int(mask.sum()) - n_params, 1)
    return float(residual.sum() / dof)


def poisson_deviance_reduced(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    n_params: int = 0,
    mask: np.ndarray | None = None,
) -> float:
    """Reduced Poisson deviance (Cash-type statistic), valid at low counts.

    ``D = 2 * sum(y log(y / mu) - (y - mu))``; ``D / dof ~ 1`` for a good fit.
    Prefer this over Pearson chi-square for low-statistics spectra.
    """

    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    if mask is None:
        mask = data_region_mask(y_obs)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    yo, mu = y_obs[mask], y_pred[mask]
    log_term = np.where(yo > 0, yo * np.log(np.where(yo > 0, yo, 1.0) / mu), 0.0)
    dev = 2.0 * float(np.sum(log_term - (yo - mu)))
    dof = max(int(mask.sum()) - n_params, 1)
    return dev / dof


def forward_project(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.asarray(h, dtype=float) @ np.asarray(x, dtype=float)


def narrow_drf(
    h: np.ndarray,
    e_meas: np.ndarray,
    e_true: np.ndarray,
    scale: float = 0.7,
) -> np.ndarray:
    """EXPERIMENTAL approximation of the paper's "30 % narrower DRF".

    Each column is compressed by ``scale`` about its photopeak position
    ``E_true[j]`` and renormalised. Caveat: this squeezes the *whole* column
    (Compton edge and escape peaks move too). DeGaSum instead re-applies the
    Gaussian energy broadening ``FWHM = a + b*sqrt(E + c*E^2)`` with a 30 %
    smaller FWHM to the un-broadened MCNP tally. Doing that correctly needs the
    un-broadened tally or the (a, b, c) parameters, which we do not have yet.
    Do not use this for production or ML training data.
    """

    warnings.warn(
        "narrow_drf is an experimental approximation; the paper's narrowing needs the "
        "un-broadened MCNP tally or GEB parameters (a, b, c).",
        stacklevel=2,
    )
    h = np.asarray(h, dtype=float)
    e_meas = np.asarray(e_meas, dtype=float)
    e_true = np.asarray(e_true, dtype=float)
    if h.shape != (len(e_meas), len(e_true)):
        raise ValueError(f"Grid mismatch: h={h.shape}, e_meas={len(e_meas)}, e_true={len(e_true)}")

    h_narrow = np.zeros_like(h)
    for j in range(h.shape[1]):
        col = h[:, j]
        col_sum = col.sum()
        if col_sum == 0:
            continue
        # g(E_meas) = f(E_peak + (E_meas - E_peak) / scale): narrower by `scale`.
        e_compressed = e_true[j] + scale * (e_meas - e_true[j])
        new_col = np.interp(e_meas, e_compressed, col, left=0.0, right=0.0)
        new_sum = new_col.sum()
        if new_sum > 0:
            h_narrow[:, j] = new_col * (col_sum / new_sum)
    return h_narrow


def run_mlem(
    y: np.ndarray,
    h: np.ndarray,
    n_iter: int = 300,
    smooth_every: int = 0,
    final_smooth: bool = False,
    x_true: np.ndarray | None = None,
    fit_mask: np.ndarray | None = None,
    stop_tol: float | None = None,
    x0: np.ndarray | None = None,
) -> MLEMResult:
    """MLEM / Richardson-Lucy solver for ``y = H x`` (Poisson likelihood).

    Parameters
    ----------
    y : measured spectrum (M,), counts
    h : forward response (M, N); the same matrix is used forward and backward
        (an unmatched backward operator is not ML-EM and breaks conservation).
    n_iter : maximum number of iterations
    smooth_every : apply ``smooth_121`` every this many iterations (0 = off).
        DeGaSum uses 10-20 for discrete spectra, 5-10 for continuous HXR.
    final_smooth : apply one ``smooth_121`` after the last iteration.
    x_true : ground truth, only for tracking relative-L2 error.
    fit_mask : bool (M,), channels that enter the likelihood. Default: all.
    stop_tol : DeGaSum residual-stabilisation rule. Stop when
        ``| ||y-Hx^(p-k)|| - ||y-Hx^p|| | < stop_tol * ||y||`` where ``k`` is
        ``smooth_every`` (so smoothing cycles are compared like-for-like) or 1.
        ``None`` runs exactly ``n_iter`` iterations.
    x0 : initial estimate (N,). Default: back-projection ``H^T y`` scaled so
        that ``sum(H x0) == sum(y)`` (DeGaSum uses ``y / ||Hy||`` for square H).
    """

    y = np.asarray(y, dtype=float)
    h = np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError(f"H must be 2-D, got shape {h.shape}")
    if y.shape != (h.shape[0],):
        raise ValueError(f"y length must match H rows: y={y.shape}, H={h.shape}")
    if np.any(y < 0):
        raise ValueError("MLEM requires nonnegative measured counts")
    if np.any(h < 0):
        raise ValueError("Response matrix must be nonnegative")

    if x_true is not None:
        x_true = np.asarray(x_true, dtype=float)
        if x_true.shape != (h.shape[1],):
            raise ValueError(f"x_true length must match H columns: x_true={x_true.shape}, H={h.shape}")

    if fit_mask is None:
        fit_mask = np.ones(h.shape[0], dtype=bool)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if fit_mask.shape != y.shape:
        raise ValueError(f"fit_mask shape must match y: {fit_mask.shape} vs {y.shape}")

    hm = h[fit_mask]
    ym = y[fit_mask]
    y_norm = float(np.linalg.norm(ym)) or 1.0
    score_mask = data_region_mask(y, fit_mask)

    # Columns with no response inside the fitted channels are unidentifiable.
    sensitivity = hm.sum(axis=0)
    active = sensitivity > 0
    safe_sens = np.where(active, sensitivity, 1.0)

    if x0 is None:
        x = hm.T @ ym
        scale = float((hm @ x).sum())
        x = x * (ym.sum() / scale) if scale > 0 else np.where(active, ym.sum() / max(active.sum(), 1), 0.0)
    else:
        x = np.asarray(x0, dtype=float).copy()
        if x.shape != (h.shape[1],):
            raise ValueError(f"x0 length must match H columns: x0={x.shape}, H={h.shape}")
    x = np.where(active, np.clip(x, 0.0, None), 0.0)

    chi2_history: list[float] = []
    l2_history: list[float] = []
    res_history: list[float] = []
    n_iter_used = n_iter
    lag = smooth_every if smooth_every and smooth_every > 0 else 1

    for iteration in range(1, n_iter + 1):
        y_pred = hm @ x
        # y_j / (Hx)_j; a channel the current x cannot reach contributes nothing.
        ratio = np.divide(ym, y_pred, out=np.zeros_like(ym), where=y_pred > 0)
        x = x * (hm.T @ ratio) / safe_sens
        x = np.where(active, x, 0.0)

        # Paper: x = max(x, 0) every step (a no-op for exact ML-EM, kept as a guard).
        x = np.clip(x, 0.0, None)

        if smooth_every and iteration % smooth_every == 0:
            x = smooth_121(x)

        y_full = h @ x
        chi2_history.append(chi2_reduced(y, y_full, mask=score_mask))
        res_history.append(float(np.linalg.norm(ym - y_full[fit_mask])))
        if x_true is not None:
            l2_history.append(relative_l2(normalize_sum(x), normalize_sum(x_true)))

        if (
            stop_tol is not None
            and iteration % lag == 0
            and len(res_history) > lag
            and abs(res_history[-1 - lag] - res_history[-1]) < stop_tol * y_norm
        ):
            n_iter_used = iteration
            break

    if final_smooth:
        x = smooth_121(x)

    return MLEMResult(
        x=x,
        chi2=np.array(chi2_history, dtype=float),
        relative_l2=np.array(l2_history, dtype=float) if x_true is not None else None,
        n_iter_used=n_iter_used,
        residual_norm=np.array(res_history, dtype=float),
        fit_mask=fit_mask,
    )


def normalize_sum(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = float(values.sum())
    if total == 0.0:
        return values.copy()
    return values / total


def relative_l2(estimate: np.ndarray, truth: np.ndarray) -> float:
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    denom = float(np.linalg.norm(truth))
    if denom == 0.0:
        return float(np.linalg.norm(estimate))
    return float(np.linalg.norm(estimate - truth) / denom)
