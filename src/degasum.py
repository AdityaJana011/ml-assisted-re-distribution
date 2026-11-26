"""DeGaSum reconstruction pipeline (Khilkevitch et al. 2013; Shevelev et al. 2013).

Pipeline
--------
1. Physical response ``H_clean`` (``load_clean_response_matrix``).
2. True-energy grid refinement by *shifted* interpolation (``refine_true_grid``).
3. ML-EM with periodic 3-point smoothing every ``l`` iterations and the
   residual-stabilisation stopping rule (``run_mlem``).
4. Efficiency correction to incident-photon intensities, line integration,
   Monte-Carlo (Poisson resampling) uncertainty.

Not implemented (needs supervisor data): the paper's 30 %-narrower DRF. That
requires the un-broadened MCNP tally or the GEB parameters (a, b, c).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src.mlem import chi2_reduced, data_region_mask, poisson_deviance_reduced, run_mlem
from src.response_matrix import ResponseMatrix


@dataclass(frozen=True)
class DeGaSumConfig:
    """Reconstruction settings.

    grid_step_keV : true-energy step after refinement. Use the native step
        (10 keV) to disable refinement.
    smooth_every : smoothing period l (0 = off). Paper: 10-20 for discrete
        lines, 5-10 for continuous HXR spectra.
    max_iter / stop_tol : iteration cap and DeGaSum residual-stabilisation
        tolerance (relative to ||y||); ``stop_tol=None`` runs ``max_iter``.
    lld_keV : lower-level discriminator. ``None`` = first channel with counts.
    e_true_max_keV : highest reconstructed true energy. ``None`` = top of the
        measured MCA range (lines whose photopeak is outside the recorded
        range cannot be identified).
    """

    grid_step_keV: float = 2.0
    smooth_every: int = 20
    max_iter: int = 2000
    stop_tol: float | None = 1e-5
    final_smooth: bool = False
    lld_keV: float | None = None
    e_true_max_keV: float | None = None


BASELINE_CONFIG = DeGaSumConfig(grid_step_keV=10.0, smooth_every=0, max_iter=300, stop_tol=None)


@dataclass(frozen=True)
class DeGaSumResult:
    e_true_keV: np.ndarray
    x: np.ndarray  # photons interacting in the crystal, per true-energy bin
    x_incident: np.ndarray  # x / interaction probability (provisional, see ResponseMatrix)
    y: np.ndarray
    y_pred: np.ndarray
    fit_mask: np.ndarray
    chi2_red: float
    deviance_red: float
    n_iter_used: int
    chi2_history: np.ndarray
    operator: ResponseMatrix


def _shift_column(col: np.ndarray, e_meas: np.ndarray, delta_keV: float) -> np.ndarray:
    """Translate a response column by ``delta_keV`` along the measured axis."""
    if delta_keV == 0:
        return col.copy()
    return np.interp(e_meas - delta_keV, e_meas, col, left=0.0, right=0.0)


def refine_true_grid(
    matrix: ResponseMatrix,
    step_keV: float,
    e_max_keV: float | None = None,
) -> ResponseMatrix:
    """Refine the true-energy grid by shifted interpolation.

    For a fine energy ``E`` between native energies ``E_j < E < E_{j+1}`` the
    column is ``(1-t) S(h_j, E-E_j) + t S(h_{j+1}, E-E_{j+1})`` where ``S``
    translates a column along ``E_meas`` so its photopeak sits at ``E``.

    Plain linear interpolation of ``H`` along ``E_true`` (``H_fine = H W`` with
    non-negative weights) cannot help: every refined column is a mixture of
    existing columns, so ``{H_fine x >= 0}`` is a subset of ``{H x >= 0}`` and
    the best achievable fit is unchanged. Shifting moves the photopeak itself,
    which is what the paper's channel-width reduction needs.

    Approximation: the whole column is translated, so Compton edge / escape
    peaks move by at most half a native step (5 keV), which is negligible for
    a 10 keV native grid.
    """

    e_true = np.asarray(matrix.e_true_keV, dtype=float)
    e_meas = np.asarray(matrix.e_meas_keV, dtype=float)
    h = np.asarray(matrix.h, dtype=float)
    e_hi = e_true[-1] if e_max_keV is None else min(float(e_max_keV), e_true[-1])
    native_step = float(np.min(np.diff(e_true)))

    if step_keV >= native_step - 1e-9:
        keep = e_true <= e_hi + 1e-9
        return replace(
            matrix,
            h=h[:, keep],
            e_true_keV=e_true[keep],
            interaction_probability=None
            if matrix.interaction_probability is None
            else np.asarray(matrix.interaction_probability)[keep],
        )

    e_fine = np.arange(e_true[0], e_hi + 1e-9, step_keV)
    h_fine = np.zeros((h.shape[0], len(e_fine)))
    col_sums = h.sum(axis=0)
    for k, e in enumerate(e_fine):
        j = int(np.clip(np.searchsorted(e_true, e, side="right") - 1, 0, len(e_true) - 1))
        if j == len(e_true) - 1 or np.isclose(e, e_true[j]):
            h_fine[:, k] = _shift_column(h[:, j], e_meas, e - e_true[j])
            continue
        t = (e - e_true[j]) / (e_true[j + 1] - e_true[j])
        col = (1 - t) * _shift_column(h[:, j], e_meas, e - e_true[j]) + t * _shift_column(
            h[:, j + 1], e_meas, e - e_true[j + 1]
        )
        target = (1 - t) * col_sums[j] + t * col_sums[j + 1]
        s = col.sum()
        h_fine[:, k] = col * (target / s) if s > 0 else 0.0

    p_int = None
    if matrix.interaction_probability is not None:
        p_int = np.interp(e_fine, e_true, np.asarray(matrix.interaction_probability, dtype=float))

    return replace(matrix, h=h_fine, e_true_keV=e_fine, interaction_probability=p_int)


def align_measurement(
    counts: np.ndarray,
    e_counts_keV: np.ndarray,
    matrix: ResponseMatrix,
    lld_keV: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place a measured spectrum on the matrix's measured grid.

    Returns ``(y, fit_mask)``. ``fit_mask`` covers only channels that were
    actually recorded: from the discriminator threshold up to the end of the
    MCA range. Zero-padding beyond the MCA range is *not* an observation.
    """

    counts = np.asarray(counts, dtype=float)
    e_counts_keV = np.asarray(e_counts_keV, dtype=float)
    em = np.asarray(matrix.e_meas_keV, dtype=float)
    n = len(counts)
    if n > len(em) or not np.allclose(e_counts_keV, em[:n], atol=1e-6):
        raise ValueError("Measured spectrum energies do not match the response matrix E_meas grid")

    y = np.zeros(len(em))
    y[:n] = counts
    if lld_keV is None:
        nz = np.flatnonzero(counts > 0)
        lo = int(nz[0]) if nz.size else 0
    else:
        lo = int(np.searchsorted(em, lld_keV))
    fit_mask = np.zeros(len(em), dtype=bool)
    fit_mask[lo:n] = True
    return y, fit_mask


def build_operator(matrix: ResponseMatrix, config: DeGaSumConfig, n_measured: int) -> ResponseMatrix:
    """Refined/truncated operator for a spectrum with ``n_measured`` channels."""
    em = np.asarray(matrix.e_meas_keV, dtype=float)
    mca_top = em[n_measured - 1] + 0.5 * (em[1] - em[0])
    e_max = mca_top if config.e_true_max_keV is None else min(config.e_true_max_keV, mca_top)
    return refine_true_grid(matrix, config.grid_step_keV, e_max)


def reconstruct(
    counts: np.ndarray,
    e_counts_keV: np.ndarray,
    matrix: ResponseMatrix,
    config: DeGaSumConfig = DeGaSumConfig(),
    operator: ResponseMatrix | None = None,
) -> DeGaSumResult:
    """Run the DeGaSum reconstruction on one measured spectrum."""

    y, fit_mask = align_measurement(counts, e_counts_keV, matrix, config.lld_keV)
    if operator is None:
        operator = build_operator(matrix, config, len(counts))

    res = run_mlem(
        y,
        operator.h,
        n_iter=config.max_iter,
        smooth_every=config.smooth_every,
        final_smooth=config.final_smooth,
        fit_mask=fit_mask,
        stop_tol=config.stop_tol,
    )
    x = res.x
    p = operator.interaction_probability
    x_incident = (
        np.divide(x, p, out=np.zeros_like(x), where=p > 0) if p is not None else np.full_like(x, np.nan)
    )
    y_pred = operator.h @ x
    score = data_region_mask(y, fit_mask)
    return DeGaSumResult(
        e_true_keV=operator.e_true_keV,
        x=x,
        x_incident=x_incident,
        y=y,
        y_pred=y_pred,
        fit_mask=fit_mask,
        chi2_red=chi2_reduced(y, y_pred, mask=score),
        deviance_red=poisson_deviance_reduced(y, y_pred, mask=score),
        n_iter_used=res.n_iter_used,
        chi2_history=res.chi2,
        operator=operator,
    )


def integrate_lines(
    values: np.ndarray,
    e_true_keV: np.ndarray,
    centers_keV: list[float],
    half_width_keV: float = 8.0,
) -> np.ndarray:
    """Sum ``values`` within ``center +- half_width`` for each line.

    Bins are assigned to the nearest line centre so neighbouring windows never
    double-count.
    """
    e = np.asarray(e_true_keV, dtype=float)
    centers = np.asarray(centers_keV, dtype=float)
    nearest = np.argmin(np.abs(e[:, None] - centers[None, :]), axis=1)
    out = np.zeros(len(centers))
    for k, c in enumerate(centers):
        sel = (nearest == k) & (np.abs(e - c) <= half_width_keV)
        out[k] = float(np.asarray(values)[sel].sum())
    return out


def mc_uncertainty(
    counts: np.ndarray,
    e_counts_keV: np.ndarray,
    matrix: ResponseMatrix,
    config: DeGaSumConfig = DeGaSumConfig(),
    n_samples: int = 20,
    seed: int = 0,
) -> np.ndarray:
    """Monte-Carlo uncertainty (Shevelev et al. 2013, ref. [10]).

    Re-runs the reconstruction on Poisson resamples of the measured counts and
    returns the stacked ``x_incident`` of shape ``(n_samples, N)``; use
    ``.mean(0)`` / ``.std(0)`` or integrate lines per sample.
    """
    rng = np.random.default_rng(seed)
    counts = np.asarray(counts, dtype=float)
    operator = build_operator(matrix, config, len(counts))
    samples = []
    for _ in range(n_samples):
        resampled = rng.poisson(counts).astype(float)
        samples.append(reconstruct(resampled, e_counts_keV, matrix, config, operator=operator).x_incident)
    return np.vstack(samples)
