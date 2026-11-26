"""Recreate Fig. 2 and the line table of Khilkevitch et al., Tech. Phys. Lett.
39(1), 63-67 (2013) on the ADITYA-U LaBr3(Ce) Eu-152 calibration spectrum.

Method (see src/degasum.py):
  H_clean (6100 x 599, zero-deposition row removed)
  -> shifted true-grid refinement to 2 keV
  -> ML-EM with 3-point smoothing every 20 iterations, residual-stabilisation stop
  -> efficiency correction, line integration, Monte-Carlo uncertainty.
The plain-MLEM baseline (10 keV grid, no smoothing, 300 iterations) is run on
the same data for comparison.

Every number written to results/ is computed in this run; nothing is hard-coded.

Differences from the paper that cannot be removed with the data we have:
  * no background subtraction (no background spectrum in the repo);
  * relative, not absolute, intensities (source activity, live time and
    source-detector solid angle are not in the repo);
  * no 30 %-narrower DRF (needs the un-broadened MCNP tally or GEB parameters).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from src.degasum import BASELINE_CONFIG, DeGaSumConfig, integrate_lines, mc_uncertainty, reconstruct
from src.response_matrix import load_clean_response_matrix

REPO = Path(__file__).resolve().parents[1]
EU152_PATH = REPO / "data" / "LaBr3 spectrum 1kb" / "LaBr3_Eu152_5mC.txt"
OUT_DIR = REPO / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = DeGaSumConfig()  # 2 keV grid, smoothing every 20, stop_tol 1e-5
N_MC = 20
MATCH_TOL_KEV = 10.0  # AGENTS.md peak-centre accuracy target
INTEGRATION_HALF_WIDTH_KEV = 10.0

# Eu-152 emission probabilities (%), NNDC/DDEP recommended values.
# As in the paper, weak neighbours are summed into the strong line they cannot be
# separated from. Replace with the values on the source certificate if they differ.
EU152_LINES = [
    # (energy keV, yield %, note)
    (121.78, 28.53, ""),
    (244.70, 7.55, ""),
    (344.28, 26.59, ""),
    (411.12, 2.237, ""),
    (443.96, 3.125, "443.96 + 444.0 keV"),
    (563.99, 0.494, ""),
    (586.27, 0.455, ""),
    (688.67, 0.856, ""),
    (778.90, 12.93, ""),
    (867.38, 4.23, ""),
    (964.08, 14.51, ""),
    (1085.84, 11.84, "1085.84 + 1089.74 keV"),
    (1112.08, 13.67, ""),
    (1212.95, 1.415, ""),
    (1299.14, 1.633, ""),
    (1408.01, 20.87, ""),
]
STRONG_YIELD = 5.0  # lines used to fix the global intensity scale


def detect_peaks(x: np.ndarray, e: np.ndarray, rel_prominence: float = 0.01) -> np.ndarray:
    idx, _ = find_peaks(x, prominence=rel_prominence * x.max())
    return e[idx]


def match_lines(peaks_keV: np.ndarray, lines_keV: list[float], tol: float) -> list[float | None]:
    """One-to-one nearest matching of certificate lines to detected peaks."""
    pairs = sorted(
        (abs(p - c), i, k) for i, c in enumerate(lines_keV) for k, p in enumerate(peaks_keV) if abs(p - c) <= tol
    )
    used_lines, used_peaks, out = set(), set(), [None] * len(lines_keV)
    for _, i, k in pairs:
        if i in used_lines or k in used_peaks:
            continue
        out[i] = float(peaks_keV[k])
        used_lines.add(i)
        used_peaks.add(k)
    return out


def doublet_status(x: np.ndarray, e: np.ndarray, lo: float, hi: float) -> tuple[bool, str]:
    """Two maxima near ``lo`` and ``hi`` with a lower valley between them."""
    w = (e >= lo - 8) & (e <= hi + 8)
    ew, xw = e[w], x[w]
    a = (ew >= lo - 8) & (ew <= lo + 8)
    b = (ew >= hi - 8) & (ew <= hi + 8)
    if not a.any() or not b.any():
        return False, "outside grid"
    pa, pb = xw[a].max(), xw[b].max()
    ea, eb = ew[a][xw[a].argmax()], ew[b][xw[b].argmax()]
    between = (ew > ea) & (ew < eb)
    if not between.any():
        return False, f"single maximum (peaks {ea:.0f}/{eb:.0f} keV adjacent)"
    valley = xw[between].min()
    depth = 1 - valley / min(pa, pb)
    resolved = depth > 0.1
    return resolved, f"peaks {ea:.0f} / {eb:.0f} keV, valley depth {100 * depth:.0f}%"


def main() -> None:
    matrix = load_clean_response_matrix(repo_root=REPO)
    data = np.loadtxt(EU152_PATH)
    e_counts, counts = data[:, 0], data[:, 1]

    print("Running DeGaSum and plain-MLEM baseline ...")
    res = reconstruct(counts, e_counts, matrix, CONFIG)
    base = reconstruct(counts, e_counts, matrix, BASELINE_CONFIG)

    e = res.e_true_keV
    line_e = [l[0] for l in EU152_LINES]
    peaks = detect_peaks(res.x, e)
    matched = match_lines(peaks, line_e, MATCH_TOL_KEV)
    base_matched = match_lines(detect_peaks(base.x, base.e_true_keV), line_e, MATCH_TOL_KEV)

    # Relative intensities: incident photons per line, one global scale fixed on strong lines.
    areas = integrate_lines(res.x_incident, e, line_e, INTEGRATION_HALF_WIDTH_KEV)
    yields = np.array([l[1] for l in EU152_LINES])
    strong = yields >= STRONG_YIELD
    scale = areas[strong].sum() / yields[strong].sum()
    rel = areas / scale

    print(f"Monte-Carlo uncertainty ({N_MC} Poisson resamples) ...")
    mc = mc_uncertainty(counts, e_counts, matrix, CONFIG, n_samples=N_MC, seed=0)
    mc_areas = np.array([integrate_lines(s, e, line_e, INTEGRATION_HALF_WIDTH_KEV) for s in mc]) / scale
    rel_err = mc_areas.std(axis=0, ddof=1)

    d1_ok, d1_txt = doublet_status(res.x, e, 1085.84, 1112.08)
    d2_ok, d2_txt = doublet_status(res.x, e, 411.12, 443.96)
    n_match = sum(m is not None for m in matched)
    offsets = [abs(m - c) for m, c in zip(matched, line_e) if m is not None]
    strong_ratio = rel[strong] / yields[strong]

    # ── Table (paper's table, relative intensities) ──
    table_path = OUT_DIR / "fig2_eu152_peak_table.txt"
    with open(table_path, "w") as f:
        f.write("Eu-152 lines: certificate vs DeGaSum reconstruction (ADITYA-U LaBr3)\n")
        f.write("Cf. table in Khilkevitch et al., Tech. Phys. Lett. 39(1) 63-67 (2013)\n")
        f.write(
            "Intensities are relative (incident photons, one scale factor fitted on lines with "
            f"yield >= {STRONG_YIELD}%); +- is the {N_MC}-sample Monte-Carlo std.\n"
        )
        f.write("=" * 104 + "\n")
        f.write(
            f"{'No.':<4}{'E cert (MeV)':<14}{'E rec (MeV)':<13}{'dE (keV)':<10}"
            f"{'Yield cert %':<14}{'Yield rec %':<20}{'rec/cert':<10}{'note'}\n"
        )
        f.write("-" * 104 + "\n")
        for i, ((ec, y, note), m) in enumerate(zip(EU152_LINES, matched), start=1):
            erec = f"{m / 1000:.4f}" if m is not None else "-"
            de = f"{m - ec:+.1f}" if m is not None else "-"
            f.write(
                f"{i:<4}{ec / 1000:<14.4f}{erec:<13}{de:<10}{y:<14.3f}"
                f"{f'{rel[i - 1]:.3f} +- {rel_err[i - 1]:.3f}':<20}{rel[i - 1] / y:<10.2f}{note}\n"
            )
        f.write("=" * 104 + "\n")
        f.write(f"Lines found within {MATCH_TOL_KEV:.0f} keV: {n_match}/{len(line_e)} "
                f"(plain-MLEM baseline: {sum(m is not None for m in base_matched)}/{len(line_e)})\n")
        f.write(f"1086/1112 keV doublet: {'RESOLVED' if d1_ok else 'NOT resolved'} ({d1_txt})\n")
        f.write(f"411/444 keV doublet:   {'RESOLVED' if d2_ok else 'NOT resolved'} ({d2_txt})\n")

    # ── Numerical summary ──
    summary_path = OUT_DIR / "fig2_eu152_numerical_summary.txt"
    with open(summary_path, "w") as f:
        f.write("FIGURE 2 RECONSTRUCTION - NUMERICAL SUMMARY (all values computed in this run)\n")
        f.write("=" * 72 + "\n")
        f.write(f"Spectrum: {EU152_PATH.relative_to(REPO)}  ({len(counts)} channels, "
                f"{counts.sum():.0f} counts)\n")
        f.write(f"Fitted channels: {int(res.fit_mask.sum())} "
                f"({matrix.e_meas_keV[res.fit_mask][0]:.1f}-{matrix.e_meas_keV[res.fit_mask][-1]:.1f} keV)\n")
        f.write(f"Config: {CONFIG}\n\n")
        for label, r in (("DeGaSum", res), ("Plain MLEM baseline", base)):
            f.write(f"{label}:\n")
            f.write(f"  true-grid bins: {len(r.e_true_keV)} (step {r.e_true_keV[1] - r.e_true_keV[0]:.1f} keV)\n")
            f.write(f"  iterations: {r.n_iter_used}\n")
            f.write(f"  reduced chi2 (data region): {r.chi2_red:.3f}\n")
            f.write(f"  reduced Poisson deviance:   {r.deviance_red:.3f}\n")
            f.write(f"  sum(x)/sum(y): {r.x.sum() / r.y.sum():.4f} "
                    "(>1 = photons recovered below the discriminator)\n\n")
        f.write(f"Lines matched: {n_match}/{len(line_e)}, max |dE| = {max(offsets):.1f} keV, "
                f"mean |dE| = {np.mean(offsets):.1f} keV\n")
        f.write(f"Strong-line intensity ratio rec/cert: {strong_ratio.min():.2f}-{strong_ratio.max():.2f}\n")
        f.write(f"1086/1112 keV: {d1_txt}\n411/444 keV: {d2_txt}\n")

    # ── Figure 2 ──
    fig, ax1 = plt.subplots(figsize=(11, 5.5), dpi=300)
    ax2 = ax1.twinx()
    l1 = ax1.plot(e_counts / 1000, counts, color="#1f77b4", ls="--", lw=1.0, alpha=0.85,
                  label="Recorded spectrum (counts / 1 keV)")
    l2 = ax2.plot(e / 1000, res.x, color="#d62728", lw=1.3,
                  label=f"DeGaSum (counts / {CONFIG.grid_step_keV:g} keV, "
                        f"$\\chi^2_\\nu$={res.chi2_red:.2f})")
    ax1.set_xlabel("Energy, MeV")
    ax1.set_ylabel("Recorded spectrum\nN, counts per channel", color="#1f77b4")
    ax2.set_ylabel("Deconvoluted spectrum\nN, counts per channel", color="#d62728")
    ax1.set_xlim(0.05, 1.65)
    ax1.set_ylim(0, None)
    ax2.set_ylim(0, None)
    for ec, _, _ in EU152_LINES:
        ax1.axvline(ec / 1000, color="gray", ls=":", lw=0.6, alpha=0.35)
    ax1.set_title(r"Reconstructed spectrum of the $^{152}$Eu source (ADITYA-U LaBr$_3$:Ce)" "\n"
                  "Method of Khilkevitch et al., Tech. Phys. Lett. 39, 63 (2013)", fontsize=11)
    ax1.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=9)
    ax1.grid(True, ls=":", alpha=0.3)

    inset = fig.add_axes([0.30, 0.48, 0.22, 0.34])
    win = (e >= 1040) & (e <= 1160)
    inset.plot(e[win] / 1000, res.x[win], color="#d62728", lw=1.3)
    inset.axvline(1.08584, color="#2ca02c", ls=":", lw=1.0)
    inset.axvline(1.11208, color="#ff7f0e", ls=":", lw=1.0)
    inset.set_title("1086 / 1112 keV: " + ("resolved" if d1_ok else "not resolved"), fontsize=9)
    inset.tick_params(labelsize=7)
    for name in ("fig2_eu152_reconstruction.png", "fig2_eu152_recreation.png"):
        fig.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ── Convergence ──
    fig_c, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    ax.plot(np.arange(1, len(res.chi2_history) + 1), res.chi2_history, label="DeGaSum")
    ax.plot(np.arange(1, len(base.chi2_history) + 1), base.chi2_history, label="Plain MLEM (10 keV)")
    ax.axhline(1.0, color="red", ls=":", lw=0.9, label=r"$\chi^2_\nu = 1$")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Reduced $\chi^2$ (data region)")
    ax.set_title("Convergence, Eu-152")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)
    fig_c.tight_layout()
    fig_c.savefig(OUT_DIR / "fig2_chi2_convergence.png")
    plt.close(fig_c)

    print(table_path.read_text())
    print(summary_path.read_text())


if __name__ == "__main__":
    main()
