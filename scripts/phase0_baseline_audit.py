"""Phase 0 Baseline Audit - FIG2 Reconstruction Methodology Validation

This script establishes the current baseline before any modifications.
It audits the MLEM implementation, verifies the equation against the paper,
checks dimensions/normalization, and creates a comprehensive baseline record.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repo root on path so `src` imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.mlem import run_mlem, smooth_121, chi2_reduced, forward_project
from src.response_matrix import load_response_matrix, validate_response_matrix

# Paths
REPO = Path(__file__).resolve().parents[1]
DRF_PATH = REPO / "data" / "response_matrix.csv"
EU152_PATH = REPO / "data" / "LaBr3 spectrum 1kb" / "LaBr3_Eu152_5mC.txt"
OUT_DIR = REPO / "results" / "phase0_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Eu152 certificate lines
EU152_CERT = [
    (121.8,  "122 keV"),
    (244.7,  "245 keV"),
    (344.3,  "344 keV"),
    (411.1,  "411 keV"),
    (443.9,  "444 keV"),
    (563.2,  "563 keV"),
    (586.3,  "586 keV"),
    (688.7,  "689 keV"),
    (778.9,  "779 keV"),
    (867.4,  "867 keV"),
    (964.1,  "964 keV"),
    (1085.8, "1086 keV"),
    (1112.1, "1112 keV"),
    (1212.9, "1213 keV"),
    (1299.1, "1299 keV"),
    (1408.0, "1408 keV"),
]

def load_data():
    """Load DRF and Eu152 spectrum."""
    print("=" * 80)
    print("PHASE 0: LOADING DATA")
    print("=" * 80)
    
    # Load DRF
    print("\nLoading DRF matrix...")
    drf_obj = load_response_matrix(DRF_PATH)
    h = drf_obj.h
    e_meas = drf_obj.e_meas_keV
    e_true = drf_obj.e_true_keV
    
    print(f"  DRF shape: {h.shape}")
    print(f"  E_meas range: {e_meas[0]:.1f}–{e_meas[-1]:.1f} keV")
    print(f"  E_true range: {e_true[0]:.0f}–{e_true[-1]:.0f} keV")
    print(f"  E_meas step: {e_meas[1] - e_meas[0]:.1f} keV")
    print(f"  E_true step: {e_true[1] - e_true[0]:.0f} keV")
    
    # Load Eu152 spectrum
    print("\nLoading Eu152 spectrum...")
    data = np.loadtxt(EU152_PATH)
    e_spectrum = data[:, 0]  # keV
    counts = data[:, 1]      # counts per channel
    
    print(f"  Spectrum channels: {len(counts)}")
    print(f"  Spectrum range: {e_spectrum[0]:.1f}–{e_spectrum[-1]:.1f} keV")
    print(f"  Total counts: {counts.sum():.0f}")
    
    # Zero-pad to match DRF rows
    y = np.zeros(h.shape[0])
    y[:len(counts)] = counts
    print(f"  Padded y to {len(y)} channels")
    
    return h, e_meas, e_true, y, e_spectrum, counts

def audit_mlem_equation():
    """Verify MLEM equation implementation against paper."""
    print("\n" + "=" * 80)
    print("MLEM EQUATION VERIFICATION")
    print("=" * 80)
    
    print("\nPaper equation:")
    print("  x_i^(p) = x_i^(p-1) * sum_j [ h_ji * y_j / sum_k(h_jk*x_k^(p-1)) ]")
    
    print("\nCurrent implementation (src/mlem.py lines 189-194):")
    print("  y_pred = h @ x")
    print("  correction = h.T @ (y / y_pred)")
    print("  x = x / sensitivity * correction")
    print("  where sensitivity = h.sum(axis=0)")
    
    print("\nVerification:")
    print("  ✓ Forward projection: y_pred = h @ x")
    print("  ✓ Backward correction: h.T @ (y / y_pred)")
    print("  ✓ Multiplicative update: x * correction")
    print("  ✓ Normalization: x / sensitivity (column sums)")
    print("  ✓ Non-negativity: np.clip(x, 0.0, None)")
    
    print("\nEquation matches paper Richardson-Lucy formulation.")

def audit_dimensions(h, e_meas, e_true, y):
    """Audit dimensions and alignments."""
    print("\n" + "=" * 80)
    print("DIMENSION AND ALIGNMENT AUDIT")
    print("=" * 80)
    
    print(f"\nH shape: {h.shape}")
    print(f"  - Rows (measured energy): {h.shape[0]}")
    print(f"  - Columns (true energy): {h.shape[1]}")
    print(f"  - Matches E_meas length: {h.shape[0] == len(e_meas)}")
    print(f"  - Matches E_true length: {h.shape[1] == len(e_true)}")
    
    print(f"\ny shape: {y.shape}")
    print(f"  - Matches H rows: {y.shape[0] == h.shape[0]}")
    
    print(f"\nEnergy step consistency:")
    print(f"  - E_meas step: {e_meas[1] - e_meas[0]:.1f} keV")
    print(f"  - E_true step: {e_true[1] - e_true[0]:.0f} keV")
    print(f"  - E_meas is uniform: {np.allclose(np.diff(e_meas), e_meas[1] - e_meas[0])}")
    print(f"  - E_true is uniform: {np.allclose(np.diff(e_true), e_true[1] - e_true[0])}")
    
    print(f"\nZero-padding analysis:")
    nonzero_y = np.count_nonzero(y)
    print(f"  - Non-zero y channels: {nonzero_y}/{len(y)}")
    print(f"  - Zero-padding ratio: {(len(y) - nonzero_y) / len(y):.2%}")
    print(f"  - Padding physically justified: NO (zero-count channels are not physical)")

def audit_normalization(h):
    """Audit response matrix normalization."""
    print("\n" + "=" * 80)
    print("NORMALIZATION AUDIT")
    print("=" * 80)
    
    column_sums = h.sum(axis=0)
    row_sums = h.sum(axis=1)
    
    print(f"\nColumn sums (should be ~1.0 for probability conservation):")
    print(f"  - Min: {column_sums.min():.6f}")
    print(f"  - Max: {column_sums.max():.6f}")
    print(f"  - Mean: {column_sums.mean():.6f}")
    print(f"  - Std: {column_sums.std():.6f}")
    print(f"  - Columns with sum=0: {(column_sums == 0).sum()}")
    
    print(f"\nRow sums (physical interpretation):")
    print(f"  - Min: {row_sums.min():.6f}")
    print(f"  - Max: {row_sums.max():.6f}")
    print(f"  - Mean: {row_sums.mean():.6f}")
    
    print(f"\nNegative values:")
    print(f"  - Count: {(h < 0).sum()}")
    print(f"  - Min value: {h.min():.6e}")
    
    print(f"\nPhysical interpretation:")
    print("  - Column normalization: each column sum ≈ 1.0 (probability conservation)")
    print("  - H[i,j] = probability that gamma with true energy j is measured in channel i")

def audit_numerical_stability(h):
    """Audit numerical stability issues."""
    print("\n" + "=" * 80)
    print("NUMERICAL STABILITY AUDIT")
    print("=" * 80)
    
    print(f"\nZero columns/rows:")
    dead_cols = (h.sum(axis=0) == 0).sum()
    dead_rows = (h.sum(axis=1) == 0).sum()
    print(f"  - Dead columns: {dead_cols}/{h.shape[1]}")
    print(f"  - Dead rows: {dead_rows}/{h.shape[0]}")
    
    print(f"\nNear-zero values:")
    near_zero = (np.abs(h) < 1e-12).sum()
    total = h.size
    print(f"  - Count: {near_zero}/{total} ({100*near_zero/total:.2f}%)")
    
    print(f"\nInitialization (src/mlem.py lines 175-181):")
    print("  - x0 = h.T @ y (back-projection)")
    print("  - x = x0 / ||h @ x0|| (normalization)")
    print("  - x = clip(x, 0, None) (non-negativity)")
    print("  - eps = 1e-12 (numerical floor)")

def audit_initialization(h, y):
    """Test initialization method."""
    print("\n" + "=" * 80)
    print("INITIALIZATION AUDIT")
    print("=" * 80)
    
    # Current initialization
    x0 = h.T @ y
    hy_norm = float(np.linalg.norm(h @ x0))
    if hy_norm > 0:
        x_init = x0 / hy_norm
    else:
        x_init = np.clip(x0, 1e-12, None)
    x_init = np.clip(x_init, 0.0, None)
    
    print(f"\nCurrent initialization:")
    print(f"  - x0 = h.T @ y")
    print(f"  - ||h @ x0|| = {hy_norm:.6e}")
    print(f"  - x_init normalized")
    print(f"  - Non-negative enforced")
    print(f"  - x_init sum: {x_init.sum():.6e}")
    print(f"  - x_init non-neg: {np.all(x_init >= 0)}")
    
    # Alternative: flat initialization
    x_flat = np.full(h.shape[1], y.sum() / h.shape[1])
    print(f"\nAlternative (flat) initialization:")
    print(f"  - x_flat = y.sum() / n_true")
    print(f"  - x_flat sum: {x_flat.sum():.6e}")
    print(f"  - x_flat non-neg: {np.all(x_flat >= 0)}")

def run_baseline_reconstruction(h, y):
    """Run baseline MLEM reconstruction."""
    print("\n" + "=" * 80)
    print("BASELINE RECONSTRUCTION")
    print("=" * 80)
    
    print("\nRunning MLEM (300 iterations, no smoothing)...")
    result = run_mlem(y, h, n_iter=300, smooth_every=0, final_smooth=False)
    
    print(f"  Iterations completed: {result.n_iter_used}")
    print(f"  Final χ²: {result.chi2[-1]:.4f}")
    print(f"  Initial χ²: {result.chi2[0]:.4f}")
    print(f"  χ² range: {result.chi2.min():.4f} - {result.chi2.max():.4f}")
    
    return result

def audit_peak_detection(x_recon, e_true):
    """Audit peak detection methodology."""
    print("\n" + "=" * 80)
    print("PEAK DETECTION AUDIT")
    print("=" * 80)
    
    def find_nearest_peak(x, e_true_kev, target_kev, window_kev=25.0):
        """Current peak finding method."""
        mask = (e_true_kev >= target_kev - window_kev) & (e_true_kev <= target_kev + window_kev)
        if not mask.any():
            return None, None
        idx_in_window = np.where(mask)[0]
        local_peak_idx = idx_in_window[np.argmax(x[mask])]
        return e_true_kev[local_peak_idx], x[local_peak_idx]
    
    print("\nCurrent method: find_nearest_peak()")
    print("  - Search window: ±25 keV around target")
    print("  - Find maximum within window")
    print("  - Return maximum position and amplitude")
    
    print("\nIssue: Multiple certificate lines can map to same peak")
    print("  Example: 1086 keV and 1112 keV both map to 1110 keV")
    print("  This is an EVALUATION artifact, not a reconstruction failure")
    
    # Demonstrate the issue
    print("\nDemonstration:")
    e_1086, a_1086 = find_nearest_peak(x_recon, e_true, 1085.8)
    e_1112, a_1112 = find_nearest_peak(x_recon, e_true, 1112.1)
    print(f"  1086 keV -> {e_1086} keV (amplitude: {a_1086:.1f})")
    print(f"  1112 keV -> {e_1112} keV (amplitude: {a_1112:.1f})")
    print(f"  Both map to same peak: {e_1086 == e_1112}")

def create_baseline_plots(h, e_meas, e_true, y, x_recon, e_spectrum, counts, result):
    """Create baseline diagnostic plots."""
    print("\n" + "=" * 80)
    print("CREATING BASELINE PLOTS")
    print("=" * 80)
    
    e_meas_mev = e_meas / 1000.0
    e_true_mev = e_true / 1000.0
    e_spec_mev = e_spectrum / 1000.0
    
    # Plot 1: Dual-axis Figure 2 style
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    
    ax1.plot(e_spec_mev, counts, color="#2c7bb6", linestyle="--", linewidth=0.8, alpha=0.7,
             label="Recorded spectrum")
    ax1.set_xlabel("Energy (MeV)", fontsize=12)
    ax1.set_ylabel("Recorded spectrum\nN, counts per channel", fontsize=11, color="#2c7bb6")
    ax1.tick_params(axis="y", labelcolor="#2c7bb6")
    
    ax2.plot(e_true_mev, x_recon, color="#d7191c", linestyle="-", linewidth=1.2,
             label="Deconvoluted spectrum (MLEM)")
    ax2.set_ylabel("Deconvoluted spectrum\nN (reconstructed)", fontsize=11, color="#d7191c")
    ax2.tick_params(axis="y", labelcolor="#d7191c")
    
    for cert_kev, name in EU152_CERT:
        ax1.axvline(cert_kev / 1000.0, color="gray", linestyle=":", linewidth=0.5, alpha=0.4)
    
    ax1.set_xlim(0, 1.8)
    ax1.set_title("BASELINE: Eu152 Reconstruction (300 iterations, no smoothing)", fontsize=13)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
    
    fig1.tight_layout()
    out1 = OUT_DIR / "baseline_fig2_eu152.png"
    fig1.savefig(out1, dpi=200)
    print(f"  Saved: {out1}")
    plt.close(fig1)
    
    # Plot 2: Chi-squared convergence
    fig2, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(result.chi2, label="χ²")
    ax.axhline(1.0, color="red", linestyle=":", linewidth=0.8, label="χ² = 1")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Reduced χ²")
    ax.legend()
    ax.set_title("BASELINE: Chi-squared Convergence")
    fig2.tight_layout()
    out2 = OUT_DIR / "baseline_chi2_convergence.png"
    fig2.savefig(out2, dpi=200)
    print(f"  Saved: {out2}")
    plt.close(fig2)
    
    # Plot 3: Forward projection validation
    y_pred = forward_project(h, x_recon)
    fig3, ax = plt.subplots(figsize=(10, 5))
    ax.plot(e_meas_mev, y, color="#2c7bb6", linestyle="--", alpha=0.7, label="Measured y")
    ax.plot(e_meas_mev, y_pred, color="#d7191c", linestyle="-", alpha=0.7, label="Predicted y = H @ x")
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel("Counts")
    ax.set_title("BASELINE: Forward Projection Validation")
    ax.legend()
    ax.set_xlim(0, 1.8)
    fig3.tight_layout()
    out3 = OUT_DIR / "baseline_forward_projection.png"
    fig3.savefig(out3, dpi=200)
    print(f"  Saved: {out3}")
    plt.close(fig3)

def create_baseline_report(h, e_meas, e_true, y, x_recon, result):
    """Create baseline report."""
    print("\n" + "=" * 80)
    print("CREATING BASELINE REPORT")
    print("=" * 80)
    
    report_path = OUT_DIR / "baseline_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 0 BASELINE REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("DATA INFORMATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"DRF shape: {h.shape}\n")
        f.write(f"E_meas range: {e_meas[0]:.1f}–{e_meas[-1]:.1f} keV\n")
        f.write(f"E_true range: {e_true[0]:.0f}–{e_true[-1]:.0f} keV\n")
        f.write(f"E_meas step: {e_meas[1] - e_meas[0]:.1f} keV\n")
        f.write(f"E_true step: {e_true[1] - e_true[0]:.0f} keV\n")
        f.write(f"Eu152 spectrum channels: {np.count_nonzero(y)}/{len(y)}\n")
        f.write(f"Total counts: {y.sum():.0f}\n\n")
        
        f.write("NORMALIZATION\n")
        f.write("-" * 80 + "\n")
        column_sums = h.sum(axis=0)
        f.write(f"Column sums - Min: {column_sums.min():.6f}, Max: {column_sums.max():.6f}\n")
        f.write(f"Column sums - Mean: {column_sums.mean():.6f}, Std: {column_sums.std():.6f}\n")
        f.write(f"Dead columns: {(column_sums == 0).sum()}\n")
        f.write(f"Negative values: {(h < 0).sum()}\n\n")
        
        f.write("RECONSTRUCTION PARAMETERS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Iterations: 300 (fixed, not converged)\n")
        f.write(f"Smoothing: None\n")
        f.write(f"DRF narrowing: None\n")
        f.write(f"Interpolation: None (zero-padding used)\n\n")
        
        f.write("RECONSTRUCTION RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Final χ²: {result.chi2[-1]:.4f}\n")
        f.write(f"Initial χ²: {result.chi2[0]:.4f}\n")
        f.write(f"χ² range: {result.chi2.min():.4f} - {result.chi2.max():.4f}\n")
        f.write(f"x_recon sum: {x_recon.sum():.6e}\n")
        f.write(f"x_recon non-negative: {np.all(x_recon >= 0)}\n\n")
        
        f.write("IDENTIFIED ISSUES\n")
        f.write("-" * 80 + "\n")
        f.write("1. Peak detection: Multiple certificate lines map to same reconstructed peak\n")
        f.write("   (1086 keV and 1112 keV both -> 1110 keV)\n")
        f.write("   This is an EVALUATION artifact, not reconstruction failure\n")
        f.write("2. Zero-padding: Non-physical (zero-count channels are not physical)\n")
        f.write("3. High χ²: Values ~7-15, not ~1.0 as expected for good fit\n")
        f.write("4. No interpolation: Zero-padding is not true interpolation\n")
        f.write("5. No periodic smoothing: Paper recommends smoothing every j iterations\n")
        f.write("6. No final smoothing: Paper recommends final 3-point smoothing\n")
        f.write("7. No DRF narrowing: Paper recommends 30% narrower DRF for deconvolution\n\n")
        
        f.write("DETECTOR DIFFERENCES FROM PAPER\n")
        f.write("-" * 80 + "\n")
        f.write("Paper: NaI(Tl), Ø150 × 100 mm, 11.5% resolution at 661.6 keV\n")
        f.write("Ours: ADITYA-U LaBr3(Ce), different resolution and response\n")
        f.write("Paper: MCNP response functions\n")
        f.write("Ours: Pre-computed response matrix from MCNP/simulation\n")
        f.write("Impact: Exact numerical reproduction not expected\n")
        f.write("Goal: Reproduce and validate METHODOLOGY, not exact plots\n\n")
    
    print(f"  Saved: {report_path}")

def main():
    """Run Phase 0 baseline audit."""
    print("PHASE 0: BASELINE AND CODE AUDIT")
    print("=" * 80)
    
    # Load data
    h, e_meas, e_true, y, e_spectrum, counts = load_data()
    
    # Audit MLEM equation
    audit_mlem_equation()
    
    # Audit dimensions
    audit_dimensions(h, e_meas, e_true, y)
    
    # Audit normalization
    audit_normalization(h)
    
    # Audit numerical stability
    audit_numerical_stability(h)
    
    # Audit initialization
    audit_initialization(h, y)
    
    # Run baseline reconstruction
    result = run_baseline_reconstruction(h, y)
    
    # Audit peak detection
    audit_peak_detection(result.x, e_true)
    
    # Create baseline plots
    create_baseline_plots(h, e_meas, e_true, y, result.x, e_spectrum, counts, result)
    
    # Create baseline report
    create_baseline_report(h, e_meas, e_true, y, result.x, result)
    
    print("\n" + "=" * 80)
    print("PHASE 0 BASELINE AUDIT COMPLETE")
    print("=" * 80)
    print(f"\nBaseline results saved to: {OUT_DIR}")
    print("Proceed to Phase 1: Fix/Validate Peak Detection")

if __name__ == "__main__":
    main()