"""Phase 4: Periodic Smoothing

Test the paper's periodic smoothing to suppress oscillations during MLEM.
Tests j = 10, 20, 50 (smoothing every j iterations).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repo root on path so `src` imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.response_matrix import load_validated_response_matrix
from src.mlem import run_mlem

# Paths
REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "LaBr3 spectrum 1kb"
OUT_DIR = REPO / "results" / "phase4_periodic_smoothing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Certificate lines for Eu152
EU152_CERTIFICATES = [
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

def load_spectrum(isotope, h_shape):
    """Load spectrum for given isotope."""
    filepath = DATA_DIR / f"LaBr3_{isotope}_5mC.txt"
    if not filepath.exists():
        return None, None, None
    
    data = np.loadtxt(filepath)
    e_spectrum = data[:, 0]
    counts = data[:, 1]
    
    # Zero-pad to match H rows
    y = np.zeros(h_shape[0])
    n_copy = min(len(counts), h_shape[0])
    y[:n_copy] = counts[:n_copy]
    
    return y, e_spectrum, counts

def improved_peak_detection(x_recon, e_true_kev, prominence=0.01, min_separation_keV=15.0):
    """Improved peak detection using scipy.signal.find_peaks."""
    from scipy.signal import find_peaks
    
    x_norm = x_recon / x_recon.max()
    peak_indices, _ = find_peaks(x_norm, prominence=prominence)
    detected_peaks = []
    for idx in peak_indices:
        energy = e_true_kev[idx]
        amplitude = x_recon[idx]
        detected_peaks.append((energy, amplitude))
    
    if len(detected_peaks) > 1:
        filtered_peaks = []
        used_energies = []
        detected_peaks.sort(key=lambda x: x[1], reverse=True)
        for energy, amplitude in detected_peaks:
            too_close = False
            for used_energy in used_energies:
                if abs(energy - used_energy) < min_separation_keV:
                    too_close = True
                    break
            if not too_close:
                filtered_peaks.append((energy, amplitude))
                used_energies.append(energy)
        filtered_peaks.sort(key=lambda x: x[0])
        return filtered_peaks
    return detected_peaks

def match_peaks_to_certificates(detected_peaks, cert_lines, max_offset_keV=20.0):
    """Match detected peaks to certificate lines using one-to-one matching."""
    matches = []
    used_detected_indices = set()
    
    for cert_kev, name in cert_lines:
        best_idx = None
        best_offset = float('inf')
        
        for i, (det_energy, det_amp) in enumerate(detected_peaks):
            if i in used_detected_indices:
                continue
            offset = abs(det_energy - cert_kev)
            if offset <= max_offset_keV and offset < best_offset:
                best_idx = i
                best_offset = offset
        
        if best_idx is not None:
            det_energy, det_amp = detected_peaks[best_idx]
            matches.append((cert_kev, name, det_energy, det_amp, best_offset))
            used_detected_indices.add(best_idx)
    
    unmatched_cert = [(cert_kev, name) for cert_kev, name in cert_lines 
                      if not any(m[0] == cert_kev for m in matches)]
    unmatched_detected = [detected_peaks[i] for i in range(len(detected_peaks))
                          if i not in used_detected_indices]
    
    return matches, unmatched_cert, unmatched_detected

def main():
    """Run Phase 4 periodic smoothing tests."""
    print("PHASE 4: PERIODIC SMOOTHING")
    print("=" * 80)
    
    # Load validated response matrix
    print("Loading validated response matrix...")
    drf_obj = load_validated_response_matrix()
    h = drf_obj.h
    e_true = drf_obj.e_true_keV
    
    # Load Eu152 spectrum
    print("Loading Eu152 spectrum...")
    y, _, _ = load_spectrum("Eu152", h.shape)
    
    # Baseline B (no smoothing)
    print("\n" + "=" * 80)
    print("BASELINE B (no smoothing)")
    print("=" * 80)
    result_baseline = run_mlem(y, h, n_iter=300, smooth_every=0, final_smooth=False)
    peaks_baseline = improved_peak_detection(result_baseline.x, e_true, prominence=0.01, min_separation_keV=15.0)
    matches_baseline, _, _ = match_peaks_to_certificates(peaks_baseline, EU152_CERTIFICATES, max_offset_keV=20.0)
    
    print(f"χ²: {result_baseline.chi2[-1]:.4f}")
    print(f"Matched lines: {len(matches_baseline)}/{len(EU152_CERTIFICATES)}")
    
    # Test periodic smoothing with different j values
    j_values = [10, 20, 50]
    results = {}
    
    for j in j_values:
        print(f"\n" + "=" * 80)
        print(f"TESTING j = {j} (smooth every {j} iterations)")
        print("=" * 80)
        
        result = run_mlem(y, h, n_iter=300, smooth_every=j, final_smooth=False)
        peaks = improved_peak_detection(result.x, e_true, prominence=0.01, min_separation_keV=15.0)
        matches, _, _ = match_peaks_to_certificates(peaks, EU152_CERTIFICATES, max_offset_keV=20.0)
        
        chi2_delta = result.chi2[-1] - result_baseline.chi2[-1]
        matched_delta = len(matches) - len(matches_baseline)
        
        print(f"χ²: {result.chi2[-1]:.4f} (Δ: {chi2_delta:+.4f})")
        print(f"Matched lines: {len(matches)}/{len(EU152_CERTIFICATES)} (Δ: {matched_delta:+d})")
        
        results[j] = {
            'result': result,
            'peaks': peaks,
            'matches': matches,
            'chi2': result.chi2[-1],
            'chi2_delta': chi2_delta,
            'matched': len(matches),
            'matched_delta': matched_delta,
        }
    
    # Create comparison plots
    print("\n" + "=" * 80)
    print("CREATING COMPARISON PLOTS")
    print("=" * 80)
    
    e_true_mev = e_true / 1000.0
    
    # Plot 1: χ² comparison
    fig1, ax = plt.subplots(figsize=(8, 5))
    j_labels = ['Baseline (0)'] + [f'j={j}' for j in j_values]
    chi2_values = [result_baseline.chi2[-1]] + [results[j]['chi2'] for j in j_values]
    ax.bar(j_labels, chi2_values, color=['gray'] + ['blue'] * len(j_values))
    ax.set_ylabel('χ²')
    ax.set_title('χ² Comparison (Eu152)')
    ax.grid(True, alpha=0.3, axis='y')
    fig1.tight_layout()
    out1 = OUT_DIR / "chi2_comparison.png"
    fig1.savefig(out1, dpi=200)
    print(f"  Saved: {out1}")
    plt.close(fig1)
    
    # Plot 2: Reconstruction comparison for j that shows most difference
    best_j = max(j_values, key=lambda j: abs(results[j]['chi2_delta']))
    fig2, ax = plt.subplots(figsize=(12, 6))
    ax.plot(e_true_mev, result_baseline.x, 'k-', linewidth=1.5, alpha=0.7, label=f'Baseline (χ²={result_baseline.chi2[-1]:.2f})')
    ax.plot(e_true_mev, results[best_j]['result'].x, 'r-', linewidth=1.5, alpha=0.7, label=f'j={best_j} (χ²={results[best_j]["chi2"]:.2f})')
    
    # Add certificate lines
    for cert_kev, name in EU152_CERTIFICATES:
        ax.axvline(cert_kev / 1000.0, color='gray', linestyle=':', linewidth=0.5, alpha=0.4)
    
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title(f'Eu152 Reconstruction Comparison (Baseline vs j={best_j})')
    ax.legend()
    ax.set_xlim(0, max(e_true_mev) * 1.1)
    fig2.tight_layout()
    out2 = OUT_DIR / f"reconstruction_comparison_j{best_j}.png"
    fig2.savefig(out2, dpi=200)
    print(f"  Saved: {out2}")
    plt.close(fig2)
    
    # Plot 3: Zoom on 411/444 keV
    fig3, ax = plt.subplots(figsize=(10, 6))
    ax.plot(e_true_mev, result_baseline.x, 'k-', linewidth=1.5, alpha=0.7, label='Baseline')
    ax.plot(e_true_mev, results[best_j]['result'].x, 'r-', linewidth=1.5, alpha=0.7, label=f'j={best_j}')
    ax.axvline(0.411, color='blue', linestyle='--', linewidth=1, label='411 keV')
    ax.axvline(0.444, color='green', linestyle='--', linewidth=1, label='444 keV')
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title('Close-Line Resolution: 411/444 keV')
    ax.legend()
    ax.set_xlim(0.35, 0.50)
    fig3.tight_layout()
    out3 = OUT_DIR / f"zoom_411_444_keV_j{best_j}.png"
    fig3.savefig(out3, dpi=200)
    print(f"  Saved: {out3}")
    plt.close(fig3)
    
    # Plot 4: Zoom on 1086/1112 keV
    fig4, ax = plt.subplots(figsize=(10, 6))
    ax.plot(e_true_mev, result_baseline.x, 'k-', linewidth=1.5, alpha=0.7, label='Baseline')
    ax.plot(e_true_mev, results[best_j]['result'].x, 'r-', linewidth=1.5, alpha=0.7, label=f'j={best_j}')
    ax.axvline(1.086, color='blue', linestyle='--', linewidth=1, label='1086 keV')
    ax.axvline(1.112, color='green', linestyle='--', linewidth=1, label='1112 keV')
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title('Close-Line Resolution: 1086/1112 keV')
    ax.legend()
    ax.set_xlim(1.05, 1.15)
    fig4.tight_layout()
    out4 = OUT_DIR / f"zoom_1086_1112_keV_j{best_j}.png"
    fig4.savefig(out4, dpi=200)
    print(f"  Saved: {out4}")
    plt.close(fig4)
    
    # Generate report
    report_path = OUT_DIR / "phase4_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 4: PERIODIC SMOOTHING REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("OBJECTIVE\n")
        f.write("-" * 80 + "\n")
        f.write("Test the paper's periodic smoothing to suppress oscillations during MLEM.\n")
        f.write("Paper states smoothing is applied after every j iterations, but j is not specified.\n")
        f.write("Tested values: j = 10, 20, 50 (NOT paper-authentic)\n\n")
        
        f.write("BASELINE B (no smoothing)\n")
        f.write("-" * 80 + "\n")
        f.write(f"χ²: {result_baseline.chi2[-1]:.4f}\n")
        f.write(f"Matched lines: {len(matches_baseline)}/{len(EU152_CERTIFICATES)}\n\n")
        
        f.write("PERIODIC SMOOTHING RESULTS (Eu152)\n")
        f.write("=" * 80 + "\n")
        f.write("j value | χ²   | Δχ²  | Matched | ΔMatched | Decision\n")
        f.write("-" * 65 + "\n")
        
        for j in j_values:
            f.write(f"{j:7d} | {results[j]['chi2']:5.4f} | {results[j]['chi2_delta']:+6.4f} | {results[j]['matched']:7d} | {results[j]['matched_delta']:+8d} | ")
            
            # Smoothing that increases χ² is not beneficial
            if results[j]['chi2_delta'] > 0.5:
                f.write("REJECTED (χ² degraded)\n")
            elif abs(results[j]['chi2_delta']) < 0.1 and abs(results[j]['matched_delta']) < 1:
                f.write("REJECTED (no improvement)\n")
            else:
                f.write("ACCEPTED\n")
        
        f.write("\nCONCLUSION\n")
        f.write("=" * 80 + "\n")
        
        # Determine if any j showed beneficial difference
        beneficial_j = None
        for j in j_values:
            if results[j]['chi2_delta'] < -0.1:  # χ² improved
                beneficial_j = j
                break
        
        if beneficial_j is None:
            f.write("No beneficial difference observed for any tested j value.\n")
            f.write("All tested j values increased χ² (degradation).\n")
            f.write("Periodic smoothing: REJECTED\n")
            f.write("Baseline B retained (no smoothing)\n")
        else:
            f.write(f"j = {beneficial_j} showed beneficial χ² improvement.\n")
            f.write(f"Periodic smoothing with j = {beneficial_j}: ACCEPTED\n")
            f.write("Testing on other isotopes: NOT DONE (stop condition)\n")
        
        f.write("\nNOTE: Final 3-point smoothing NOT tested in this phase.\n")
        f.write("      DRF narrowing NOT tested in this phase.\n")
    
    print(f"\nReport saved: {report_path}")
    
    print("\n" + "=" * 80)
    print("PHASE 4 COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {OUT_DIR}")
    
    # Determine if any j showed beneficial difference
    beneficial_j = None
    for j in j_values:
        if results[j]['chi2_delta'] < -0.1:  # χ² improved
            beneficial_j = j
            break
    
    if beneficial_j is None:
        print("\nCONCLUSION: No beneficial difference observed")
        print("All tested j values increased χ² (degradation)")
        print("Periodic smoothing: REJECTED")
        print("Baseline B retained (no smoothing)")
    else:
        print(f"\nCONCLUSION: j = {beneficial_j} showed beneficial χ² improvement")
        print(f"Periodic smoothing with j = {beneficial_j}: ACCEPTED")
        print("Testing on other isotopes: STOPPED (per instructions)")

if __name__ == "__main__":
    main()