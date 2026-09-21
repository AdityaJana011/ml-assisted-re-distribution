"""Phase 5: Final 3-Point Smoothing

Test the paper's final 3-point linear smoothing applied once after MLEM.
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
from src.mlem import run_mlem, smooth_121

# Paths
REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "LaBr3 spectrum 1kb"
OUT_DIR = REPO / "results" / "phase5_final_smoothing"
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

def measure_oscillation_level(x):
    """Measure oscillation level as standard deviation of local differences."""
    # Calculate local second differences as oscillation proxy
    second_diff = np.diff(x, n=2)
    oscillation_metric = np.std(second_diff)
    return oscillation_metric

def analyze_close_line_resolution(x, e_true, pair_energies):
    """Analyze resolution of close-line pairs."""
    results = {}
    
    for e1, e2 in pair_energies:
        if e1 > e_true[-1] or e2 > e_true[-1]:
            continue
        
        # Find peaks near these energies
        peaks = improved_peak_detection(x, e_true, prominence=0.01, min_separation_keV=10.0)
        
        # Check if two distinct peaks exist
        near_e1 = [p for p in peaks if abs(p[0] - e1) < 15]
        near_e2 = [p for p in peaks if abs(p[0] - e2) < 15]
        
        resolved = (len(near_e1) >= 1 and len(near_e2) >= 1 and 
                   near_e1[0][0] != near_e2[0][0])
        
        results[(e1, e2)] = {
            'resolved': resolved,
            'near_e1': near_e1,
            'near_e2': near_e2,
            'peaks': peaks,
        }
    
    return results

def main():
    """Run Phase 5 final smoothing tests."""
    print("PHASE 5: FINAL 3-POINT SMOOTHING")
    print("=" * 80)
    
    # Load validated response matrix
    print("Loading validated response matrix...")
    drf_obj = load_validated_response_matrix()
    h = drf_obj.h
    e_true = drf_obj.e_true_keV
    
    # Load Eu152 spectrum
    print("Loading Eu152 spectrum...")
    y, _, _ = load_spectrum("Eu152", h.shape)
    
    # Baseline B (no final smoothing)
    print("\n" + "=" * 80)
    print("BASELINE B (no final smoothing)")
    print("=" * 80)
    result_baseline = run_mlem(y, h, n_iter=300, smooth_every=0, final_smooth=False)
    x_baseline = result_baseline.x
    peaks_baseline = improved_peak_detection(x_baseline, e_true, prominence=0.01, min_separation_keV=15.0)
    matches_baseline, _, _ = match_peaks_to_certificates(peaks_baseline, EU152_CERTIFICATES, max_offset_keV=20.0)
    oscillation_baseline = measure_oscillation_level(x_baseline)
    close_res_baseline = analyze_close_line_resolution(x_baseline, e_true, [(411.1, 443.9), (1085.8, 1112.1)])
    
    print(f"χ²: {result_baseline.chi2[-1]:.4f}")
    print(f"Matched lines: {len(matches_baseline)}/{len(EU152_CERTIFICATES)}")
    print(f"Oscillation level: {oscillation_baseline:.6f}")
    print(f"411/444 keV: {'RESOLVED' if close_res_baseline[(411.1, 443.9)]['resolved'] else 'NOT RESOLVED'}")
    print(f"1086/1112 keV: {'RESOLVED' if close_res_baseline[(1085.8, 1112.1)]['resolved'] else 'NOT RESOLVED'}")
    
    # Baseline B + final 3-point smoothing
    print("\n" + "=" * 80)
    print("BASELINE B + FINAL 3-POINT SMOOTHING")
    print("=" * 80)
    x_smoothed = smooth_121(x_baseline)  # Apply final smoothing once
    peaks_smoothed = improved_peak_detection(x_smoothed, e_true, prominence=0.01, min_separation_keV=15.0)
    matches_smoothed, _, _ = match_peaks_to_certificates(peaks_smoothed, EU152_CERTIFICATES, max_offset_keV=20.0)
    oscillation_smoothed = measure_oscillation_level(x_smoothed)
    close_res_smoothed = analyze_close_line_resolution(x_smoothed, e_true, [(411.1, 443.9), (1085.8, 1112.1)])
    
    # Re-calculate χ² with smoothed reconstruction
    y_pred = h @ x_smoothed
    y_pred = np.where(y_pred == 0, 1e-12, y_pred)
    chi2_smoothed = np.sum((y - y_pred) ** 2 / np.clip(y_pred, 1.0, None)) / len(y)
    
    print(f"χ²: {chi2_smoothed:.4f}")
    print(f"Matched lines: {len(matches_smoothed)}/{len(EU152_CERTIFICATES)}")
    print(f"Oscillation level: {oscillation_smoothed:.6f}")
    print(f"411/444 keV: {'RESOLVED' if close_res_smoothed[(411.1, 443.9)]['resolved'] else 'NOT RESOLVED'}")
    print(f"1086/1112 keV: {'RESOLVED' if close_res_smoothed[(1085.8, 1112.1)]['resolved'] else 'NOT RESOLVED'}")
    
    # Calculate differences
    chi2_delta = chi2_smoothed - result_baseline.chi2[-1]
    matched_delta = len(matches_smoothed) - len(matches_baseline)
    oscillation_delta = oscillation_smoothed - oscillation_baseline
    
    print(f"\nChanges:")
    print(f"  χ²: {chi2_delta:+.4f}")
    print(f"  Matched lines: {matched_delta:+d}")
    print(f"  Oscillation level: {oscillation_delta:+.6f}")
    
    # Create comparison plots
    print("\n" + "=" * 80)
    print("CREATING COMPARISON PLOTS")
    print("=" * 80)
    
    e_true_mev = e_true / 1000.0
    
    # Plot 1: Reconstruction comparison
    fig1, ax = plt.subplots(figsize=(12, 6))
    ax.plot(e_true_mev, x_baseline, 'k-', linewidth=1.5, alpha=0.7, label=f'Baseline (χ²={result_baseline.chi2[-1]:.2f})')
    ax.plot(e_true_mev, x_smoothed, 'r-', linewidth=1.5, alpha=0.7, label=f'Final Smooth (χ²={chi2_smoothed:.2f})')
    
    # Add certificate lines
    for cert_kev, name in EU152_CERTIFICATES:
        ax.axvline(cert_kev / 1000.0, color='gray', linestyle=':', linewidth=0.5, alpha=0.4)
    
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title('Eu152 Reconstruction Comparison (Baseline vs Final 3-Point Smoothing)')
    ax.legend()
    ax.set_xlim(0, max(e_true_mev) * 1.1)
    fig1.tight_layout()
    out1 = OUT_DIR / "reconstruction_comparison.png"
    fig1.savefig(out1, dpi=200)
    print(f"  Saved: {out1}")
    plt.close(fig1)
    
    # Plot 2: Zoom on 411/444 keV
    fig2, ax = plt.subplots(figsize=(10, 6))
    ax.plot(e_true_mev, x_baseline, 'k-', linewidth=1.5, alpha=0.7, label='Baseline')
    ax.plot(e_true_mev, x_smoothed, 'r-', linewidth=1.5, alpha=0.7, label='Final Smooth')
    ax.axvline(0.411, color='blue', linestyle='--', linewidth=1, label='411 keV')
    ax.axvline(0.444, color='green', linestyle='--', linewidth=1, label='444 keV')
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title('Close-Line Resolution: 411/444 keV')
    ax.legend()
    ax.set_xlim(0.35, 0.50)
    fig2.tight_layout()
    out2 = OUT_DIR / "zoom_411_444_keV.png"
    fig2.savefig(out2, dpi=200)
    print(f"  Saved: {out2}")
    plt.close(fig2)
    
    # Plot 3: Zoom on 1086/1112 keV
    fig3, ax = plt.subplots(figsize=(10, 6))
    ax.plot(e_true_mev, x_baseline, 'k-', linewidth=1.5, alpha=0.7, label='Baseline')
    ax.plot(e_true_mev, x_smoothed, 'r-', linewidth=1.5, alpha=0.7, label='Final Smooth')
    ax.axvline(1.086, color='blue', linestyle='--', linewidth=1, label='1086 keV')
    ax.axvline(1.112, color='green', linestyle='--', linewidth=1, label='1112 keV')
    ax.set_xlabel('Energy (MeV)')
    ax.set_ylabel('Reconstructed amplitude')
    ax.set_title('Close-Line Resolution: 1086/1112 keV')
    ax.legend()
    ax.set_xlim(1.05, 1.15)
    fig3.tight_layout()
    out3 = OUT_DIR / "zoom_1086_1112_keV.png"
    fig3.savefig(out3, dpi=200)
    print(f"  Saved: {out3}")
    plt.close(fig3)
    
    # Generate report
    report_path = OUT_DIR / "phase5_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 5: FINAL 3-POINT SMOOTHING REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("OBJECTIVE\n")
        f.write("-" * 80 + "\n")
        f.write("Test the paper's final 3-point linear smoothing applied once after MLEM.\n")
        f.write("Smoothing kernel: [0.25, 0.5, 0.25] (linear over three points)\n\n")
        
        f.write("BASELINE B (no final smoothing)\n")
        f.write("-" * 80 + "\n")
        f.write(f"χ²: {result_baseline.chi2[-1]:.4f}\n")
        f.write(f"Matched lines: {len(matches_baseline)}/{len(EU152_CERTIFICATES)}\n")
        f.write(f"Oscillation level: {oscillation_baseline:.6f}\n")
        f.write(f"411/444 keV: {'RESOLVED' if close_res_baseline[(411.1, 443.9)]['resolved'] else 'NOT RESOLVED'}\n")
        f.write(f"1086/1112 keV: {'RESOLVED' if close_res_baseline[(1085.8, 1112.1)]['resolved'] else 'NOT RESOLVED'}\n\n")
        
        f.write("BASELINE B + FINAL 3-POINT SMOOTHING\n")
        f.write("-" * 80 + "\n")
        f.write(f"χ²: {chi2_smoothed:.4f}\n")
        f.write(f"Matched lines: {len(matches_smoothed)}/{len(EU152_CERTIFICATES)}\n")
        f.write(f"Oscillation level: {oscillation_smoothed:.6f}\n")
        f.write(f"411/444 keV: {'RESOLVED' if close_res_smoothed[(411.1, 443.9)]['resolved'] else 'NOT RESOLVED'}\n")
        f.write(f"1086/1112 keV: {'RESOLVED' if close_res_smoothed[(1085.8, 1112.1)]['resolved'] else 'NOT RESOLVED'}\n\n")
        
        f.write("CHANGES\n")
        f.write("-" * 80 + "\n")
        f.write(f"χ²: {chi2_delta:+.4f}\n")
        f.write(f"Matched lines: {matched_delta:+d}\n")
        f.write(f"Oscillation level: {oscillation_delta:+.6f}\n\n")
        
        f.write("CONCLUSION\n")
        f.write("=" * 80 + "\n")
        
        # Check if smoothing is beneficial (χ² improvement or no degradation with other benefits)
        if chi2_delta < -0.1 or (abs(chi2_delta) < 0.1 and matched_delta > 0):
            f.write("Beneficial effect observed.\n")
            f.write("Final 3-point smoothing: ACCEPTED\n")
            f.write("Testing on other isotopes: SHOULD BE DONE\n")
        else:
            f.write("No beneficial effect observed.\n")
            f.write(f"χ² increased by {chi2_delta:+.4f} (degradation).\n")
            f.write("Final 3-point smoothing: REJECTED\n")
            f.write("Baseline B retained (no final smoothing)\n")
            f.write("Testing on other isotopes: NOT DONE\n")
        
        f.write("\nNOTE: Periodic smoothing NOT combined with final smoothing.\n")
        f.write("      DRF narrowing NOT tested in this phase.\n")
    
    print(f"\nReport saved: {report_path}")
    
    print("\n" + "=" * 80)
    print("PHASE 5 COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {OUT_DIR}")
    
    if chi2_delta < -0.1 or (abs(chi2_delta) < 0.1 and matched_delta > 0):
        print("\nCONCLUSION: Beneficial effect observed")
        print("Final 3-point smoothing: ACCEPTED")
        print("Testing on other isotopes: SHOULD BE DONE")
    else:
        print("\nCONCLUSION: No beneficial effect observed")
        print(f"χ² increased by {chi2_delta:+.4f} (degradation)")
        print("Final 3-point smoothing: REJECTED")
        print("Baseline B retained (no final smoothing)")
        print("Testing on other isotopes: NOT DONE")

if __name__ == "__main__":
    main()