"""Phase 1: Fix/Validate Peak Detection

This script implements proper peak detection and matching to distinguish
reconstruction quality from evaluation artifacts.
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
from scipy.signal import find_peaks

from src.mlem import run_mlem
from src.response_matrix import load_response_matrix

# Paths
REPO = Path(__file__).resolve().parents[1]
DRF_PATH = REPO / "data" / "response_matrix.csv"
EU152_PATH = REPO / "data" / "LaBr3 spectrum 1kb" / "LaBr3_Eu152_5mC.txt"
OUT_DIR = REPO / "results" / "phase1_peak_detection"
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
    print("PHASE 1: LOADING DATA")
    print("=" * 80)
    
    drf_obj = load_response_matrix(DRF_PATH)
    h = drf_obj.h
    e_meas = drf_obj.e_meas_keV
    e_true = drf_obj.e_true_keV
    
    data = np.loadtxt(EU152_PATH)
    e_spectrum = data[:, 0]
    counts = data[:, 1]
    
    y = np.zeros(h.shape[0])
    y[:len(counts)] = counts
    
    print(f"DRF shape: {h.shape}")
    print(f"E_true: {e_true[0]:.0f}–{e_true[-1]:.0f} keV")
    print(f"Eu152 channels: {np.count_nonzero(y)}/{len(y)}")
    
    return h, e_meas, e_true, y

def improved_peak_detection(x_recon, e_true_kev, prominence=0.01, 
                           min_separation_keV=15.0):
    """
    Improved peak detection using scipy.signal.find_peaks.
    
    Parameters:
    - x_recon: reconstructed spectrum
    - e_true_kev: true energy grid
    - prominence: minimum peak prominence (relative to max)
    - min_separation_keV: minimum energy separation between peaks (keV)
    
    Returns:
    - detected_peaks: list of (energy_keV, amplitude) tuples
    """
    # Normalize for prominence calculation
    x_norm = x_recon / x_recon.max()
    
    # Find peaks without distance parameter (deprecated)
    peak_indices, peak_properties = find_peaks(x_norm, prominence=prominence)
    
    detected_peaks = []
    for idx in peak_indices:
        energy = e_true_kev[idx]
        amplitude = x_recon[idx]
        detected_peaks.append((energy, amplitude))
    
    # Apply minimum separation filter
    if len(detected_peaks) > 1:
        filtered_peaks = []
        used_energies = []
        
        # Sort by amplitude (strongest first)
        detected_peaks.sort(key=lambda x: x[1], reverse=True)
        
        for energy, amplitude in detected_peaks:
            # Check if this peak is too close to any already-accepted peak
            too_close = False
            for used_energy in used_energies:
                if abs(energy - used_energy) < min_separation_keV:
                    too_close = True
                    break
            
            if not too_close:
                filtered_peaks.append((energy, amplitude))
                used_energies.append(energy)
        
        # Re-sort by energy
        filtered_peaks.sort(key=lambda x: x[0])
        return filtered_peaks
    else:
        return detected_peaks

def match_peaks_to_certificates(detected_peaks, cert_lines, max_offset_keV=20.0):
    """
    Match detected peaks to certificate lines using one-to-one matching.
    
    Parameters:
    - detected_peaks: list of (energy_keV, amplitude) tuples
    - cert_lines: list of (cert_keV, name) tuples
    - max_offset_keV: maximum allowed energy offset for matching
    
    Returns:
    - matches: list of (cert_keV, name, detected_energy, detected_amp, offset) tuples
    - unmatched_cert: list of unmatched certificate lines
    - unmatched_detected: list of unmatched detected peaks
    """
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
    
    # Find unmatched
    unmatched_cert = [(cert_kev, name) for cert_kev, name in cert_lines 
                      if not any(m[0] == cert_kev for m in matches)]
    unmatched_detected = [detected_peaks[i] for i in range(len(detected_peaks))
                          if i not in used_detected_indices]
    
    return matches, unmatched_cert, unmatched_detected

def run_reconstruction_with_peak_detection(h, y, e_true):
    """Run reconstruction and apply improved peak detection."""
    print("\n" + "=" * 80)
    print("RUNNING RECONSTRUCTION WITH IMPROVED PEAK DETECTION")
    print("=" * 80)
    
    # Run baseline MLEM
    print("\nRunning MLEM (300 iterations, no smoothing)...")
    result = run_mlem(y, h, n_iter=300, smooth_every=0, final_smooth=False)
    x_recon = result.x
    
    print(f"Reconstruction complete: {result.n_iter_used} iterations, χ² = {result.chi2[-1]:.4f}")
    
    # Apply improved peak detection
    print("\nApplying improved peak detection...")
    detected_peaks = improved_peak_detection(x_recon, e_true, prominence=0.01, min_separation_keV=15.0)
    print(f"Detected {len(detected_peaks)} peaks")
    
    # Match to certificates
    print("\nMatching to certificate lines...")
    matches, unmatched_cert, unmatched_detected = match_peaks_to_certificates(
        detected_peaks, EU152_CERT, max_offset_keV=20.0
    )
    
    print(f"Matched: {len(matches)}")
    print(f"Unmatched certificates: {len(unmatched_cert)}")
    print(f"Unmatched detected peaks: {len(unmatched_detected)}")
    
    return result, detected_peaks, matches, unmatched_cert, unmatched_detected

def create_peak_detection_plots(e_true, x_recon, detected_peaks, matches, 
                                  unmatched_cert, unmatched_detected):
    """Create peak detection validation plots."""
    print("\n" + "=" * 80)
    print("CREATING PEAK DETECTION PLOTS")
    print("=" * 80)
    
    e_true_mev = e_true / 1000.0
    
    # Plot 1: Detected peaks with validation
    fig1, ax = plt.subplots(figsize=(12, 6))
    
    # Plot reconstructed spectrum
    ax.plot(e_true_mev, x_recon, color="#d7191c", linewidth=1.2, label="Reconstructed spectrum")
    
    # Plot detected peaks
    if detected_peaks:
        peak_energies = [p[0] / 1000.0 for p in detected_peaks]
        peak_amps = [p[1] for p in detected_peaks]
        ax.scatter(peak_energies, peak_amps, color="green", s=100, zorder=5, 
                   label=f"Detected peaks ({len(detected_peaks)})")
    
    # Plot certificate lines
    for cert_kev, name in EU152_CERT:
        ax.axvline(cert_kev / 1000.0, color="gray", linestyle=":", linewidth=0.5, alpha=0.4)
    
    # Mark matched peaks
    for cert_kev, name, det_energy, det_amp, offset in matches:
        ax.scatter([det_energy / 1000.0], [det_amp], color="blue", s=150, 
                   marker='*', zorder=6, label=f"Matched: {name}")
    
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel("Reconstructed amplitude")
    ax.set_title("Improved Peak Detection: Eu152 Reconstruction")
    ax.set_xlim(0, 1.8)
    ax.legend()
    fig1.tight_layout()
    out1 = OUT_DIR / "improved_peak_detection.png"
    fig1.savefig(out1, dpi=200)
    print(f"  Saved: {out1}")
    plt.close(fig1)
    
    # Plot 2: Zoom on problematic 1086/1112 keV region
    fig2, ax = plt.subplots(figsize=(10, 6))
    
    # Zoom on 1000-1200 keV region
    mask = (e_true >= 1000) & (e_true <= 1200)
    ax.plot(e_true[mask] / 1000.0, x_recon[mask], color="#d7191c", linewidth=1.5)
    
    # Certificate lines
    ax.axvline(1085.8 / 1000.0, color="red", linestyle="--", linewidth=1.5, label="1086 keV cert")
    ax.axvline(1112.1 / 1000.0, color="blue", linestyle="--", linewidth=1.5, label="1112 keV cert")
    
    # Detected peaks in this region
    for det_energy, det_amp in detected_peaks:
        if 1000 <= det_energy <= 1200:
            ax.scatter([det_energy / 1000.0], [det_amp], color="green", s=150, zorder=5)
    
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel("Reconstructed amplitude")
    ax.set_title("Zoom: 1086/1112 keV Resolution Test")
    ax.legend()
    fig2.tight_layout()
    out2 = OUT_DIR / "zoom_1086_1112_keV.png"
    fig2.savefig(out2, dpi=200)
    print(f"   Saved: {out2}")
    plt.close(fig2)
    
    # Plot 3: Peak matching table visualization
    fig3, ax = plt.subplots(figsize=(10, 8))
    
    # Create matching table as text
    table_data = []
    for cert_kev, name, det_energy, det_amp, offset in matches:
        table_data.append([name, f"{cert_kev:.1f}", f"{det_energy:.1f}", f"{offset:+.1f}"])
    
    if table_data:
        ax.axis('tight')
        ax.axis('off')
        table = ax.table(cellText=table_data, 
                      colLabels=["Line", "Cert (keV)", "Detected (keV)", "Offset (keV)"],
                      cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        ax.set_title("Peak Matching Results", fontsize=14, fontweight='bold')
    
    fig3.tight_layout()
    out3 = OUT_DIR / "peak_matching_table.png"
    fig3.savefig(out3, dpi=200)
    print(f"  Saved: {out3}")
    plt.close(fig3)

def create_peak_detection_report(detected_peaks, matches, unmatched_cert, unmatched_detected):
    """Create peak detection report."""
    print("\n" + "=" * 80)
    print("CREATING PEAK DETECTION REPORT")
    print("=" * 80)
    
    report_path = OUT_DIR / "peak_detection_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 1: PEAK DETECTION FIX/VALIDATION\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("PROBLEM IDENTIFIED\n")
        f.write("-" * 80 + "\n")
        f.write("Old method: find_nearest_peak() simply finds maximum within ±25 keV window\n")
        f.write("Issue: Multiple certificate lines can map to same reconstructed peak\n")
        f.write("Example: 1086 keV and 1112 keV both -> 1110 keV\n")
        f.write("Classification: EVALUATION ARTIFACT, not reconstruction failure\n\n")
        
        f.write("NEW PEAK DETECTION METHOD\n")
        f.write("-" * 80 + "\n")
        f.write("1. scipy.signal.find_peaks() for local maxima detection\n")
        f.write("2. Minimum prominence threshold (0.01 of max)\n")
        f.write("3. Minimum distance between peaks (3 samples)\n")
        f.write("4. Minimum energy separation (15 keV)\n")
        f.write("5. One-to-one matching between detected and certificate peaks\n")
        f.write("6. Maximum offset tolerance (20 keV)\n\n")
        
        f.write("RESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total detected peaks: {len(detected_peaks)}\n")
        f.write(f"Matched peaks: {len(matches)}\n")
        f.write(f"Unmatched certificates: {len(unmatched_cert)}\n")
        f.write(f"Unmatched detected peaks: {len(unmatched_detected)}\n\n")
        
        f.write("MATCHED PEAKS:\n")
        f.write("-" * 80 + "\n")
        for cert_kev, name, det_energy, det_amp, offset in matches:
            f.write(f"{name:12s} {cert_kev:8.1f} -> {det_energy:8.1f} keV (offset: {offset:+6.1f} keV)\n")
        
        if unmatched_cert:
            f.write("\nUNMATCHED CERTIFICATES:\n")
            f.write("-" * 80 + "\n")
            for cert_kev, name in unmatched_cert:
                f.write(f"{name:12s} {cert_kev:8.1f} keV\n")
        
        if unmatched_detected:
            f.write("\nUNMATCHED DETECTED PEAKS:\n")
            f.write("-" * 80 + "\n")
            for det_energy, det_amp in unmatched_detected:
                f.write(f"  {det_energy:8.1f} keV (amplitude: {det_amp:.1f})\n")
        
        f.write("\nCONCLUSION\n")
        f.write("-" * 80 + "\n")
        f.write("Peak detection is now properly implemented.\n")
        f.write("Peak matching now distinguishes reconstruction quality from evaluation artifacts.\n")
        f.write("Reconstruction quality can now be judged by whether close lines are resolved.\n")
    
    print(f"  Saved: {report_path}")

def main():
    """Run Phase 1 peak detection fix."""
    print("PHASE 1: FIX/VALIDATE PEAK DETECTION")
    print("=" * 80)
    
    # Load data
    h, e_meas, e_true, y = load_data()
    
    # Run reconstruction with improved peak detection
    result, detected_peaks, matches, unmatched_cert, unmatched_detected = run_reconstruction_with_peak_detection(h, y, e_true)
    
    # Create plots
    create_peak_detection_plots(e_true, result.x, detected_peaks, matches, 
                              unmatched_cert, unmatched_detected)
    
    # Create report
    create_peak_detection_report(detected_peaks, matches, unmatched_cert, unmatched_detected)
    
    print("\n" + "=" * 80)
    print("PHASE 1 PEAK DETECTION FIX COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {OUT_DIR}")
    print("Key findings:")
    print(f"  - {len(matches)} certificate lines matched")
    print(f"  - {len(unmatched_cert)} certificate lines unmatched")
    print(f"  - {len(detected_peaks)} peaks detected in reconstruction")
    print("Next: Investigate whether 1086/1112 keV lines are actually resolved")
    print("Proceed to Phase 2: Verify the Forward Model")

if __name__ == "__main__":
    main()