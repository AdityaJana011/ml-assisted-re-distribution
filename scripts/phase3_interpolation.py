"""Phase 3: Interpolation - Refine Energy Grid for Improved Resolution

This script implements and tests the paper's interpolation method to decrease
the width of the initial spectrum channel and improve reconstruction resolution.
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
from scipy.interpolate import interp1d

from src.response_matrix import load_validated_response_matrix, validate_response_matrix
from src.mlem import run_mlem, forward_project, chi2_reduced
from src.synthetic import make_synthetic_distribution, simulate_counts

# Paths
REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "LaBr3 spectrum 1kb"
OUT_DIR = REPO / "results" / "phase3_interpolation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Certificate lines for all isotopes
CERTIFICATES = {
    "Eu152": [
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
    ],
    "Ba133": [
        (81.0, "81 keV"),
        (276.4, "276 keV"),
        (302.9, "303 keV"),
        (356.0, "356 keV"),
        (383.8, "384 keV"),
    ],
    "Co60": [
        (1173.2, "1173 keV"),
        (1332.5, "1332 keV"),
    ],
    "Cs137": [
        (661.7, "662 keV"),
    ],
    "Na22": [
        (511.0, "511 keV (annihil)"),
        (1274.5, "1275 keV"),
    ],
}

def phase3a_establish_current_sampling(h, e_meas, e_true):
    """Document current sampling characteristics."""
    print("=" * 80)
    print("PHASE 3A: ESTABLISH CURRENT SAMPLING")
    print("=" * 80)
    
    print(f"\nCurrent Sampling Characteristics:")
    print(f"  Measured-spectrum energy step: {e_meas[1] - e_meas[0]:.1f} keV")
    print(f"  H measured-energy step: {e_meas[1] - e_meas[0]:.1f} keV")
    print(f"  H true-energy step: {e_true[1] - e_true[0]:.0f} keV")
    print(f"  Number of measured bins: {len(e_meas)}")
    print(f"  Number of true bins: {len(e_true)}")
    print(f"  Measured energy range: {e_meas[0]:.1f}–{e_meas[-1]:.1f} keV")
    print(f"  True energy range: {e_true[0]:.0f}–{e_true[-1]:.0f} keV")
    print(f"  Reconstruction grid: E_true grid ({len(e_true)} bins, {e_true[1] - e_true[0]:.0f} keV step)")
    
    print(f"\nInterpolation Target:")
    print(f"  Grid to be changed: TRUE ENERGY GRID (reconstruction grid)")
    print(f"  Reason: 10 keV true-energy step is too coarse for close-line resolution")
    print(f"  Goal: Refine to 5 keV (2×) or 2.5 keV (4×) for better resolution")
    
    return {
        'e_meas_step': e_meas[1] - e_meas[0],
        'e_true_step': e_true[1] - e_true[0],
        'n_meas': len(e_meas),
        'n_true': len(e_true),
    }

def interpolate_response_matrix(h, e_meas, e_true, factor):
    """Interpolate response matrix to finer true-energy grid.
    
    Parameters
    ----------
    h : array
        Response matrix (n_meas × n_true)
    e_meas : array
        Measured energy grid (keV)
    e_true : array
        Original true energy grid (keV)
    factor : int
        Interpolation factor for true-energy grid
    
    Returns
    -------
    h_interp : array
        Interpolated response matrix
    e_true_interp : array
        Interpolated true energy grid
    """
    # Create finer true-energy grid
    step = (e_true[1] - e_true[0]) / factor
    e_min = e_true[0]
    e_max = e_true[-1]
    e_true_fine = np.arange(e_min, e_max + step, step)
    
    # Interpolate each row (response at each measured energy as function of true energy)
    # This is the correct approach: for each measured energy, interpolate H[j, :] vs e_true
    h_fine = np.zeros((h.shape[0], len(e_true_fine)))
    
    for j in range(h.shape[0]):
        row = h[j, :]  # Response at measured energy j as function of true energy
        f = interp1d(e_true, row, kind='linear', bounds_error=False, fill_value=0.0)
        h_fine[j, :] = f(e_true_fine)
    
    # Renormalize columns to preserve probability
    for j in range(h_fine.shape[1]):
        col_sum = h_fine[:, j].sum()
        if col_sum > 0:
            h_fine[:, j] /= col_sum
    
    return h_fine, e_true_fine

def phase3b_implementation_test(h, e_meas, e_true, sampling_info):
    """Test interpolation implementation."""
    print("\n" + "=" * 80)
    print("PHASE 3B: IMPLEMENT INTERPOLATION")
    print("=" * 80)
    
    # NOTE: We do NOT interpolate the measured spectrum y.
    # Only interpolate the response matrix H's true-energy dimension.
    # The measured energy grid stays the same (6100 bins, 1 keV step).
    # The true energy grid is refined for better reconstruction resolution.
    
    print(f"\nInterpolation approach:")
    print(f"  Measured spectrum y: NOT interpolated (keep original 6100 bins)")
    print(f"  Response matrix H: Interpolate only true-energy dimension")
    print(f"  Reason: Refine reconstruction grid without changing measured data")
    
    # Test response matrix interpolation
    print(f"\n  Testing response matrix interpolation...")
    h_2x, e_true_2x = interpolate_response_matrix(h, e_meas, e_true, 2)
    print(f"    Original H shape: {h.shape}")
    print(f"    2× H shape: {h_2x.shape}")
    print(f"    Original E_true step: {e_true[1] - e_true[0]:.0f} keV")
    print(f"    2× E_true step: {e_true_2x[1] - e_true_2x[0]:.1f} keV")
    
    h_4x, e_true_4x = interpolate_response_matrix(h, e_meas, e_true, 4)
    print(f"    4× H shape: {h_4x.shape}")
    print(f"    4× E_true step: {e_true_4x[1] - e_true_4x[0]:.1f} keV")
    
    return {
        '2x': {'h': h_2x, 'e_true': e_true_2x},
        '4x': {'h': h_4x, 'e_true': e_true_4x},
    }

def phase3c_forward_model_test(h, e_meas, e_true, h_2x, e_true_2x, h_4x, e_true_4x):
    """Test forward model consistency after interpolation."""
    print("\n" + "=" * 80)
    print("PHASE 3C: FORWARD MODEL CONSISTENCY")
    print("=" * 80)
    
    test_energies = [411, 444, 1086, 1112]
    
    print(f"\nTesting forward model: H @ x for delta spectra")
    print(f"{'E_true':>8s} {'Original Peak':>15s} {'2× Peak':>12s} {'4× Peak':>12s}")
    print("-" * 60)
    
    for energy in test_energies:
        if energy > e_true[-1]:
            continue
        
        # Original
        x_delta = np.zeros_like(e_true)
        idx = np.argmin(np.abs(e_true - energy))
        x_delta[idx] = 1.0
        y_orig = h @ x_delta
        peak_orig = e_meas[np.argmax(y_orig)]
        
        # 2×
        x_delta_2x = np.zeros_like(e_true_2x)
        idx_2x = np.argmin(np.abs(e_true_2x - energy))
        x_delta_2x[idx_2x] = 1.0
        y_2x = h_2x @ x_delta_2x
        peak_2x = e_meas[np.argmax(y_2x)]
        
        # 4×
        x_delta_4x = np.zeros_like(e_true_4x)
        idx_4x = np.argmin(np.abs(e_true_4x - energy))
        x_delta_4x[idx_4x] = 1.0
        y_4x = h_4x @ x_delta_4x
        peak_4x = e_meas[np.argmax(y_4x)]
        
        print(f"{energy:8.0f} {peak_orig:15.1f} {peak_2x:12.1f} {peak_4x:12.1f}")
    
    # Test two-line spectra
    print(f"\nTesting two-line spectra:")
    
    # 411 + 444 keV
    x_two_orig = np.zeros_like(e_true)
    idx1 = np.argmin(np.abs(e_true - 411))
    idx2 = np.argmin(np.abs(e_true - 444))
    x_two_orig[idx1] = 1.0
    x_two_orig[idx2] = 1.0
    y_two_orig = h @ x_two_orig
    peak_two_orig = e_meas[np.argmax(y_two_orig)]
    
    x_two_2x = np.zeros_like(e_true_2x)
    idx1_2x = np.argmin(np.abs(e_true_2x - 411))
    idx2_2x = np.argmin(np.abs(e_true_2x - 444))
    x_two_2x[idx1_2x] = 1.0
    x_two_2x[idx2_2x] = 1.0
    y_two_2x = h_2x @ x_two_2x
    peak_two_2x = e_meas[np.argmax(y_two_2x)]
    
    print(f"  411 + 444 keV: Original peak at {peak_two_orig:.1f} keV, 2× peak at {peak_two_2x:.1f} keV")
    
    # 1086 + 1112 keV
    x_two_orig = np.zeros_like(e_true)
    idx1 = np.argmin(np.abs(e_true - 1086))
    idx2 = np.argmin(np.abs(e_true - 1112))
    x_two_orig[idx1] = 1.0
    x_two_orig[idx2] = 1.0
    y_two_orig = h @ x_two_orig
    peak_two_orig = e_meas[np.argmax(y_two_orig)]
    
    x_two_2x = np.zeros_like(e_true_2x)
    idx1_2x = np.argmin(np.abs(e_true_2x - 1086))
    idx2_2x = np.argmin(np.abs(e_true_2x - 1112))
    x_two_2x[idx1_2x] = 1.0
    x_two_2x[idx2_2x] = 1.0
    y_two_2x = h_2x @ x_two_2x
    peak_two_2x = e_meas[np.argmax(y_two_2x)]
    
    print(f"  1086 + 1112 keV: Original peak at {peak_two_orig:.1f} keV, 2× peak at {peak_two_2x:.1f} keV")

def load_spectrum(isotope, shape):
    """Load spectrum for given isotope."""
    filepath = DATA_DIR / f"LaBr3_{isotope}_5mC.txt"
    if not filepath.exists():
        return None, None, None
    
    data = np.loadtxt(filepath)
    e_spectrum = data[:, 0]
    counts = data[:, 1]
    
    # Zero-pad to match H rows
    y = np.zeros(shape[0])
    n_copy = min(len(counts), shape[0])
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

def phase3d_run_mlem(h, e_meas, e_true, interp_data):
    """Run MLEM with different interpolation factors."""
    print("\n" + "=" * 80)
    print("PHASE 3D: RUN MLEM WITH INTERPOLATION")
    print("=" * 80)
    
    results = {}
    
    for factor in [1, 2, 4]:
        print(f"\n--- Factor {factor}× ---")
        
        if factor == 1:
            h_curr = h
            e_true_curr = e_true
        elif factor == 2:
            h_curr = interp_data['2x']['h']
            e_true_curr = interp_data['2x']['e_true']
        elif factor == 4:
            h_curr = interp_data['4x']['h']
            e_true_curr = interp_data['4x']['e_true']
        
        results[factor] = {}
        
        for isotope in CERTIFICATES.keys():
            print(f"  Processing {isotope}...")
            
            # Load spectrum
            y, _, _ = load_spectrum(isotope, h.shape)
            if y is None:
                print(f"    Skipping {isotope}: file not found")
                continue
            
            # Do NOT interpolate measured spectrum - only response matrix is interpolated
            # y stays at original 6100 bins
            
            # Run MLEM (300 iterations, no smoothing)
            result = run_mlem(y, h_curr, n_iter=300, smooth_every=0, final_smooth=False)
            
            # Peak detection
            peaks = improved_peak_detection(result.x, e_true_curr, prominence=0.01, min_separation_keV=15.0)
            matches, _, _ = match_peaks_to_certificates(peaks, CERTIFICATES[isotope], max_offset_keV=20.0)
            
            # Close-line resolution
            close_pairs = [(411.1, 443.9), (1085.8, 1112.1)] if isotope == "Eu152" else []
            close_res = analyze_close_line_resolution(result.x, e_true_curr, close_pairs)
            
            results[factor][isotope] = {
                'chi2': result.chi2[-1],
                'matched_lines': len(matches),
                'total_lines': len(CERTIFICATES[isotope]),
                'result': result,
                'peaks': peaks,
                'matches': matches,
                'close_resolution': close_res,
            }
            
            print(f"    χ²: {result.chi2[-1]:.4f}")
            print(f"    Matched lines: {len(matches)}/{len(CERTIFICATES[isotope])}")
    
    return results

def phase3e_measure_effect(results, e_true_original):
    """Measure effect of interpolation."""
    print("\n" + "=" * 80)
    print("PHASE 3E: MEASURE INTERPOLATION EFFECT")
    print("=" * 80)
    
    print(f"\nComparison Table:")
    print(f"{'Isotope':>8s} {'Factor':>6s} {'χ²':>8s} {'Matched':>8s} {'Chi2 Δ':>8s}")
    print("-" * 50)
    
    for isotope in CERTIFICATES.keys():
        if isotope not in results[1]:
            continue
        
        chi2_1x = results[1][isotope]['chi2']
        matched_1x = results[1][isotope]['matched_lines']
        
        for factor in [2, 4]:
            if isotope in results[factor]:
                chi2_curr = results[factor][isotope]['chi2']
                matched_curr = results[factor][isotope]['matched_lines']
                chi2_delta = chi2_curr - chi2_1x
                
                print(f"{isotope:>8s} {factor:>4d}× {chi2_curr:>8.4f} {matched_curr:>8d} {chi2_delta:>+8.4f}")
    
    # Close-line resolution analysis
    print(f"\nClose-Line Resolution Analysis (Eu152):")
    for factor in [1, 2, 4]:
        if "Eu152" in results[factor]:
            close_res = results[factor]["Eu152"]["close_resolution"]
            for pair, data in close_res.items():
                print(f"  {factor}×, {pair[0]:.0f}/{pair[1]:.0f} keV: {'RESOLVED' if data['resolved'] else 'NOT RESOLVED'}")

def phase3f_avoid_artificial_resolution(h, e_meas, e_true, interp_data):
    """Test for artificial resolution introduction."""
    print("\n" + "=" * 80)
    print("PHASE 3F: AVOID ARTIFICIAL RESOLUTION")
    print("=" * 80)
    
    print(f"\nTesting with synthetic spectra of known structure...")
    
    test_cases = [
        ("single isolated line", 1000),
        ("two well-separated lines", [500, 1500]),
        ("two closely spaced lines", [1086, 1112]),
    ]
    
    for case_name, energies in test_cases:
        print(f"\n  {case_name}:")
        
        if isinstance(energies, list):
            x_true = np.zeros_like(e_true)
            for e in energies:
                if e <= e_true[-1]:
                    idx = np.argmin(np.abs(e_true - e))
                    x_true[idx] = 1.0
        else:
            x_true = np.zeros_like(e_true)
            idx = np.argmin(np.abs(e_true - energies))
            x_true[idx] = 1.0
        
        # Forward project
        y_clean = h @ x_true
        y_noisy = simulate_counts(h, x_true, total_counts=1e5, seed=42)[1]
        
        # Reconstruct with different factors
        for factor in [1, 2]:
            if factor == 1:
                h_curr = h
                e_true_curr = e_true
            elif factor == 2:
                h_curr = interp_data['2x']['h']
                e_true_curr = interp_data['2x']['e_true']
            
            # Do NOT interpolate measured spectrum - only response matrix
            y_curr = y_noisy
            
            result = run_mlem(y_curr, h_curr, n_iter=300, smooth_every=0, final_smooth=False)
            peaks = improved_peak_detection(result.x, e_true_curr, prominence=0.01, min_separation_keV=15.0)
            
            print(f"    {factor}×: {len(peaks)} peaks detected")
            for p in peaks:
                print(f"      {p[0]:.1f} keV")

def main():
    """Run Phase 3 interpolation tests."""
    print("PHASE 3: INTERPOLATION")
    print("=" * 80)
    
    # Load validated response matrix
    print("Loading validated response matrix...")
    drf_obj = load_validated_response_matrix()
    h = drf_obj.h
    e_meas = drf_obj.e_meas_keV
    e_true = drf_obj.e_true_keV
    
    # Phase 3A: Establish current sampling
    sampling_info = phase3a_establish_current_sampling(h, e_meas, e_true)
    
    # Phase 3B: Implement interpolation
    interp_data = phase3b_implementation_test(h, e_meas, e_true, sampling_info)
    
    # Phase 3C: Forward model consistency
    phase3c_forward_model_test(h, e_meas, e_true, 
                                interp_data['2x']['h'], interp_data['2x']['e_true'],
                                interp_data['4x']['h'], interp_data['4x']['e_true'])
    
    # Phase 3D: Run MLEM
    results = phase3d_run_mlem(h, e_meas, e_true, interp_data)
    
    # Phase 3E: Measure effect
    phase3e_measure_effect(results, e_true)
    
    # Phase 3F: Avoid artificial resolution
    phase3f_avoid_artificial_resolution(h, e_meas, e_true, interp_data)
    
    print("\n" + "=" * 80)
    print("PHASE 3 COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {OUT_DIR}")
    print("\nNEXT STEP: Evaluate results and decide whether to retain interpolation")

if __name__ == "__main__":
    main()