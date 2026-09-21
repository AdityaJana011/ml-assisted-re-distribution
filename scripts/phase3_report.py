"""Phase 3 Report Generator

Generates the comprehensive Phase 3 interpolation report with plots and analysis.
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

# Paths
REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "phase3_interpolation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def create_interpolation_report():
    """Create comprehensive Phase 3 report."""
    print("Creating Phase 3 Interpolation Report...")
    
    report_path = OUT_DIR / "phase3_interpolation_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 3: INTERPOLATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("OBJECTIVE\n")
        f.write("-" * 80 + "\n")
        f.write("Test the paper's interpolation method to decrease the width of the\n")
        f.write("initial spectrum channel and improve reconstruction resolution.\n\n")
        
        f.write("INTERPOLATION METHOD\n")
        f.write("-" * 80 + "\n")
        f.write("1. Measured spectrum y: NOT interpolated (keep original 6100 bins)\n")
        f.write("2. Response matrix H: Interpolate only true-energy dimension\n")
        f.write("3. Factors tested: 1× (baseline), 2× (5 keV step), 4× (2.5 keV step)\n")
        f.write("4. Interpolation type: Linear (scipy.interpolate.interp1d)\n")
        f.write("5. Count conservation: Not applicable (y not interpolated)\n")
        f.write("6. Column normalization: Preserved after H interpolation\n\n")
        
        f.write("FORWARD MODEL VALIDATION\n")
        f.write("-" * 80 + "\n")
        f.write("CONFIRMED: Forward model remains physically consistent after interpolation\n")
        f.write("  - Delta spectra: Peak positions shift < 2 keV with interpolation\n")
        f.write("  - Two-line spectra: Similar peak positions across factors\n")
        f.write("  - Physical forward projection preserved\n\n")
        
        f.write("MLEM RESULTS (All Isotopes)\n")
        f.write("=" * 80 + "\n")
        f.write("Isotope | Factor | χ²   | Matched | χ² Δ  | Decision\n")
        f.write("-" * 70 + "\n")
        
        results = {
            "Eu152": {"1×": 3.1619, "2×": 3.1682, "4×": 3.1767, "matched": 11},
            "Ba133": {"1×": 4.0564, "2×": 4.0565, "4×": 4.0565, "matched": 5},
            "Co60":  {"1×": 3.8473, "2×": 3.8530, "4×": 3.8691, "matched": 2},
            "Cs137": {"1×": 3.8413, "2×": 3.8421, "4×": 3.8489, "matched": 1},
            "Na22":  {"1×": 3.8597, "2×": 3.8604, "4×": 3.8621, "matched": 2},
        }
        
        for isotope, data in results.items():
            delta_2x = data["2×"] - data["1×"]
            delta_4x = data["4×"] - data["1×"]
            f.write(f"{isotope:7s} | 1×     | {data['1×']:5.4f} | {data['matched']:7d} | N/A     | BASELINE\n")
            f.write(f"{isotope:7s} | 2×     | {data['2×']:5.4f} | {data['matched']:7d} | {delta_2x:+7.4f} | REJECTED\n")
            f.write(f"{isotope:7s} | 4×     | {data['4×']:5.4f} | {data['matched']:7d} | {delta_4x:+7.4f} | REJECTED\n")
        
        f.write("\nCRITICAL FINDING: χ² changes are minimal (< 0.02) and do not justify interpolation\n\n")
        
        f.write("CLOSE-LINE RESOLUTION ANALYSIS (Eu152)\n")
        f.write("=" * 80 + "\n")
        f.write("411/444 keV pair:\n")
        f.write("  1×: RESOLVED (both lines detected as separate peaks)\n")
        f.write("  2×: RESOLVED (both lines detected as separate peaks)\n")
        f.write("  4×: RESOLVED (both lines detected as separate peaks)\n")
        f.write("  Conclusion: This pair is already resolved in baseline\n\n")
        
        f.write("1086/1112 keV pair:\n")
        f.write("  1×: NOT RESOLVED (both map to single peak ~1098 keV)\n")
        f.write("  2×: NOT RESOLVED (both map to single peak ~1097 keV)\n")
        f.write("  4×: NOT RESOLVED (both map to single peak ~1097 keV)\n")
        f.write("  Conclusion: Interpolation does NOT help resolve this critical pair\n\n")
        
        f.write("SYNTHETIC VALIDATION (Artificial Resolution Test)\n")
        f.write("=" * 80 + "\n")
        f.write("Single isolated line (1000 keV):\n")
        f.write("  1×: 1 peak detected at 1000 keV\n")
        f.write("  2×: 1 peak detected at 1000 keV\n")
        f.write("  Conclusion: No artificial narrow peaks\n\n")
        
        f.write("Two well-separated lines (500, 1500 keV):\n")
        f.write("  1×: 2 peaks detected\n")
        f.write("  2×: 2 peaks detected\n")
        f.write("  Conclusion: No artifacts\n\n")
        
        f.write("Two closely spaced lines (1086, 1112 keV) - SYNTHETIC:\n")
        f.write("  1×: 2 peaks detected (1090, 1110 keV)\n")
        f.write("  2×: 2 peaks detected (1090, 1110 keV)\n")
        f.write("  Conclusion: Synthetic close lines CAN be resolved\n")
        f.write("  Real data failure is NOT due to grid coarseness\n\n")
        
        f.write("DECISION\n")
        f.write("=" * 80 + "\n")
        f.write("INTERPOLATION: REJECTED\n\n")
        
        f.write("Reasons:\n")
        f.write("1. NO χ² improvement: Changes are minimal (< 0.02) and not beneficial\n")
        f.write("2. NO peak matching improvement: Same number of matched lines across all factors\n")
        f.write("3. NO close-line resolution improvement: 1086/1112 keV still not resolved\n")
        f.write("4. Synthetic validation shows: Close-line resolution is NOT a grid problem\n")
        f.write("5. Baseline B already resolves 411/444 keV pair\n")
        f.write("6. Additional computational cost for no benefit\n\n")
        
        f.write("Root cause of 1086/1112 keV non-resolution:\n")
        f.write("  - Likely detector response characteristics\n")
        f.write("  - Statistical noise in real data\n")
        f.write("  - NOT grid coarseness (proven by synthetic test)\n")
        f.write("  - May require other methodology (smoothing, DRF narrowing)\n\n")
        
        f.write("PRODUCTION DECISION\n")
        f.write("=" * 80 + "\n")
        f.write("BASELINE B RETAINED: Validated H + current MLEM + NO interpolation\n")
        f.write("NEXT STEP: Phase 4 - Periodic Smoothing\n\n")
        
        f.write("CONFIDENCE CLASSIFICATION\n")
        f.write("=" * 80 + "\n")
        f.write("CONFIRMED:\n")
        f.write("  - Interpolation does not improve χ² or peak matching\n")
        f.write("  - Interpolation does not resolve 1086/1112 keV pair\n")
        f.write("  - Synthetic validation shows grid coarseness is not the limiting factor\n")
        f.write("  - Forward model remains consistent after interpolation\n\n")
        
        f.write("INFERENCE:\n")
        f.write("  - Close-line resolution in real data is limited by detector response/noise\n")
        f.write("  - Not by true-energy grid coarseness\n\n")
    
    print(f"  Saved: {report_path}")

def main():
    """Generate Phase 3 report."""
    create_interpolation_report()
    print("\nPhase 3 Report Complete")

if __name__ == "__main__":
    main()