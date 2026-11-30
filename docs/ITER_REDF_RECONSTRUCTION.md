# ITER HXR monitor — REDF reconstruction (reproduction of Patel et al. 2023)

**Status: EXPERIMENTAL, synthetic ITER configuration (not ADITYA-U).** Branch `iter-redf`.

Reference: A. Patel, S. P. Pandya et al., *Reconstruction algorithm for the runaway electron energy distribution function of the ITER hard x-ray monitor*, Phys. Scr. 98, 085604 (2023). The local copy is at `notes/papers/Patel_2023_Phys_Scr_98_085604.pdf`; `notes/` is git-ignored.

## Inputs (from the supervisor, 2026-11-29)

These are copied to `data/iter_hxr/` (git-ignored, like the other data):

| File | Content |
|---|---|
| `detector_response.csv` | D_det, 256×256, photon energy × deposited energy, 0.5–30 MeV in 0.116 MeV bins. The 0.5 MeV threshold and the reduced-optical-coupling broadening are already applied. |
| `{bump,Mono,Gauss,ava}/hxr_forward_REDF*.{csv,npz}` | The test REDFs: paper fig. 16 cases A (bump-on-tail), B (mono-energetic), C (Gaussian) and D (avalanche). Grid 0.1–35 MeV, 350 bins. n_RE = 1.06e15 m⁻³. Pitch angle is 0.1 rad for A–C; D has a 2D (energy × pitch) distribution. |
| `*/hxr_forward_thin_target_spectrum.csv` | Photons entering the detector at θ_d = 90°. |
| `*/hxr_forward_measured_spectrum.csv` | Noise-free measured spectrum, equal to thin-target × D_det (checked exactly). |

**Not supplied:** the transport matrix R_B (electron → photon). Without it we cannot generate new spectra, so it has been rebuilt.

## Rebuilt R_B (`src/iter_hxr.py`)

R_B(E′, E″) = η(E″) · β(E′) · ⟨d²σ/dE″dΩ⟩, where:

- the cross-section is Koch & Motz 2BN (Bethe–Heitler);
- it is averaged over gyro-phase for a line of sight perpendicular to B, using cos ψ = sin θ_p cos φ. Gyro-averaging fits the data much better than placing the electrons in the plane of the line of sight;
- η(E″) collects every factor that depends only on photon energy (shield transmission, crystal absorption, A_det·Ω·chord, plasma composition). It is calibrated jointly on the four thin-target spectra.

Validation (`scripts/iter_validate_rb.py`, figures in `results/iter/rb_validation.*`):

| Case | median / max error on the measured spectrum |
|---|---|
| A bump | 7.2% / 13.3% |
| B mono | 7.6% / 11.4% |
| C Gaussian | 7.6% / 9.9% |
| D avalanche | 0.0% / 26.1% |

The avalanche case is the only one with signal above about 11 MeV. η is therefore fitted to that case alone there, so its near-zero median error is not an independent check. The checks below confirm both the geometry and the E_max definition:

- the test REDFs give E_RE^max = 10.20 / 7.00 / 9.70 MeV, against the paper's table 2 values of 10.25 / 7.23 / 9.55;
- they give I_RE ≈ 10 kA, which is the paper's beam.

## Reconstruction (`scripts/iter_reconstruct.py`)

The steps follow the paper:

1. Take the supervisor's measured spectrum and scale it to N total counts.
2. Drop bins with fewer than 1 expected count, then add Poisson noise.
3. Run ML-EM with smoothing every 20 iterations (2000 iterations), on a 256-bin RE grid from 0.5 to 30 MeV.
4. Below 0.5 MeV, set the density equal to the lowest bin.

The pitch angle is assumed to be 0.1 rad. The inversion uses **our** R_B while the data comes from **theirs**, so the model mismatch is included in the results (no inverse crime). Ten noise draws are made per setting.

% deviation from the test REDF (mean ± std); the full table is in `results/iter/iter_reconstruction.md`:

| Case | counts | E_RE^max | beam energy | n_RE | I_RE |
|---|---|---|---|---|---|
| A bump | 1e5 | +3.2 ± 0.8 | +3.0 ± 1.1 | −15.2 ± 0.6 | −10.6 ± 0.6 |
| B mono | 1e5 | +1.8 ± 0.8 | +7.5 ± 0.8 | +2.3 ± 0.5 | +2.4 ± 0.5 |
| C Gaussian | 1e5 | −10.6 ± 1.8 | +7.5 ± 0.6 | +2.9 ± 0.3 | +3.0 ± 0.3 |
| D avalanche | 1e4 / 1e5 / 1e6 | −58 / −30 / −6 | −33 / +2 / +15 | −5 / +5 / +7 | −4 / +6 / +9 |

For comparison, the paper's tables 2–3 report E_max deviations of 2.3 / 3.2 / 9.7% and beam-energy deviations of 2.4 / 2.9 / 1.4% for A–C. The paper does not state the count level, and its case D uses a different avalanche, with E_max = 9.3 MeV rather than 31.5 MeV.

### What the numbers say

- **A–C meet the ITER requirement** (E_max within 20%, I_RE within 30%) from 10⁴ counts upward. That is about 1–2 s at 10 kA, or about 10 ms at the paper's maximum of ~10⁶ counts/s.
- **The beam energy is about 7% too high for B and C.** This matches the ~7% mismatch between our R_B and theirs, and it should disappear with their generator code.
- **A's n_RE and I_RE are 10–15% low.** The bump REDF has most of its electrons below 0.5 MeV, where the paper's constant-density extrapolation underestimates the rising true density. This is a limit of the method, not a bug.
- **D's E_max is limited by counting statistics.** Its 31.5 MeV tail emits very few photons, so the error is −58% at 10⁴ counts and −6% at 10⁶. The reconstruction also grows a spurious bump at about 18 MeV, where information runs out.

## Open items

1. Ask for the supervisor's generator code or R_B matrix. That removes the ~7–25% R_B mismatch.
2. Pitch angle is assumed, not reconstructed. Using the true pitch distribution for D did not help, because our R_B is least accurate for spread pitch angles.
3. Next: an ML training-data generator. It would sample families A–D with varied parameters and pitch angles, push them through R_B → D_det → Poisson noise, and benchmark against this ML-EM baseline using the same metrics.

## ML reconstruction (research, not production)

- **Data** (`src/iter_ml_data.py`, `scripts/iter_make_dataset.py`): 40k/4k/4k samples drawn from the paper's REDF families (bump, Gaussian, eq. 11 avalanche in energy × pitch). Each sample has random parameters, a random pitch, 10³–10⁶ counts and a ±5 % smooth efficiency perturbation. The forward chain is our R_B → the supervisor's D_det → Poisson noise.
- **Model** (`src/iter_ml_model.py`, `scripts/iter_train_ml.py`): a 5-member 1D U-Net ensemble that predicts the REDF shape plus a scalar log-yield correction. Absolute scale = count matching through the nominal H (pitch 0.1 rad), multiplied by exp(correction). The loss is KL + a log-tail term + the Poisson deviance of y under H·p (physics consistency) + MSE on the correction.
- **Benchmark** (`scripts/iter_eval_ml.py`): ML and ML-EM on the same inputs, scored with the same metrics.

### Avalanche bias fix (v1 → v2)

v1 had no yield correction and overestimated the supervisor's avalanche case: beam energy by +29/+34/+43 % and n_RE by about +21 % at 10⁴/10⁵/10⁶ counts. The diagnosis:

- about **+15 % came from the scale.** Count matching through a fixed-pitch H overcounts electrons when the pitch spread is wider, because those electrons look brighter at 90°. Our own physics gives +3 % at a mean pitch of 0.13 rad, +18 % at 0.23 rad and +74 % at 0.36 rad. On the synthetic avalanche test, the error grew with pitch in the same way.
- the remainder came from **shape**: too many REs above 15 MeV, which is consistent with the R_B mismatch for spread pitch.

v2 learns the scale correction from the spectrum. Supervisor avalanche case after the fix:

| counts | beam energy v1 → v2 | n_RE v1 → v2 | ML-EM beam energy |
|---|---|---|---|
| 10⁴ | +29.1 → **+3.9 %** | +20.0 → −3.7 % | −32.8 % |
| 10⁵ | +34.0 → **+5.4 %** | +21.5 → −5.1 % | +2.3 % |
| 10⁶ | +43.0 → **+18.7 %** | +24.7 → +0.7 % | +14.8 % |

On the synthetic test set (2000 samples), v2 against ML-EM:

- median |E_max error| is 4.4 % for ML and 18.8 % for ML-EM;
- the ITER requirement is met for 81 % of samples with ML (v1: 74 %) and 51 % with ML-EM. For avalanches alone it is 80 % with ML (v1: 65 %) and 22 % with ML-EM.

### Still open

- **There is a residual tail excess above about 20 MeV for spread-pitch REDFs** (+18.7 % beam energy at 10⁶ counts). This needs the supervisor's generator to remove.
- **The learned yield correction is a training-prior estimate of the pitch effect, not a measured pitch.** It is only as good as the pitch distributions in the training data.
- **There is a tiny edge spike in the 30 MeV bin.**

### Calibrated uncertainty (`src/iter_ml_uncertainty.py`, `scripts/iter_calibrate_uncertainty.py`)

The ensemble spread alone was over-confident. Its ±2σ interval contained the truth for only 35–49 % of test spectra, because it measures disagreement between models and leaves out counting noise and systematic error. The fix has two parts:

1. **Predictive samples** are the 5 ensemble members run on 8 Poisson resamples of the measured spectrum each.
2. **Mondrian split-conformal calibration** is fitted on 1500 validation spectra, with one interval multiplier per metric and per recorded-count decade (<10⁴, 10⁴–10⁵, ≥10⁵). The recorded counts are observable, so this is legitimate. A single global multiplier gave E_max coverage of 85 % at low counts and 99 % at high counts.

Test set (2000 spectra, 95 % nominal):

| | E_max | beam energy | n_RE | I_RE |
|---|---|---|---|---|
| ensemble only, ±2σ (before) | 49 % | 47 % | 36 % | 35 % |
| calibrated 95 % | **94 %** | **95 %** | **95 %** | **95 %** |

Calibrated coverage stays within 93–96 % in every count decade. The observed coverage tracks the nominal level from 50 % to 95 % (`results/iter/uncertainty_calibration.png`). Median half-widths are:

- E_max: ±14.4 / 3.9 / 1.6 MeV for <10⁴ / 10⁴–10⁵ / ≥10⁵ counts;
- I_RE: about ±22 %, but ±33 % for avalanches.

On the supervisor's cases (their generator, so shifted data), the 95 % intervals cover the truth in 98–100 % of noise draws across all metrics.

Limits:

- **Coverage is guaranteed only for data from our generator.** On shifted data it is measured, not guaranteed.
- **I_RE intervals do not shrink with counts.** The I_RE error is dominated by the systematic pitch-yield uncertainty, not by counting noise. This can be improved by adding an explicit systematic term rather than scaling the noise spread.
