import unittest
import warnings
from pathlib import Path

import numpy as np

from src.degasum import DeGaSumConfig, align_measurement, integrate_lines, reconstruct, refine_true_grid
from src.mlem import (
    chi2_reduced,
    data_region_mask,
    narrow_drf,
    normalize_sum,
    poisson_deviance_reduced,
    run_mlem,
    smooth_121,
)
from src.response_matrix import ResponseMatrix, parse_etrue_header


def gaussian_matrix(e_meas, e_true, fwhm=20.0):
    sigma = fwhm / 2.3548
    h = np.exp(-0.5 * ((e_meas[:, None] - e_true[None, :]) / sigma) ** 2)
    return h / h.sum(axis=0)


class CoreMathTests(unittest.TestCase):
    def test_parse_etrue_header(self):
        self.assertEqual(parse_etrue_header("Etrue_20p000000_keV"), 20.0)
        self.assertEqual(parse_etrue_header("Etrue_6000p500000_keV"), 6000.5)

    def test_smooth_121_preserves_constant_vector(self):
        values = np.ones(5)
        np.testing.assert_allclose(smooth_121(values), values)

    def test_smooth_121_conserves_counts_including_edges(self):
        rng = np.random.default_rng(1)
        for v in (rng.random(50), np.array([100.0, 50.0, 0.0, 0.0]), np.array([3.0, 1.0])):
            self.assertAlmostEqual(smooth_121(v).sum(), v.sum(), places=10)

    def test_chi2_reduced_zero_for_perfect_prediction(self):
        y = np.array([1.0, 4.0, 9.0])
        self.assertEqual(chi2_reduced(y, y), 0.0)

    def test_chi2_ignores_empty_tail(self):
        y = np.array([0.0, 10.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        yp = np.array([0.0, 12.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        mask = data_region_mask(y)
        self.assertEqual(int(mask.sum()), 2)
        self.assertAlmostEqual(chi2_reduced(y, yp), (4 / 12 + 4 / 10) / 2)

    def test_poisson_deviance_zero_for_perfect_prediction(self):
        y = np.array([3.0, 5.0, 1.0])
        self.assertAlmostEqual(poisson_deviance_reduced(y, y), 0.0)

    def test_mlem_identity_recovers_measurement(self):
        h = np.eye(3)
        y = np.array([2.0, 5.0, 7.0])
        result = run_mlem(y, h, n_iter=5)
        np.testing.assert_allclose(result.x, y, rtol=1e-10, atol=1e-10)

    def test_mlem_conserves_counts_on_fitted_channels(self):
        rng = np.random.default_rng(2)
        h = rng.random((40, 10))
        h /= h.sum(axis=0)
        y = rng.poisson(h @ rng.random(10) * 500).astype(float)
        mask = np.ones(40, dtype=bool)
        mask[:5] = False
        r = run_mlem(y, h, n_iter=7, fit_mask=mask)
        self.assertAlmostEqual((h[mask] @ r.x).sum(), y[mask].sum(), places=6)

    def test_unmeasured_channels_do_not_constrain_fit(self):
        rng = np.random.default_rng(3)
        h = rng.random((30, 6))
        y = rng.poisson(h @ np.array([5, 0, 9, 2, 0, 4.0]) * 20).astype(float)
        y_padded = y.copy()
        y_padded[20:] = 0.0  # pretend channels 20+ were never recorded
        mask = np.zeros(30, dtype=bool)
        mask[:20] = True
        masked = run_mlem(y_padded, h, n_iter=50, fit_mask=mask).x
        truncated = run_mlem(y[:20], h[:20], n_iter=50).x
        np.testing.assert_allclose(masked, truncated, rtol=1e-10)

    def test_stop_tol_stops_before_max_iter(self):
        e = np.arange(0.5, 400, 1.0)
        et = np.arange(50, 350, 10.0)
        h = gaussian_matrix(e, et)
        x = np.zeros(len(et))
        x[10] = 1e4
        r = run_mlem(h @ x, h, n_iter=5000, stop_tol=1e-6)
        self.assertLess(r.n_iter_used, 5000)

    def test_normalize_sum(self):
        np.testing.assert_allclose(normalize_sum(np.array([2.0, 2.0])), [0.5, 0.5])


class GridAndNarrowingTests(unittest.TestCase):
    def setUp(self):
        self.e_meas = np.arange(0.5, 1500, 1.0)
        self.e_true = np.arange(20.0, 1400.1, 10.0)
        self.matrix = ResponseMatrix(
            h=gaussian_matrix(self.e_meas, self.e_true),
            e_meas_keV=self.e_meas,
            e_true_keV=self.e_true,
            source_path=Path("synthetic"),
            interaction_probability=np.ones(len(self.e_true)),
        )

    def test_shifted_refinement_moves_photopeak(self):
        fine = refine_true_grid(self.matrix, 2.0)
        k = int(np.argmin(np.abs(fine.e_true_keV - 1086.0)))
        col = fine.h[:, k]
        self.assertAlmostEqual(self.e_meas[col.argmax()], 1086.5, delta=1.0)
        np.testing.assert_allclose(fine.h.sum(axis=0), 1.0, atol=1e-6)

    def test_linear_blend_cannot_enlarge_model_range(self):
        # A blended column is H @ w with w >= 0, i.e. inside the cone of H.
        j = int(np.argmin(np.abs(self.e_true - 1080.0)))
        blended = 0.4 * self.matrix.h[:, j] + 0.6 * self.matrix.h[:, j + 1]
        w, *_ = np.linalg.lstsq(self.matrix.h, blended, rcond=None)
        np.testing.assert_allclose(self.matrix.h @ w, blended, atol=1e-10)

    def test_close_doublet_recovered_on_refined_grid(self):
        e_counts = self.e_meas[:1400]
        truth = gaussian_matrix(e_counts, np.array([1085.84, 1112.08]))
        counts = (truth @ np.array([4e4, 5e4]))
        res = reconstruct(counts, e_counts, self.matrix, DeGaSumConfig(stop_tol=None, max_iter=400))
        lines = integrate_lines(res.x, res.e_true_keV, [1085.84, 1112.08], 10.0)
        np.testing.assert_allclose(lines, [4e4, 5e4], rtol=0.05)

    def test_narrow_drf_narrows_about_true_energy(self):
        j = int(np.argmin(np.abs(self.e_true - 660.0)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hn = narrow_drf(self.matrix.h, self.e_meas, self.e_true, 0.7)

        def fwhm(c):
            return int((c > c.max() / 2).sum())

        self.assertAlmostEqual(self.e_meas[hn[:, j].argmax()], 660.5, delta=1.0)
        self.assertAlmostEqual(fwhm(hn[:, j]) / fwhm(self.matrix.h[:, j]), 0.7, delta=0.1)

    def test_align_measurement_rejects_misaligned_grid(self):
        with self.assertRaises(ValueError):
            align_measurement(np.ones(10), np.arange(10) + 0.25, self.matrix)

    def test_align_measurement_masks_unrecorded_channels(self):
        counts = np.zeros(100)
        counts[16:] = 1.0
        y, mask = align_measurement(counts, self.e_meas[:100], self.matrix)
        self.assertEqual(len(y), len(self.e_meas))
        self.assertFalse(mask[:16].any())
        self.assertTrue(mask[16:100].all())
        self.assertFalse(mask[100:].any())


if __name__ == "__main__":
    unittest.main()
