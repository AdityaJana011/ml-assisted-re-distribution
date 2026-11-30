import unittest

import numpy as np

from src.iter_ml_data import METRIC_KEYS
from src.iter_ml_uncertainty import ConformalCalibration, count_stratum, coverage, fit_conformal


def synthetic(n, rng, error_scale):
    """Predictive samples whose spread underestimates the true error by ``error_scale``."""
    truth = {k: rng.uniform(5.0, 20.0, n) for k in METRIC_KEYS}
    counts = 10 ** rng.uniform(3, 6, n)
    metrics = {}
    for k in METRIC_KEYS:
        point = truth[k] * np.exp(rng.normal(0, 0.05 * error_scale, n))  # systematic error
        metrics[k] = point[:, None] * np.exp(rng.normal(0, 0.05, (n, 40)))  # too-narrow spread
    return metrics, truth, counts


class ConformalTests(unittest.TestCase):
    def test_count_strata(self):
        np.testing.assert_array_equal(count_stratum([5e3, 1e4, 5e4, 2e5]), [0, 1, 1, 2])

    def test_calibration_restores_nominal_coverage(self):
        rng = np.random.default_rng(0)
        m_cal, t_cal, c_cal = synthetic(3000, rng, error_scale=4.0)
        m_te, t_te, c_te = synthetic(3000, rng, error_scale=4.0)
        cal = fit_conformal(m_cal, t_cal, c_cal, bin_width=0.1, alpha=0.1)
        raw = coverage(cal, m_te, t_te, c_te, q_override=1.645)
        calibrated = coverage(cal, m_te, t_te, c_te)
        for k in METRIC_KEYS:
            self.assertLess(raw[k], 0.6)  # spread 4x too narrow -> poor raw coverage
            self.assertAlmostEqual(calibrated[k], 0.9, delta=0.03)

    def test_interval_contains_point_and_is_multiplicative_for_log_metrics(self):
        cal = ConformalCalibration(alpha=0.05, q={k: [2.0, 2.0, 2.0] for k in METRIC_KEYS}, bin_width=0.1)
        vals = np.array([[9.0, 10.0, 11.0]])
        p, lo, hi = cal.interval("I_RE_A", vals, counts=[1e5])
        self.assertTrue(lo[0] < p[0] < hi[0])
        self.assertAlmostEqual(p[0] / lo[0], hi[0] / p[0], places=10)

    def test_save_load_roundtrip(self):
        import tempfile
        from pathlib import Path

        cal = ConformalCalibration(alpha=0.05, q={k: [1.0, 2.0, 3.0] for k in METRIC_KEYS}, bin_width=0.12)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cal.json"
            cal.save(path)
            back = ConformalCalibration.load(path)
        self.assertEqual(back.q, cal.q)
        self.assertEqual(back.bin_width, cal.bin_width)


if __name__ == "__main__":
    unittest.main()
