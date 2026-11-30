import unittest

import numpy as np

from src import iter_hxr as ih


class CrossSectionTests(unittest.TestCase):
    def test_ddcs_zero_at_and_above_kinematic_limit(self):
        self.assertEqual(float(ih.ddcs_2bn(5.0, 5.0, 0.3)), 0.0)
        self.assertEqual(float(ih.ddcs_2bn(5.0, 6.0, 0.3)), 0.0)

    def test_ddcs_positive_and_forward_peaked(self):
        fwd = float(ih.ddcs_2bn(5.0, 1.0, 0.999))
        side = float(ih.ddcs_2bn(5.0, 1.0, 0.0))
        self.assertGreater(side, 0.0)
        self.assertGreater(fwd, 100 * side)  # relativistic beaming

    def test_gyro_kernel_symmetric_in_pitch(self):
        t = np.array([2.0, 5.0])
        k = np.array([0.6, 1.5])
        a = ih.gyro_kernel(t, k, np.array([0.3]))
        b = ih.gyro_kernel(t, k, np.array([np.pi - 0.3]))
        np.testing.assert_allclose(a, b, rtol=1e-10)


class MetricTests(unittest.TestCase):
    def test_redf_metrics_mono_energetic(self):
        e = np.arange(0.5, 20.0, 0.1)
        n = np.zeros_like(e)
        n[np.argmin(abs(e - 5.0))] = 1e15
        m = ih.redf_metrics(e, n)
        self.assertAlmostEqual(m["E_max_MeV"], 5.0, places=6)
        self.assertAlmostEqual(m["n_RE_m3"], 1e15)
        beta = ih.beta_of(np.array([5.0]))[0]
        self.assertAlmostEqual(m["I_RE_A"], ih.E_CHARGE * ih.C_LIGHT * 1e15 * beta * np.pi * ih.R_RE_M**2, places=3)

    def test_low_energy_extrapolation_uses_lowest_bin(self):
        e = np.array([0.5, 0.6, 0.7])
        e2, n2 = ih.extrapolate_low_energy(e, np.array([3.0, 2.0, 1.0]), e_floor=0.2)
        self.assertTrue(np.allclose(n2[: len(e2) - 3], 3.0))
        self.assertGreaterEqual(e2[0], 0.2 - 1e-9)

    def test_simulate_counts_drops_sub_count_bins(self):
        rate = np.array([1e-6, 1.0, 10.0, 100.0])
        y = ih.simulate_counts(rate, total_counts=111.0, rng=np.random.default_rng(0))
        self.assertEqual(y[0], 0.0)


class ReconstructionTests(unittest.TestCase):
    def test_self_consistent_mono_beam_recovered(self):
        k = np.linspace(0.5, 12.0, 80)
        det = np.eye(len(k))
        transport = ih.TransportModel(k=k, eta=np.ones_like(k), fit_error={})
        h = ih.forward_operator(k, transport, det)
        x_true = np.zeros(len(k))
        x_true[np.argmin(abs(k - 5.0))] = 1.0
        rate = h @ x_true
        x, _ = ih.reconstruct_redf(rate * 1e6 / rate.sum(), h, k, 1e6 / rate.sum(),
                                   ih.ITERReconConfig(n_iter=3000, smooth_every=0))
        self.assertAlmostEqual(k[np.argmax(x)], 5.0, delta=0.3)
        self.assertAlmostEqual(x.sum(), 1.0, delta=0.05)


@unittest.skipUnless((ih.DATA_DIR / "detector_response.csv").exists(), "supervisor ITER data not present")
class SupervisorDataTests(unittest.TestCase):
    def test_truth_metrics_match_paper_table_2(self):
        # Patel et al. 2023 table 2 test-REDF E_max: A 10.25, B 7.23, C 9.55 MeV
        for name, ref in (("A_bump", 10.25), ("B_mono", 7.23), ("C_gauss", 9.55)):
            c = ih.load_case(name)
            m = ih.redf_metrics(c.e_re, c.u * np.gradient(c.e_re))
            self.assertAlmostEqual(m["E_max_MeV"], ref, delta=0.3)
            self.assertAlmostEqual(m["I_RE_A"] / 1e4, 1.0, delta=0.1)  # paper: 10 kA beam

    def test_rebuilt_rb_reproduces_single_pitch_cases(self):
        cases = [ih.load_case(n) for n in ih.CASES]
        tm = ih.calibrate_efficiency(cases)
        for name in ("A_bump", "B_mono", "C_gauss"):
            median_err, max_err, _ = tm.fit_error[name]
            self.assertLess(median_err, 0.10)
            self.assertLess(max_err, 0.20)


if __name__ == "__main__":
    unittest.main()
