import unittest

import numpy as np
import torch

from src import iter_ml_data as gen
from src.iter_ml_model import (
    InputNormalizer,
    TrainConfig,
    UNet1D,
    absolute_density,
    loss_fn,
    physics_deviance,
    scale_target,
)


class FamilyTests(unittest.TestCase):
    def test_families_are_nonnegative_and_finite(self):
        rng = np.random.default_rng(0)
        for f in (gen.redf_bump, gen.redf_gaussian):
            for _ in range(20):
                u, _ = f(rng)
                self.assertTrue(np.isfinite(u).all())
                self.assertGreaterEqual(u.min(), 0.0)
                self.assertGreater(u.sum(), 0.0)

    def test_bump_paper_parameters_reproduce_eq8(self):
        class Fixed:
            vals = iter([1.0, 6.0, 2.0, 1.0, np.log(0.5)])  # t_bulk, e_switch, (e_bump - e_switch), w, log ratio

            def uniform(self, a=None, b=None):
                return next(self.vals)

        u, p = gen.redf_bump(Fixed())
        e = gen.E_FINE
        ref = np.where(e < 6, 2 * np.exp(-e), np.exp(-((e - 8) ** 2) / 2))
        np.testing.assert_allclose(u * 2, ref, rtol=1e-12)
        self.assertAlmostEqual(p["e_bump"], 8.0)

    def test_avalanche_cutoff_and_pitch_narrowing(self):
        d = gen.redf_avalanche_2d(e_hat=3.0, slope=25.0, e_max=15.0, s_p=1.0)
        self.assertTrue((d >= 0).all())
        energy = d.sum(1)
        self.assertLess(energy[gen.E_FINE > 25].sum(), 1e-3 * energy.sum())
        # mean pitch decreases with energy (p_perp^2 / p_par term)
        th = gen.PITCH_GRID
        lo = np.average(th, weights=d[np.argmin(abs(gen.E_FINE - 2))])
        hi = np.average(th, weights=d[np.argmin(abs(gen.E_FINE - 12))])
        self.assertLess(hi, lo)

    def test_eta_perturbation_is_smooth_and_centred(self):
        k = np.linspace(0.5, 30, 256)
        r = gen.smooth_eta_perturbation(k, 0.05, np.random.default_rng(1))
        self.assertTrue(np.all(np.abs(np.log(r)) < 0.3))
        self.assertLess(np.abs(np.diff(np.log(r))).max(), 0.01)
        np.testing.assert_allclose(gen.smooth_eta_perturbation(k, 0.0, np.random.default_rng(1)), 1.0)


class ModelTests(unittest.TestCase):
    def test_unet_output_shape(self):
        m = UNet1D(base=8, depth=3)
        logits, log_yield = m(torch.randn(2, 3, 256))
        self.assertEqual(tuple(logits.shape), (2, 256))
        self.assertEqual(tuple(log_yield.shape), (2,))

    def test_physics_deviance_zero_for_consistent_prediction(self):
        h = torch.rand(40, 30)
        p = torch.softmax(torch.randn(1, 30), 1)
        y = (p @ h.T) * 500
        self.assertLess(physics_deviance(p, y, h).item(), 1e-6)

    def test_loss_finite_and_differentiable(self):
        m = UNet1D(base=8, depth=3)
        x = torch.softmax(torch.randn(4, 256), 1)
        y = torch.poisson(torch.rand(4, 256) * 50)
        out = m(torch.randn(4, 3, 256))
        loss, parts = loss_fn(out, x, y, torch.rand(256, 256), torch.zeros(4), TrainConfig())
        loss.backward()
        self.assertTrue(np.isfinite(loss.item()))
        self.assertEqual(set(parts), {"kl", "tail", "phys", "scale"})

    def test_absolute_density_matches_counts(self):
        h = np.random.default_rng(2).random((50, 20))
        p = np.full((1, 20), 1 / 20)
        y = (p @ h.T) * 3.0
        x = absolute_density(p, y, h, np.array([1.5]))
        np.testing.assert_allclose(x, p * 2.0)
        x2 = absolute_density(p, y, h, np.array([1.5]), log_yield=np.array([np.log(0.8)]))
        np.testing.assert_allclose(x2, p * 1.6)

    def test_scale_target_recovers_yield_mismatch(self):
        # data made with an operator 25 % "brighter" than h -> count matching overcounts by 25 %
        h = np.random.default_rng(4).random((50, 20))
        p = np.random.default_rng(5).dirichlet(np.ones(20))[None]
        y = (p @ h.T) * 1.25 * 7.0  # true in-range density 1.0, live time 7
        s = scale_target(p, y, h, np.array([7.0]), np.array([1.0]))
        np.testing.assert_allclose(np.exp(s), [1 / 1.25], rtol=1e-6)

    def test_input_normalizer_features(self):
        y = np.random.default_rng(3).poisson(5.0, (10, 256)).astype(np.float32)
        f = InputNormalizer.fit(y)(y)
        self.assertEqual(f.shape, (10, 3, 256))
        self.assertTrue(np.isfinite(f).all())


if __name__ == "__main__":
    unittest.main()
