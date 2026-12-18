"""Deterministic CPU checks. Run python -m unittest -v."""

import unittest

import numpy as np
from scipy.optimize import nnls
import torch

from fuse import aggregate


class FuseTest(unittest.TestCase):
    def setUp(self):
        self.g = torch.eye(2)
        self.losses = torch.ones(2)

    def test_one_budget_two_stages_full_update(self):
        u = torch.tensor([[4., 3., 7.], [4., -3., 7.], [40., 40., 0.],
                          [4., 3., 6.], [4., 3., 8.]])
        r = aggregate(u, self.g, self.losses, columns=slice(0, 2), f=2)
        self.assertEqual((r.scale_rejected, r.cone_rejected, r.retained), ([2], [1], [0, 3, 4]))
        self.assertEqual(r.mass.tolist(), [7., 4., 80., 7., 7.])
        self.assertAlmostEqual(r.cone_score[1].item(), 9/25)
        torch.testing.assert_close(r.delta, u[0])

    def test_scale_screen_respects_budget(self):
        u = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [10., 0.], [20., 0.]])
        r = aggregate(u, self.g, self.losses, f=1)
        self.assertEqual(r.scale_rejected, [4])
        self.assertEqual(r.cone_rejected, [])

    def test_threshold_is_strict(self):
        u = torch.tensor([[2.5, 0.], [1., 0.], [1., -1.]])
        r = aggregate(u, self.g, self.losses, f=1)
        self.assertEqual(r.scale_rejected, [])
        self.assertEqual(r.cone_rejected, [2])

    def test_even_median_is_interpolated(self):
        u = torch.tensor([[1., -1.], [1., 0.], [3., 0.], [4., 0.]])
        r = aggregate(u, self.g, self.losses, f=1)
        self.assertEqual(r.cone_rejected, [0])

    def test_clean_round_normalization_uses_composition_and_floor(self):
        u = torch.tensor([[1., 1.], [3., 0.]])
        # Estimated losses are 1.5 and 0.5, giving weights 2.25 and 1.
        r = aggregate(u, self.g, torch.tensor([.5, 2.5]), q=2, f=0)
        self.assertEqual(r.retained, [0, 1])
        self.assertEqual(r.denominator, 3.25)
        torch.testing.assert_close(r.delta, u.sum(0)/3.25)

    def test_screening_noncontiguous_columns(self):
        u = torch.tensor([[4., 10., 3.], [4., 1., -3.]])
        r = aggregate(u, self.g, self.losses, f=1, columns=torch.tensor([0, 2]))
        torch.testing.assert_close(r.delta, u[0])

    def test_gram_solver_matches_direct_nnls(self):
        rng = np.random.default_rng(7)
        g = rng.standard_normal((3, 10))
        u = rng.random((9, 3)) @ g + rng.standard_normal((9, 10)) * .2
        r = aggregate(torch.from_numpy(u), torch.from_numpy(g), torch.ones(3), f=0)
        a, err = zip(*(nnls(g.T, x) for x in u))
        np.testing.assert_allclose(r.mass.numpy(), np.sum(a, axis=1), atol=1e-11)
        np.testing.assert_allclose(r.cone_score.numpy(), np.square(err)/np.sum(u*u, axis=1),
                                   atol=1e-11)

    def test_rank_deficient_references_and_orthogonal_error(self):
        g = torch.tensor([[1., 0.], [1., 0.]])
        u = torch.tensor([[3., 4.], [1., 0.]])
        r = aggregate(u, g, self.losses, f=1)
        self.assertAlmostEqual(r.cone_score[0].item(), 16/25)
        self.assertEqual(r.retained, [1])

    def test_undefined_mass_or_loss_skips_the_round(self):
        for row, losses in (([-1., -2.], self.losses), ([1., 0.], torch.zeros(2))):
            r = aggregate(torch.tensor([row]), self.g, losses, f=0)
            self.assertIsNotNone(r.skip_reason)
            self.assertIsNone(r.denominator)
            self.assertEqual(r.delta.tolist(), [0., 0.])

    def test_nonfinite_inputs_leave_model_unchanged(self):
        r = aggregate(torch.tensor([[1., float("nan")]]), self.g, self.losses, f=0)
        self.assertEqual(r.skip_reason, "nonfinite_input")
        self.assertEqual(r.delta.tolist(), [0., 0.])

    def test_bad_contract(self):
        for kwargs in (dict(f=-1), dict(f=2), dict(f=0, q=0), dict(f=0, kappa=0),
                       dict(f=0, columns=slice(0, 1)), dict(f=0, rtol=1)):
            with self.assertRaises(ValueError):
                aggregate(self.g, self.g, self.losses, **kwargs)
        with self.assertRaisesRegex(ValueError, "rank zero"):
            aggregate(self.g, torch.zeros_like(self.g), self.losses, f=0)


if __name__ == "__main__":
    unittest.main()
