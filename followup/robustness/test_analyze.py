"""Meaningful numerical and design checks, using synthetic inputs only."""
import unittest

import numpy as np

from analyze import SIZES, bootstrap, slope, support_counts, validate_cells, weighted_sd


class RobustnessTests(unittest.TestCase):
    def test_frequency_weighted_sd_matches_direct_duplicate_rows(self):
        rng = np.random.default_rng(32)
        p = rng.uniform(0.01, 0.99, (8, 23))
        ids = np.array([[0, 0, 3, 7, 4, 4, 4, 6], [1] * 8])
        weights = np.array([np.bincount(x, minlength=8) for x in ids])
        got = weighted_sd(p, weights)
        np.testing.assert_allclose(got[0], p[ids[0]].std(axis=0, ddof=1), atol=2e-15)
        np.testing.assert_array_equal(got[1], 0)

    def test_known_power_law_and_joint_query_pairing(self):
        # A shared draw/query effect scaled by n**(-1/2) must give exactly -1/2.
        z = np.random.default_rng(5).normal(size=(24, 50))
        mats = [0.5 + z * (n ** -0.5) for n in SIZES]
        self.assertAlmostEqual(slope(mats), -0.5, places=12)
        support, joint, rejected = bootstrap(mats, 57, "legacy_count_rule", batch=17)
        np.testing.assert_allclose(support, -0.5, atol=2e-13)
        np.testing.assert_allclose(joint, -0.5, atol=2e-13)
        self.assertEqual(rejected, 0)

    def test_independent_rule_does_not_pair_equal_counts(self):
        w = support_counts(np.random.default_rng(0), [24] * 5, 100, "independent_each_size")
        self.assertFalse(np.array_equal(w[0], w[1]))
        old = support_counts(np.random.default_rng(0), [24] * 5, 100, "legacy_count_rule")
        np.testing.assert_array_equal(old[0], old[1])
        for x in w:
            np.testing.assert_array_equal(x.sum(axis=1), 24)

    def test_unequal_counts_legacy_matches_consistent_alternative(self):
        z = np.random.default_rng(23)
        mats = [z.uniform(0.1, 0.9, (r, 50)) for r in [48, 48, 48, 48, 24]]
        a = bootstrap(mats, 97, "legacy_count_rule")
        b = bootstrap(mats, 97, "independent_each_size")
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_duplicate_support_row_is_rejected(self):
        rows = [dict(n=n, reps=2, probs=[[0.1] * 50, [0.9] * 50],
                     support_indices=[list(range(n)), list(range(n))],
                     disjoint=True, pool_rows=100000,
                     support_seeds=[10000, 10001], ratio=10) for n in SIZES]
        with self.assertRaisesRegex(ValueError, "non-disjoint"):
            validate_cells(rows, 50, True)


if __name__ == "__main__":
    unittest.main()
