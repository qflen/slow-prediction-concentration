import unittest
import importlib.util
import json
import numpy as np

from scripts.exp.classical_all_deletion import pair_statistics, draw_indices, constructor_metadata
from scripts.exp.classical_all_deletion_analysis import fit_six_seeds, holm
from scripts.exp._pairstat import pair_stats


class AllDeletionStatisticsTests(unittest.TestCase):
    def test_default_missing_value_is_explicit_in_strict_json_metadata(self):
        encoded = constructor_metadata({'missing': float('nan'), 'n_jobs': 1})
        self.assertIn('default missing-value sentinel', encoded['missing'])
        self.assertEqual(json.loads(json.dumps(encoded, allow_nan=False))['n_jobs'], 1)

    def test_statistics_equal_explicit_pair_enumeration(self):
        rng = np.random.default_rng(734)
        for n in [2, 8, 32, 64]:
            with self.subTest(n=n):
                x = rng.normal(size=(n, 11))
                base = rng.normal(size=11)
                actual, expected = pair_statistics(x, base), pair_stats(x, base)
                self.assertEqual(set(actual), set(expected))
                for name in actual:
                    np.testing.assert_allclose(actual[name], expected[name], rtol=1e-11, atol=1e-12)

    def test_maximum_is_querywise_before_averaging(self):
        x = np.array([[0., 10.], [10., 0.], [5., 5.]])
        result = pair_statistics(x, np.array([5., 5.]))
        self.assertEqual(result['Q_pair_max'], 10.)
        self.assertAlmostEqual(result['Q_pair'], 20 / 3)

    def test_constant_deletions_have_zero_pair_statistics(self):
        result = pair_statistics(np.full((8, 3), 7.), np.zeros(3))
        self.assertEqual(result['Q_pair_max'], 0.)
        self.assertEqual(result['Q_pair'], 0.)
        self.assertEqual(result['CV2_pair'], 0.)

    def test_original_rng_stream_and_deletion_subset(self):
        for seed in range(6):
            for n in [64, 128, 256, 512]:
                rng = np.random.default_rng(seed)
                expected = (rng.choice(40000, n, replace=False), rng.choice(10000, 240, replace=False), rng.choice(n, 32, replace=False))
                for actual, original in zip(draw_indices(40000, 10000, n, seed), expected):
                    np.testing.assert_array_equal(actual, original)

    def test_six_seed_fits_use_negative_log_slope(self):
        alphas = np.array([.15, .25, .35, .45, .55, .65])
        rows = [dict(n=n, seed=seed, Q=n**(-a)) for seed, a in enumerate(alphas) for n in [64, 128, 256, 512]]
        fit = fit_six_seeds(rows, 'Q')
        np.testing.assert_allclose(fit['per_seed'], alphas, atol=1e-14)
        self.assertAlmostEqual(fit['mean'], alphas.mean())
        self.assertAlmostEqual(fit['se'], alphas.std(ddof=1)/np.sqrt(6))
        self.assertEqual(fit['df'], 5)

    def test_incomplete_or_nonpositive_fit_is_rejected(self):
        rows = [dict(n=n, seed=seed, Q=n**(-.1*(seed+1))) for seed in range(6) for n in [64,128,256,512]]
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            fit_six_seeds(rows[:-1], 'Q')
        rows[0]['Q'] = 0
        with self.assertRaisesRegex(ValueError, 'Nonpositive'):
            fit_six_seeds(rows, 'Q')

    def test_holm_uses_separate_four_test_family_and_original_order(self):
        np.testing.assert_allclose(holm([.04, .001, .01, .02]), [.04, .004, .03, .04])
        np.testing.assert_allclose(holm([.02, .02, .3, .9]), [.08, .08, .6, .9])
        with self.assertRaises(ValueError):
            holm([-.1, .2])


@unittest.skipUnless(importlib.util.find_spec('sklearn') and importlib.util.find_spec('xgboost'), 'Requires optional measurement environment')
class ClassicalConstructorTests(unittest.TestCase):
    def test_historical_models_keep_settings_and_seed(self):
        from scripts.exp.influence_decay_refit import build
        for seed in [0, 5]:
            xgb = build('xgb', seed).get_params()
            self.assertEqual((xgb['n_estimators'], xgb['max_depth'], xgb['learning_rate'], xgb['n_jobs'], xgb['random_state']), (100, 4, .1, 1, seed))
            self.assertIsNone(xgb['tree_method'])
            mlp = build('mlp', seed)
            self.assertEqual(mlp[0].__class__.__name__, 'StandardScaler')
            p = mlp[-1].get_params()
            self.assertEqual((p['hidden_layer_sizes'],p['max_iter'],p['random_state']), ((64,),600,seed))


if __name__ == '__main__':
    unittest.main()
