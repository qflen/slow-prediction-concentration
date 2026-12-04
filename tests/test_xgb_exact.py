import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts/exp'))
from variance_vs_n import make_classical_model, build_parser
from xgb_exact_run import assert_supports, summarize_spread, summarize_accuracy, SCHEDULE
from _draws import draw_disjoint_supports
from dh_score import score_window
from xgb_exact_analysis import complete_fit, paired_fit


class ExactTreeTests(unittest.TestCase):
    def test_old_constructor_retains_histogram_defaults(self):
        clf = make_classical_model('xgb', 0)
        params = clf.get_params()
        for key, value in dict(n_estimators=100, max_depth=4, learning_rate=.1,
                               random_state=0, verbosity=0, n_jobs=1).items():
            self.assertEqual(params[key], value)
        self.assertIsNone(params['tree_method'])
        clf.fit(np.arange(80).reshape(40,2), np.arange(40)%2)
        config = json.loads(clf.get_booster().save_config())
        self.assertEqual(config['learner']['gradient_booster']['gbtree_train_param']['updater'],
                         'grow_quantile_histmaker')

    def test_exact_constructor_and_cli(self):
        args = build_parser().parse_args(['--model','classical','--classical','xgb-exact'])
        clf = make_classical_model(args.classical, 0)
        self.assertEqual(clf.get_params()['tree_method'], 'exact')
        clf.fit(np.arange(80).reshape(40,2), np.arange(40)%2)
        config = json.loads(clf.get_booster().save_config())
        self.assertEqual(config['learner']['gradient_booster']['gbtree_train_param']['updater'],
                         'grow_colmaker,prune')

    def test_stored_disjoint_indices_match_every_registered_size(self):
        bundle = Path(os.environ.get('EXACT_TEST_BUNDLE', ROOT.parent/'runref_bundle'))
        paths = list((bundle/'runs').glob('*_ap-xgb-dh-higgs/metrics.json'))
        if not paths:
            self.skipTest('Set EXACT_TEST_BUNDLE to the extracted evidence bundle')
        reference = json.loads(paths[0].read_text())
        # The stored draws contain both classes. Alternating labels cannot
        # trigger a class-balance redraw and preserve the index-only protocol.
        labels = np.arange(3440379, dtype=np.int8) % 2
        for n, count in SCHEDULE:
            assert_supports(draw_disjoint_supports(labels, n, count), reference, n)

    def test_support_gate_rejects_order_changes_missing_and_counts(self):
        actual = [np.array([0,1]), np.array([2,3])]
        reference = [dict(n=2, support_indices=[[0,1],[2,3]])]
        assert_supports(actual, reference, 2)
        for bad in [[dict(n=2,support_indices=[[1,0],[2,3]])], [],
                    [dict(n=2,support_indices=[[0,1]])]]:
            with self.assertRaises(ValueError):
                assert_supports(actual,bad,2)

    def test_floor_boundary_and_zero_floor(self):
        supports = [np.array([0,1]), np.array([2,3])]
        p = np.array([[.2,.2],[.8,.8]])
        for scale, eligible in [(1/3,True),(.34,False),(0,True)]:
            q = .5 + scale*(p-.5)
            row = summarize_spread(2,supports,p,q,0)
            self.assertEqual(row['eligible'],eligible)
            if scale == 0:
                self.assertEqual(row['floor_mean'],0)
                self.assertGreater(row['ratio'],3)

    def test_unequal_draw_bootstrap_matches_independent_reference_and_excludes_floor(self):
        rng = np.random.default_rng(22)
        rows = []
        for n, count in [(1024,8),(2048,8),(4096,4),(8192,4)]:
            p = rng.uniform(.2,.8,(count,3))
            rows.append(dict(n=n,probs=p.tolist(),sd_mean=float(p.std(0,ddof=1).mean()),ratio=4.))
        rows[-1]['ratio'] = 2.99
        fit = score_window(rows,1024,8192,80)
        rng = np.random.default_rng(0)
        slopes=[]
        while len(slopes)<80:
            values=[]
            for row in rows[:3]:
                p=np.asarray(row['probs']);idx=rng.integers(0,len(p),len(p))
                values.append(p[idx].std(0,ddof=1).mean())
            if min(values)>0:
                slopes.append(np.polyfit(np.log([1024,2048,4096]),np.log(values),1)[0])
        self.assertFalse(fit['paired_resampling'])
        self.assertEqual(fit['R_per_cell'],[8,8,4])
        np.testing.assert_array_equal(fit['ci'],np.percentile(slopes,[2.5,97.5]))

    def test_accuracy_threshold_and_support_interval(self):
        p=np.array([[.5,.8],[.6,.2],[.2,.8],[.7,.9]])
        row=summarize_accuracy(2,[np.array([2*i,2*i+1]) for i in range(4)],p,[0,1])
        self.assertEqual([r['acc'] for r in row['per_support']],[1,0,1,.5])
        self.assertEqual(row['acc_mean'],.625)

    def test_full_window_exclusion_and_paired_identical_arms(self):
        rows=[]
        for n in [1024,2048,4096]:
            p=np.linspace(.2,.8,8)[:,None] * (n/1024)**(-.3)
            rows.append(dict(n=n,probs=p.tolist(),sd_mean=float(p.std(0,ddof=1).mean()),
                             ratio=4.,support_indices=[list(range(i*n,(i+1)*n)) for i in range(8)]))
        result=paired_fit(rows,rows,1024,4096,30)
        self.assertEqual(result['difference'],0)
        self.assertEqual(result['ci_low'],0)
        self.assertEqual(result['ci_high'],0)
        rows[-1]['ratio']=2.999
        fit=complete_fit(rows,1024,4096,30)
        self.assertFalse(fit['eligible'])
        self.assertNotIn('point',fit)
        self.assertFalse(paired_fit(rows,rows,1024,4096,30)['eligible'])


if __name__ == '__main__':
    unittest.main()
