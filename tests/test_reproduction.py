import sys, tempfile, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/exp"))
import reproduce, check_release
from _pairstat import pair_stats


class StatisticsTests(unittest.TestCase):
    def test_common_additive_shift_cancels_only_in_pair_statistics(self):
        m = np.array([[0.0, 2.0], [1.0, 5.0], [4.0, 1.0]])
        base = np.array([0.5, 0.5])
        a = pair_stats(m, base)
        b = pair_stats(m + 100, base)
        self.assertEqual(a["Q_pair"], b["Q_pair"])
        self.assertEqual(a["Q_pair_max"], b["Q_pair_max"])
        self.assertNotEqual(a["Q_mean"], b["Q_mean"])

    def test_known_scalar_mean_example(self):
        values = np.arange(4.0)
        m = ((values.sum() - values) / 3)[:, None]
        s = pair_stats(m, np.array([1.5]))
        self.assertAlmostEqual(s["Q_mean"], 1 / 3)
        self.assertAlmostEqual(s["Q_pair"], 5 / 9)
        self.assertAlmostEqual(s["Q_pair_max"], 1)

    def test_accuracy_interval_uses_supports(self):
        row = {
            "per_support": [{"acc": x} for x in [0.5, 0.6, 0.7, 0.8]],
            "acc_mean": 0.65,
            "acc_t95": [0.444573974323912, 0.855426025676088],
        }
        mean, sd, lo, hi, n = reproduce.accuracy_interval(row)
        self.assertAlmostEqual(mean, 0.65)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(sd, np.std([0.5, 0.6, 0.7, 0.8], ddof=1))

    def test_incomplete_spread_grid_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            reproduce.checked_spread([{"n": 64}, {"n": 256}], 64, 256)

    def test_stored_spread_mismatch_fails(self):
        rows = [{"n": n, "probs": [[0.0, 0.0], [1.0, 1.0]], "sd_mean": 0.1} for n in [64, 128, 256]]
        with self.assertRaisesRegex(ValueError, "Spread mismatch"):
            reproduce.checked_spread(rows, 64, 256)

    def test_disjoint_check_rejects_shared_row(self):
        scorer = reproduce.module("dh_score")
        with self.assertRaises(SystemExit):
            scorer.check_disjoint([{"n": 2, "support_indices": [[0, 1], [1, 2]], "disjoint": True}])

    def test_aggregation_bound_with_representation_changes(self):
        rng = np.random.default_rng(7)
        for n in [2, 3, 10, 100]:
            for _ in range(50):
                weights = rng.dirichlet(np.ones(n))
                v = rng.normal(size=(n, 4))
                D = np.linalg.norm(v, axis=1).max()
                bar = weights @ v
                # Arbitrary deleted-support aggregates test the separate remainder term.
                removed = rng.normal(size=(n, 4))
                tilde = (bar - weights[:, None] * v) / (1 - weights[:, None])
                eps = np.linalg.norm(removed - tilde, axis=1)
                lhs = np.abs(removed[:, 0] - bar[0]).mean()
                kappa = np.sum(weights / (1 - weights))
                self.assertLessEqual(lhs, 2 * D * kappa / n + eps.mean() + 1e-12)
                self.assertLessEqual(kappa, 1 / (1 - weights.max()) + 1e-12)


class ReleaseTests(unittest.TestCase):
    def test_empty_anonymity_list_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "terms"
            p.write_text("# no identities\n")
            with self.assertRaisesRegex(ValueError, "empty"):
                check_release.identity_pattern(p)

    def test_scan_detects_identity_in_content_and_name(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            terms = root / "terms"
            terms.write_text("ExamplePerson\n")
            p = root / "ExamplePerson.md"
            p.write_text("Author: ExamplePerson")
            report = check_release.scan(p, check_release.identity_pattern(terms))
            self.assertEqual(len(report["identity_hits"]), 2)

    def test_hash_check_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "data.txt"
            p.write_text("original")
            (root / "SHA256SUMS").write_text(check_release.digest(p) + "  data.txt\n")
            self.assertEqual(check_release.hash_check(root), 1)
            p.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                check_release.hash_check(root)


if __name__ == "__main__":
    unittest.main()
