import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/exp"))
import dh_score
from spread_leave_one_out import leave_one_size_out
from fingerprint_summary import mean_se, paired_accuracy, pooled_accuracy


def power_cells(counts=(8, 8, 8, 8, 8), exponent=-0.2):
    rows = []
    for n, count in zip([1024, 2048, 4096, 8192, 16384], counts):
        # Different query scales distinguish mean SD from RMS aggregation.
        p = 0.5 + (n / 1024) ** exponent * np.linspace(-0.2, 0.2, count)[:, None] * np.array([1, 0.3])
        rows.append(dict(n=n, probs=p.tolist(), sd_mean=p.std(axis=0, ddof=1).mean(), ratio=4.0))
    return rows


class LeaveOneSizeOutTests(unittest.TestCase):
    def test_known_power_law_every_omission_and_input_unchanged(self):
        rows = power_cells()
        before = repr(rows)
        fits = leave_one_size_out(rows, 1024, 16384, 60, dh_score)
        self.assertEqual([f["omitted_n"] for f in fits], [None, 1024, 2048, 4096, 8192, 16384])
        for f in fits:
            self.assertAlmostEqual(f["point"], -0.2)
            self.assertNotIn(f["omitted_n"], f["included_sizes"])
            self.assertTrue(f["paired_resampling"])
            self.assertEqual(f["query_count"], 2)
        self.assertEqual(repr(rows), before)

    def test_mixed_draw_counts_and_pairing_change_match_published_scorer(self):
        rows = power_cells((8, 8, 8, 8, 4))
        fits = leave_one_size_out(rows, 1024, 16384, 70, dh_score)
        self.assertFalse(fits[0]["paired_resampling"])
        self.assertTrue(fits[-1]["paired_resampling"])
        for fit in fits:
            kept = [r for r in rows if r["n"] != fit["omitted_n"]]
            reference = dh_score.score_window(kept, 1024, 16384, 70)
            for key in ["point", "ci", "R_per_cell", "redrawn", "p_attain"]:
                self.assertEqual(fit[key], reference[key])

    def test_floor_exclusions_are_preserved_and_insufficient_fits_flagged(self):
        rows = power_cells()
        rows[0]["ratio"], rows[1]["ratio"] = 2.9, 2.0
        fits = leave_one_size_out(rows, 1024, 16384, 30, dh_score)
        self.assertEqual(fits[0]["included_sizes"], [4096, 8192, 16384])
        self.assertEqual(fits[1]["ci"], fits[0]["ci"])
        self.assertTrue(fits[1]["omitted_was_floor_excluded"])
        self.assertTrue(fits[-1]["inconclusive"])
        self.assertIsNone(fits[-1]["difference_from_full"])

    def test_perturbed_endpoint_is_identified(self):
        rows = power_cells()
        p = np.asarray(rows[-1]["probs"])
        rows[-1]["probs"] = (0.5 + 0.4 * (p - 0.5)).tolist()
        fits = leave_one_size_out(rows, 1024, 16384, 40, dh_score)
        most_sensitive = max(fits[1:], key=lambda f: abs(f["difference_from_full"]))
        self.assertEqual(most_sensitive["omitted_n"], 16384)
        self.assertAlmostEqual(most_sensitive["point"], -0.2)

    def test_zero_invalid_and_duplicate_inputs_fail(self):
        for mode in ["zero", "nan", "duplicate", "queries", "range"]:
            with self.subTest(mode=mode):
                rows = power_cells()
                if mode == "zero": rows[0]["probs"] = [[0.5, 0.5]] * 8
                if mode == "nan": rows[0]["ratio"] = float("nan")
                if mode == "duplicate": rows[0]["n"] = rows[1]["n"]
                if mode == "queries": rows[0]["probs"] = [[0.4], [0.6]]
                if mode == "range": rows[0]["probs"][0][0] = 1.1
                with self.assertRaises(ValueError):
                    leave_one_size_out(rows, 1024, 16384, 30, dh_score)


class FingerprintTests(unittest.TestCase):
    def test_accuracy_pairs_by_key_and_preserves_covariance(self):
        rows = [dict(n=n, seed=s, n_query=200, acc=0.5 + 0.05 * s)
                for n in [64, 128, 256, 512] for s in range(6)]
        off = [dict(r, acc=r["acc"] + 0.01) for r in reversed(rows)]
        result = paired_accuracy(rows, off)
        self.assertAlmostEqual(result["delta"], 0.01)
        self.assertAlmostEqual(result["SE"], 0.0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            paired_accuracy(rows, off[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_accuracy(rows, off + off[:1])

    def test_pooled_accuracy_uses_datasets_as_units(self):
        rows = [dict(dataset=str(i), delta=i / 1000, cells=24) for i in range(14)]
        result = pooled_accuracy(rows)
        mean, se = mean_se(np.arange(14) / 1000)
        self.assertEqual(result["delta"], mean)
        self.assertEqual(result["SE"], se)
        self.assertEqual(result["cells"], 336)
        self.assertLess(result["ci95"][0], mean)
        self.assertGreater(result["ci95"][1], mean)


if __name__ == "__main__":
    unittest.main()
