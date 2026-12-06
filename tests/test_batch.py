"""Checks for the paired contrasts used in the baseline rebuild."""
import unittest

from scripts.rebuild_baseline import paired, tail_summary


class PairedContrasts(unittest.TestCase):
    def test_matches_seed_labels_and_excludes_extinct_runs(self):
        left = [{"seed": 3, "final_share": 0.75, "extinct": False},
                {"seed": 2, "final_share": None, "extinct": True},
                {"seed": 1, "final_share": 0.25, "extinct": False}]
        right = [{"seed": 1, "final_share": 0.125, "extinct": False},
                 {"seed": 3, "final_share": 0.375, "extinct": False},
                 {"seed": 2, "final_share": 0.5, "extinct": False}]
        result = paired(left, right)
        self.assertEqual(result["seeds"], [1, 3])
        self.assertEqual(result["differences"], [0.125, 0.375])
        self.assertAlmostEqual(result["mean"], 0.25)
        self.assertAlmostEqual(result["se"], 0.125)
        self.assertEqual(result["two_se_interval"], [0, 0.5])

    def test_single_survivor_has_no_uncertainty_estimate(self):
        run = [{"seed": 1, "final_share": 0, "extinct": False}]
        result = paired(run, run)
        self.assertEqual(result["n_pairs"], 1)
        self.assertEqual(result["mean"], 0)
        self.assertIsNone(result["se"])
        self.assertIsNone(result["two_se_interval"])

    def test_no_matched_survivors_has_no_effect_estimate(self):
        dead = [{"seed": 1, "final_share": None, "extinct": True}]
        result = paired(dead, dead)
        self.assertEqual(result["n_pairs"], 0)
        self.assertIsNone(result["mean"])
        self.assertIsNone(result["se"])



class TailMetrics(unittest.TestCase):
    def test_seed_weighting_missing_values_and_extinction(self):
        runs = [
            {"extinct": False, "history": [{"F_strength": 0.0}] * 8 +
             [{"F_strength": 1.0}, {"F_strength": None}]},
            {"extinct": False, "history": [{"F_strength": 0.0}] * 8 +
             [{"F_strength": 3.0}, {"F_strength": 5.0}]},
            {"extinct": True, "history": [{"F_strength": 100.0}]},
            {"extinct": False, "history": [{"F_strength": None}]},
        ]
        estimate = tail_summary(runs, "F_strength")
        self.assertEqual(estimate["n_seeds"], 2)
        self.assertEqual(estimate["mean"], 2.5)
        self.assertAlmostEqual(estimate["se"], 1.5)

    def test_no_cultural_carriers_does_not_imply_zero_variation(self):
        estimate = tail_summary([{"extinct": False, "history": [{"F_strength": None}]}], "F_strength")
        self.assertIsNone(estimate["mean"])
        self.assertIsNone(estimate["se"])
        self.assertEqual(estimate["n_seeds"], 0)


if __name__ == "__main__":
    unittest.main()
