"""Checks for paired factorial contrasts; excludes missing outcomes before arithmetic."""
import unittest
from scripts.stress_sensitivity import effect_values, linear_contrast, validate, cells
from psique.experiments import engine_signature
from psique.params import make_params
from dataclasses import asdict, replace


def run(seed, value, extinct=False):
    return dict(seed=seed, final_share=value, extinct=extinct)


class CostContrasts(unittest.TestCase):
    def test_effect_matches_seed_labels_and_excludes_extinction(self):
        a = [run(2, 0.8), run(1, 0.4), run(3, None, True)]
        b = [run(1, 0.1), run(3, 0.5), run(2, 0.6)]
        result = effect_values(a, b)
        self.assertEqual(list(result), [1, 2])
        self.assertAlmostEqual(result[1], 0.3)
        self.assertAlmostEqual(result[2], 0.2)

    def test_uncertainty_is_on_difference_in_differences(self):
        groups = {"both": {1: 0.1, 2: 0.2, 3: -0.1},
                  "neither": {2: 0.5, 1: 0.2, 4: 0.7}}
        row = linear_contrast(groups, {"neither": 1, "both": -1})
        self.assertEqual(row["seeds"], [1, 2])
        self.assertAlmostEqual(row["mean"], 0.2)
        self.assertAlmostEqual(row["se"], 0.1)
        self.assertAlmostEqual(row["two_se_interval"][0], 0)
        self.assertAlmostEqual(row["two_se_interval"][1], 0.4)

    def test_interaction_is_paired_across_all_four_profiles(self):
        groups = {"both": {1: 0.4, 2: 0.2}, "mortality_only": {1: 0.3, 2: 0.1},
                  "fertility_only": {1: 0.2}, "neither": {1: 0.2, 2: 0.0}}
        row = linear_contrast(groups, {"both": 1, "mortality_only": -1,
                                     "fertility_only": -1, "neither": 1})
        self.assertEqual(row["seeds"], [1])
        self.assertAlmostEqual(row["mean"], 0.1)
        self.assertIsNone(row["se"])
        self.assertIsNone(row["two_se_interval"])

    def test_no_matched_outcomes_do_not_imply_zero(self):
        row = linear_contrast({"a": {1: 0.4}, "b": {2: 0.3}}, {"a": 1, "b": -1})
        self.assertEqual(row["n_pairs"], 0)
        self.assertIsNone(row["mean"])


class BaselineValidation(unittest.TestCase):
    def document(self):
        prm = make_params("core")
        conditions = []
        for d, p0 in (("invade", 0.1), ("resist", 0.9)):
            for c in ("on", "off"):
                for kind in ("superego", "neutral"):
                    cell = replace(prm, init_superego=p0, conservation=int(c == "on"),
                                   superego_effects=int(kind == "superego"))
                    conditions.append(dict(direction=d, conservation=c, kind=kind,
                        parameters=asdict(cell), runs=[run(1000, p0)]))
        return prm, dict(engine_sha256=engine_signature(), seed_values=[1000],
                         parameters=asdict(prm), conditions=conditions)

    def test_exact_reference_is_accepted(self):
        prm, data = self.document()
        self.assertEqual(len(validate(data, prm, 1)), 8)

    def test_different_stress_or_demography_cannot_be_reused(self):
        for name in ("stress_cost", "conceive"):
            prm, data = self.document()
            data["parameters"][name] = 0
            with self.assertRaises(ValueError):
                validate(data, prm, 1)

    def test_duplicate_cell_cannot_hide_a_missing_cell(self):
        prm, data = self.document()
        data["conditions"][-1] = data["conditions"][0]
        with self.assertRaises(ValueError):
            validate(data, prm, 1)


if __name__ == "__main__":
    unittest.main()
