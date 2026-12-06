"""Regression checks for the toy audit: real core mechanics and analytic limits."""
import math
import unittest

from psique.reduction import paired_core, pair_assay, target_assay, legitimate_assay
from psique.toy import ToyParams, Toy3Params, punishment, absorbed, delta_w, within3


class ToyBoundaries(unittest.TestCase):
    def test_no_superego_strength_has_no_effect(self):
        for chi in (0, 1):
            q = ToyParams(s=0, chi=chi)
            for p in (0, 0.5, 1):
                self.assertEqual(punishment(p, q), 0)
                self.assertEqual(absorbed(p, q), 1)
                self.assertEqual(delta_w(p, q), 0)

    def test_no_transgression_uses_finite_rare_mutant_limit(self):
        q = ToyParams(s=1, h=2, delta=3)
        self.assertEqual(punishment(1, q), 2)
        self.assertEqual(absorbed(1, q), 0)
        self.assertTrue(math.isfinite(delta_w(1, q)))
        self.assertAlmostEqual(delta_w(1, q), delta_w(1 - 1e-9, q), places=7)
        self.assertEqual(within3(1, Toy3Params(s=1, h=2, delta=3)), delta_w(1, q))


class CoreCorrespondence(unittest.TestCase):
    def test_frozen_pairs_have_exactly_one_same_type_object(self):
        sim = paired_core()
        for a in sim.agents.values():
            pres = sim.present(a)
            self.assertEqual(len(pres), 1)
            self.assertEqual(pres[0].has_se, a.has_se)

    def test_retained_pressure_is_a_stock_not_a_flow(self):
        rows = pair_assay(s=1, chi=1, horizons=(10, 40))
        for row in rows:
            t = row["horizon"]
            self.assertEqual(row["residual_pressure"], t)
            self.assertEqual(row["mean_pressure_stock"], (t + 1) / 2)
            self.assertEqual(row["flow_readout"], row["toy_delta_w"])
            self.assertEqual(row["population"], 4)
            self.assertEqual(row["births"] + row["deaths"] + row["breakthroughs"], 0)
        self.assertLess(rows[1]["stock_readout"], rows[0]["stock_readout"])

    def test_without_conservation_the_extreme_pair_readout_matches(self):
        for s in (0, 1):
            row = pair_assay(s=s, chi=0, horizons=(20,))[0]
            self.assertEqual(row["flow_readout"], row["toy_delta_w"])
            self.assertEqual(row["stock_readout"], row["flow_readout"])

    def test_displacement_gives_more_than_one_veto_opportunity(self):
        for k in (1, 5):
            row = target_assay(targets=k, trials=4000, seed=91)
            se = math.sqrt(row["expected"] * (1 - row["expected"]) / row["trials"])
            self.assertLessEqual(abs(row["observed"] - row["expected"]), 6 * se)
        self.assertGreater(row["observed"], 0.5)

    def test_legitimacy_does_not_depend_on_conservation(self):
        for chi in (0, 1):
            row = legitimate_assay(chi)
            self.assertEqual(row["punishments"], 1)
            self.assertEqual(row["guilt"], 0)


if __name__ == "__main__":
    unittest.main()
