"""Seed pairing and exclusions in the component analysis."""
import unittest
from scripts.fusion_components import ARMS, estimate, summarize


def rows(shift=0):
    out=[]
    for arm in ARMS:
        for effects in (0,1):
            for seed in (9000,9001):
                value=.2 + .1*effects + (.15*effects if arm=="full" else 0)
                out.append(dict(identity=["neither","core",.1,1,arm,effects],
                                seed=seed,extinct=False,metrics={"final_share":value}))
    return out


class ComponentAnalysis(unittest.TestCase):
    def test_matches_seeds_and_contrasts_neutral_adjusted_effects(self):
        data=summarize(list(reversed(rows())))
        effect=next(r for r in data["effects"] if r["arm"]=="full")["effect"]
        self.assertAlmostEqual(effect["mean"],.25)
        contrast=next(r for r in data["changes"] if r["contrast"]=="full-core")["effect"]
        self.assertAlmostEqual(contrast["mean"],.15)
        self.assertEqual(contrast["seeds"],[9000,9001])
        self.assertEqual(contrast["se"],0)

    def test_world_extinction_is_excluded_but_lost_allele_is_valid(self):
        data=rows()
        for row in data:
            if row["identity"][4:] == ["full",1] and row["seed"]==9000:
                row["extinct"]=True
            if row["identity"][4:] == ["full",1] and row["seed"]==9001:
                row["metrics"]["final_share"]=0
        result=summarize(data)
        effect=next(r for r in result["effects"] if r["arm"]=="full")["effect"]
        self.assertEqual(effect["n_pairs"],1)
        self.assertAlmostEqual(effect["mean"],-.2)
        self.assertIsNone(effect["se"])
        self.assertEqual(result["whole_world_extinctions"],1)

    def test_missing_measurements_are_not_zero(self):
        self.assertIsNone(estimate({})["mean"])
        data=rows()
        for row in data:
            row["metrics"]["final_share"]=None
        self.assertTrue(all(r["effect"]["n_pairs"]==0 for r in summarize(data)["effects"]))
