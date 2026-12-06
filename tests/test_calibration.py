"""Calibration measurements, held-out checks and demographic objective."""
import math
import unittest

from psique.calibration import LifeRecorder, evaluate, measure, period_metrics, targets
from psique.experiments import BENCHMARKS, demography
from psique.params import make_params
from psique.sim import Simulation


def population_metrics():
    return {key: (lo + hi) / 2 for key, _, _, (lo, hi), _ in BENCHMARKS}


def specimen(**updates):
    data = {"completed": True, "demography": population_metrics(),
            "period": {"war_share": 0.14, "raid_involvement_rate": 1,
                       "extinction_probability_generation": 0.17, "F": 0.075}}
    data.update(updates)
    return data


class Measurement(unittest.TestCase):
    def test_light_observer_preserves_state_and_random_stream(self):
        p = make_params("core", init_pop=30, K=36, init_superego=0.5)
        plain, observed = Simulation(p, seed=41), Simulation(p, seed=41)
        rec = LifeRecorder(observed)
        for _ in range(80):
            plain.advance()
            observed.advance()
            self.assertEqual(plain.rng.getstate(), observed.rng.getstate())
            self.assertEqual([(a.id, a.band, a.health, a.A, a.L, a.G) for a in plain.agents.values()],
                             [(a.id, a.band, a.health, a.A, a.L, a.G) for a in observed.agents.values()])
        self.assertEqual(rec.steps[-1]["N"], len(plain.agents))

    def test_compact_and_full_life_tables_agree(self):
        p = make_params("core", init_pop=50, K=60, steps=450, init_superego=0.5)
        result, _ = measure(p, seed=32)
        full = demography(p, seed=32)
        self.assertTrue(result["completed"])
        for key in full:
            with self.subTest(key=key):
                if isinstance(full[key], dict):
                    self.assertEqual(full[key], result["demography"][key])
                elif math.isfinite(full[key]):
                    self.assertAlmostEqual(full[key], result["demography"][key])
                else:
                    self.assertTrue(math.isnan(result["demography"][key]))

    def test_period_counts_use_band_exposure_and_both_raid_participants(self):
        windows = []
        for t, f in ((25, 0.1), (50, 0.05)):
            windows.append({"t": t, "F_between": f, "window": {
                "steps": 25, "band_steps": 150, "raids": 30,
                "d_adult": 50, "d_war_adult": 7, "extinctions": int(t == 50)}})
        result = period_metrics(windows, burn=0)
        self.assertEqual(result["band_years"], 300)
        self.assertEqual(result["war_share"], 0.14)
        self.assertEqual(result["raid_involvement_rate"], 0.4)
        self.assertAlmostEqual(result["F"], 0.075)
        self.assertAlmostEqual(result["extinction_hazard_generation"], 28 / 300)
        self.assertAlmostEqual(result["extinction_probability_generation"], 1 - math.exp(-28 / 300))

    def test_burn_overlapping_window_is_excluded(self):
        record = {"t": 320, "window": {"steps": 40, "band_steps": 200}}
        self.assertEqual(period_metrics([record])["band_years"], 0)


    def test_fertility_uses_age_45_and_generation_uses_both_parents(self):
        from psique.experiments import life_table
        records = [
            {"kind": "agent", "id": 1, "f": 1, "born": 300, "mo": -1, "fa": -1},
            {"kind": "agent", "id": 2, "f": 1, "born": 300, "mo": -1, "fa": -1},
            {"kind": "agent", "id": 3, "f": 0, "born": 295, "mo": -1, "fa": -1},
            {"kind": "agent", "id": 4, "f": 0, "born": 330, "mo": 1, "fa": 3},
            {"kind": "agent", "id": 5, "f": 0, "born": 320, "mo": 2, "fa": 3},
            {"kind": "agent", "id": 6, "f": 0, "born": 340, "mo": 2, "fa": 3},
        ]
        for time, aid in ((342, 1), (350, 2), (360, 3), (420, 4), (410, 5), (430, 6)):
            records.append({"kind": "step", "t": time, "N": 1, "de": [aid, 0]})
        records.append({"kind": "step", "t": 500, "N": 0})
        measured = life_table(make_params("core"), records)
        self.assertEqual(measured["tfr"], 2)
        self.assertEqual(measured["gen"], 32.5)


class Objective(unittest.TestCase):
    def test_war_world_uses_war_specific_violence_target(self):
        a, b = specimen(), specimen()
        a["demography"]["violent"] = b["demography"]["violent"] = 0.3
        self.assertEqual(evaluate([a, b], "bands-war")["failed_means"], 0)
        self.assertEqual(evaluate([a, b], "core")["failed_means"], 1)
        self.assertNotIn("freq_se", {t["key"] for t in targets("bands-war")})

    def test_in_range_mean_can_fail_interval_check(self):
        a, b = specimen(), specimen()
        a["demography"]["surv15"], b["demography"]["surv15"] = 0.45, 0.53
        result = evaluate([a, b], "core")
        check = next(c for c in result["checks"] if c["key"] == "surv15")
        self.assertTrue(check["mean_in_range"])
        self.assertFalse(check["interval_in_range"])

    def test_missing_runs_cannot_pass(self):
        a = specimen(completed=False)
        result = evaluate([a], "core")
        self.assertEqual(result["failed_means"], 7)
        self.assertEqual(result["failed_intervals"], 7)


if __name__ == "__main__":
    unittest.main()
