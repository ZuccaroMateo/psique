"""Regression checks for the reviewed baseline and experiment provenance."""
import csv
import json
import math
from pathlib import Path
import tempfile
from types import MethodType
import unittest
from unittest.mock import MagicMock, patch

from psique import experiments as X
from psique.__main__ import write_csv
from psique.params import Params, make_params
from psique.sim import Simulation


def legacy_deaths(self, agents):
    """The pre-review death rule, retained only to check survival invariance."""
    p, rng, t = self.p, self.rng, self.t
    for a in agents:
        if not a.alive:
            continue
        age = t - a.born
        if age >= p.max_age:
            self.die(a, "age")
            continue
        h_age = self.baseline_hazard(age)
        h_hun = (p.starve_child if age < p.maturity else p.starve_k) * a.H
        h_inj = p.injury_k * (1.0 - a.health)
        h_str = p.stress_cost * self.tension(a)
        h = h_age + h_hun + h_inj + h_str
        if rng.random() < h:
            cause = max((h_age, "age"), (h_hun, "hunger"),
                        (h_inj, "injury"), (h_str, "stress"))[1]
            self.die(a, cause)


class CulturalCopying(unittest.TestCase):
    def test_oblique_copying_uses_mothers_band(self):
        for band in (0, 1, 2):
            with self.subTest(band=band):
                p = make_params("core", n_bands=3, init_pop=4, init_superego=1,
                                culture=1, parent_share=0, copy_sd=0, mut_sd=0, flip=0)
                sim = Simulation(p, seed=1)
                sim.pool = list(sim.agents.values())
                sim.bpool = {b: [a for a in sim.pool if a.band == b] for b in range(3)}
                for a in sim.pool:
                    a.se, a.rad = (a.band + 1) / 4, (3 - a.band) / 4
                mom, dad = sim.bpool[band][:2]
                sim.birth(mom, dad)
                child = sim.agents[sim.next_id - 1]
                self.assertEqual(child.band, band)
                self.assertAlmostEqual(child.se, (band + 1) / 4)
                self.assertAlmostEqual(child.rad, (3 - band) / 4)

    def test_neutral_culture_cannot_change_the_random_stream(self):
        base = dict(n_bands=3, init_pop=12, K=18, steps=60, superego_effects=0)
        a = Simulation(make_params("core", culture=0, init_superego=0, **base), seed=31)
        b = Simulation(make_params("core", culture=0.5, init_superego=0.9, **base), seed=31)
        for _ in range(60):
            a.advance()
            b.advance()
            self.assertEqual(a.rng.getstate(), b.rng.getstate())
            self.assertEqual(list(a.agents), list(b.agents))
            self.assertEqual([(x.band, x.health, x.A, x.L) for x in a.agents.values()],
                             [(x.band, x.health, x.A, x.L) for x in b.agents.values()])


class Measurement(unittest.TestCase):
    def test_world_and_band_raid_rates_have_different_denominators(self):
        sim = Simulation(make_params("bands"), seed=1)
        sim.w.steps, sim.w.band_steps, sim.w.raids = 2, 12, 6
        record = sim.snapshot()
        self.assertEqual(record["raids_ps"], 3)
        self.assertEqual(record["raids_per_band_year"], 0.5)

    def test_band_exposure_is_counted_before_deaths(self):
        sim = Simulation(make_params("core", n_bands=2, init_pop=4, K=8,
                                     migration=0, raids=0, fission=0, band_min=0), seed=2)

        def remove_second_band(agents):
            for a in agents:
                if a.alive and a.band == 1:
                    sim.die(a, "age")

        with patch.object(sim, "deaths", side_effect=remove_second_band):
            sim.advance()
        record = sim.snapshot()
        self.assertEqual(record["bands"], 1)
        self.assertEqual(record["band_steps"], 2)

    def test_death_causes_follow_hazard_shares_with_one_random_draw(self):
        for scale in (0.5, 1, 2):
            for fraction, expected in ((0.05, "age"), (0.2, "hunger"),
                                       (0.5, "injury"), (0.9, "stress")):
                with self.subTest(scale=scale, fraction=fraction):
                    p = make_params("core", starve_k=0.2 * scale,
                                    injury_k=0.6 * scale, stress_cost=0.4 * scale)
                    sim = Simulation(p, seed=1)
                    a = next(iter(sim.agents.values()))
                    a.born, a.H, a.health, a.A = -20, 1, 0.5, 1
                    draw = fraction * min(1, scale)
                    with patch.object(sim, "baseline_hazard", return_value=0.1 * scale), \
                         patch.object(sim.rng, "random", return_value=draw) as random_draw:
                        sim.deaths([a])
                    self.assertFalse(a.alive)
                    self.assertEqual(getattr(sim.w, "d_" + expected), 1)
                    random_draw.assert_called_once_with()

    def test_death_attribution_does_not_change_survival_or_random_stream(self):
        fields = ("id", "band", "hid", "health", "A", "L", "H", "G",
                  "has_se", "se", "rad", "lib", "agg", "hun", "ego")
        for scenario in ("core", "bands-war"):
            for conservation in (0, 1):
                with self.subTest(scenario=scenario, conservation=conservation):
                    p = make_params(scenario, conservation=conservation, init_superego=0.5)
                    current, legacy = Simulation(p, seed=8), Simulation(p, seed=8)
                    legacy.deaths = MethodType(legacy_deaths, legacy)
                    for _ in range(70):
                        current.advance()
                        legacy.advance()
                        self.assertEqual(current.rng.getstate(), legacy.rng.getstate())
                        self.assertEqual(
                            [tuple(getattr(a, k) for k in fields) for a in current.agents.values()],
                            [tuple(getattr(a, k) for k in fields) for a in legacy.agents.values()])


class ExperimentProvenance(unittest.TestCase):
    def test_worker_completion_order_does_not_change_csv_seed_labels(self):
        jobs = [(make_params("core"), seed, "core", "run") for seed in (22, 11)]

        def simulate(payload):
            index, _, seed, _, tag = payload
            return index, tag, seed, [{"t": 0, "N": 1, "seed_marker": seed}]

        pool = MagicMock()
        pool.__enter__.return_value = pool
        pool.imap_unordered.side_effect = lambda fn, payload: reversed([fn(p) for p in payload])
        with patch.object(X, "Pool", return_value=pool), patch.object(X, "_simulate", side_effect=simulate):
            result, _ = X.run_jobs(jobs, n_jobs=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.csv"
            write_csv(path, result["run"], [22, 11])
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["seed"]) for row in rows], [22, 11])
        self.assertTrue(all(row["seed"] == row["seed_marker"] for row in rows))

    def test_json_keeps_seed_parameters_histories_and_missing_values(self):
        p = make_params("core", init_pop=8, K=12, steps=4)
        result = X.invasion(p, seeds=2, n_jobs=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invasion.json"
            X.write_invasion_json(path, p, result)
            text = path.read_text(encoding="utf-8")
            document = json.loads(text, parse_constant=lambda s: self.fail(f"Non-JSON value {s}"))
        self.assertEqual(len(document["conditions"]), 8)
        for condition in document["conditions"]:
            self.assertEqual([r["seed"] for r in condition["runs"]], [1000, 1001])
            params = Params(**condition["parameters"])
            for run in condition["runs"]:
                actual = Simulation(params, seed=run["seed"]).run()[-1]
                self.assertEqual(run["history"][-1]["t"], 4)
                self.assertEqual(run["history"][-1]["N"], actual["N"])
                self.assertEqual(run["final_share"], actual["freq_se"])
                self.assertIsNone(run["early_selection"])
        self.assertNotIn("NaN", text)
        self.assertNotIn("Infinity", text)

    def test_missing_or_singleton_samples_cannot_be_clear_evidence(self):
        for xs, ys in (([], []), ([float("nan")], [0.2, 0.3]), ([0.9], [0.1])):
            diff, z = X.welch(xs, ys)
            self.assertTrue(math.isnan(z))
            self.assertEqual(X.strength_word(z), "none")


if __name__ == "__main__":
    unittest.main()
