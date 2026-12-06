"""Unit tests for the minimal core. Run with:  python3 -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from psique import experiments as X  # noqa: E402
from psique import toy  # noqa: E402
from psique.params import Params, coerce, make_params  # noqa: E402
from psique.sim import Simulation  # noqa: E402


class ReductionChecks(unittest.TestCase):
    """Each switch at its special case must give the simpler model (MODEL_BASIS.md, section 12)."""

    def _run(self, fn):
        ok, detail = fn()
        self.assertTrue(ok, detail)

    def test_neutral_marker_is_neutral(self):
        self._run(X.check_neutral_marker)

    def test_zero_strength_is_no_superego(self):
        self._run(X.check_zero_strength)

    def test_conservation_off(self):
        self._run(X.check_conservation_off)

    def test_veto_zero(self):
        self._run(X.check_veto_zero)

    def test_full_veto(self):
        self._run(X.check_full_veto)

    def test_no_guilt(self):
        self._run(X.check_no_guilt)

    def test_guilt_for_life(self):
        self._run(X.check_guilt_for_life)

    def test_no_displacement(self):
        self._run(X.check_no_displacement)

    def test_no_dependence(self):
        self._run(X.check_no_dependence)

    def test_determinism(self):
        self._run(X.check_determinism)

    def test_toy_formula(self):
        self._run(X.check_toy_formula)

    def test_toy3_formula(self):
        self._run(X.check_toy3_formula)

    def test_culture_inert(self):
        self._run(X.check_culture_inert)

    def test_vertical_copy(self):
        self._run(X.check_vertical_copy)

    def test_bands_apart(self):
        self._run(X.check_bands_apart)

    def test_one_band_inert(self):
        self._run(X.check_one_band_inert)


class Mechanics(unittest.TestCase):
    def test_same_seed_same_run(self):
        p = make_params("core", steps=150, init_superego=0.5)
        a = Simulation(p, seed=5).run()
        b = Simulation(p, seed=5).run()
        self.assertEqual([r["N"] for r in a], [r["N"] for r in b])

    def test_presence_gene_from_one_parent(self):
        p = make_params("core", flip=0.0)
        sim = Simulation(p, seed=3)
        mom, dad = list(sim.agents.values())[:2]
        mom.female, dad.female = True, False
        mom.has_se, dad.has_se = True, False
        seen = set()
        for _ in range(60):
            sim.birth(mom, dad)
            seen.add(sim.agents[sim.next_id - 1].has_se)
        self.assertEqual(seen, {True, False})

    def test_protection_radius(self):
        sim = Simulation(make_params("core"), seed=4)
        a, b = list(sim.agents.values())[:2]
        a.rad = 1 / 3                       # household only
        self.assertAlmostEqual(sim.protection(a, b), 0.0)      # b is in another household
        sim._move(b, a.hid)
        self.assertAlmostEqual(sim.protection(a, b), 1.0)
        a.rad = 2 / 3                       # household and band
        sim._move(b, sim._new_household())
        self.assertAlmostEqual(sim.protection(a, b), 1.0)

    def test_legitimate_target_loses_protection(self):
        sim = Simulation(make_params("core"), seed=4)
        a, b = list(sim.agents.values())[:2]
        a.rad = 1.0
        b.legit_by[a.id] = sim.t + 3
        self.assertEqual(sim.protection(a, b), 0.0)

    def test_attack_discharges_in_proportion_to_harm(self):
        sim = Simulation(make_params("core", snatch=0.0), seed=6)
        a, b = list(sim.agents.values())[:2]
        a.A = 5.0
        sim.attack(a, b)
        self.assertAlmostEqual(a.A, 4.0)    # one standard injury discharges 1 unit

    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            coerce("veto", "2")
        with self.assertRaises(ValueError):
            coerce("no_such_thing", "1")
        self.assertEqual(coerce("n_acts", "3"), 3)

    def test_viable_band(self):
        ok, detail = X.check_viability()
        self.assertTrue(ok, detail)


class Recording(unittest.TestCase):
    def test_recorder_matches_the_run(self):
        from psique.record import record_run
        p = make_params("core", steps=60, init_superego=0.5)
        recs = record_run(p, seed=9)
        steps = [r for r in recs if r["kind"] == "step"]
        agents = {r["id"]: r for r in recs if r["kind"] == "agent"}
        self.assertEqual(recs[0]["kind"], "meta")
        self.assertEqual(len(steps), 61)                      # year 0 plus 60 steps
        for st in steps:
            ids = st["f"][0::8]
            self.assertTrue(all(i in agents for i in ids))   # every person on stage is registered
        plain = Simulation(p, seed=9).run()
        self.assertEqual(len(steps[-1]["f"]) // 8, plain[-1]["N"])   # recording doesn't change the run

    def test_standalone_page_carries_its_data(self):
        import tempfile
        from psique.record import record_run, write_standalone
        recs = record_run(make_params("core", steps=20), seed=2)
        with tempfile.TemporaryDirectory() as d:
            path = write_standalone(recs, os.path.join(d, "v.html"))
            html = path.read_text(encoding="utf-8")
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertIn("<title>Psique Band Replay</title>", html)
        self.assertIn('"kind":"meta"', html)


class Toy(unittest.TestCase):
    def test_worked_example(self):
        on = toy.verdict(toy.ToyParams(chi=1))
        off = toy.verdict(toy.ToyParams(chi=0))
        self.assertFalse(on["invades"])
        self.assertTrue(on["resists"])
        self.assertFalse(off["invades"])
        self.assertFalse(off["resists"])

    def test_outlet_problem_gives_coexistence(self):
        eq, low, high = toy.equilibria(toy.ToyParams(delta=2.0))
        kinds = [k for _, k in eq]
        self.assertIn("stable", kinds)
        stable = [p for p, k in eq if k == "stable"][0]
        self.assertAlmostEqual(stable, 0.82, delta=0.01)


class HawkDoveQuick(unittest.TestCase):
    """A short, loose version of the external check (the full one is `python3 -m psique hawkdove`)."""

    def test_direction_of_selection(self):
        base = make_params("hawk-dove", steps=6000)
        lo = Simulation(make_params("hawk-dove", steps=6000, hd_V=1.0, hd_C=5.0), seed=1, mode="contest").run()
        hi = Simulation(make_params("hawk-dove", steps=6000, hd_V=4.0, hd_C=5.0), seed=1, mode="contest").run()
        self.assertLess(lo[-1]["attack_prob"], 0.5)
        self.assertGreater(hi[-1]["attack_prob"], 0.5)
        self.assertIsInstance(base, Params)


if __name__ == "__main__":
    unittest.main()
