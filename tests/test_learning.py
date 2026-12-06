"""Regressions for physical neutrality, role transfer and transmission."""
import copy
import unittest

from psique.fusion import FusionSimulation
from psique.learning import LearningSimulation, update
from psique.params import make_params
from test_fusion import state


class LearningChecks(unittest.TestCase):
    def specimen(self, **kwargs):
        return LearningSimulation(make_params("core", init_pop=20, K=24,
                                             init_superego=1, flip=0, fusion=1), seed=24, **kwargs)

    def test_zero_gain_retains_engine_state_and_rng(self):
        learning = self.specimen(gain=0)
        base = FusionSimulation(copy.deepcopy(learning.p), seed=24)
        for _ in range(40):
            learning.advance()
            base.advance()
            self.assertEqual(state(base), state(learning))
            self.assertEqual(base.rng.getstate(), learning.rng.getstate())

    def test_same_sample_is_transferred_in_opposite_roles(self):
        s = self.specimen()
        aid = next(iter(s.agents))
        s.learners[aid]["sample"] = [1, -1]
        s.strategies[aid] = "imitation"
        self.assertEqual([s.bias(aid, c) for c in (0, 1)], [0.5, -0.5])
        s.strategies[aid] = "identification"
        self.assertEqual([s.bias(aid, c) for c in (0, 1)], [-0.5, 0.5])
        s.learners[aid]["frozen"] = True
        old = copy.deepcopy(s.learners[aid])
        s.observe(s.agents[aid], 0, -1)
        self.assertEqual(old, s.learners[aid])

    def test_neutral_marker_matches_resident_including_rng(self):
        for kind in ("individual", "social", "imitation"):
            original = self.specimen(resident=kind)
            original.run(30)
            a, b = copy.deepcopy(original), copy.deepcopy(original)
            a.assign_identification(0.5)
            a.neutral_identification = True
            for _ in range(30):
                a.advance()
                b.advance()
                self.assertEqual(state(a), state(b))
                self.assertEqual(a.rng.getstate(), b.rng.getstate())
                self.assertEqual(dict(a.learners), dict(b.learners))

    def test_strategy_follows_actual_source_parent(self):
        s = self.specimen()
        mom, dad = list(s.agents.values())[:2]
        s.strategies[mom.id] = "identification"
        s.strategies[dad.id] = "social"
        for _ in range(10):
            s.birth(mom, dad)
            row = s.observer.people[s.next_id-1]
            self.assertEqual(s.strategies[row["id"]], s.strategies[row["source_parent"]])
            self.assertEqual(s.learners[row["id"]]["seen"], [0, 0])

    def test_outcome_update_learns_both_actions(self):
        table = [[0.0, 0.0], [0.0, 0.0]]
        for _ in range(30):
            update(table, 0, 1, 0.8)
            update(table, 0, 0, -0.4)
        self.assertGreater(table[0][1], 0.79)
        self.assertLess(table[0][0], -0.39)
        self.assertEqual(table[1], [0.0, 0.0])

    def test_delayed_feedback_reaches_actor_and_witness_together(self):
        s = self.specimen(feedback_delay=2)
        a, witness = list(s.agents.values())[:2]
        s.observer.begin_year()
        s.decisions = [(a.id, 0, 1, (witness.id,))]
        a.H += 1
        s.observer.end_year()
        self.assertEqual(s.learners[a.id]["own"][0][1], 0)
        self.assertEqual(s.learners[witness.id]["social"][0][1], 0)
        s.t = 2
        s.observer.begin_year()
        s.observer.end_year()
        self.assertAlmostEqual(s.learners[a.id]["own"][0][1], -0.05)
        self.assertEqual(s.learners[a.id]["own"], s.learners[witness.id]["social"])


if __name__ == "__main__":
    unittest.main()
