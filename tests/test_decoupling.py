"""Decoupled equations, backward trajectories and passive observations."""
from dataclasses import asdict
import hashlib
from itertools import product
from pathlib import Path
import unittest

from psique.params import make_params
from psique.sim import Simulation
from psique.fusion import FusionSimulation
from psique.measurements import Measurements, price_accounting
from psique.reduction import frozen_params
from fixtures.pre_decoupling import PRE_DECOUPLING_ENGINE
from fixtures.pre_decoupling.params import Params as LegacyParams
from fixtures.pre_decoupling.sim import Simulation as LegacySimulation
from test_fusion import state, stable, pressure


class DecoupledFusion(unittest.TestCase):
    def specimen(self, **kw):
        p = frozen_params(fusion=1, binding_mut_sd=0, harshness_mut_sd=0, **kw)
        s = Simulation(p, seed=17)
        a = next(iter(s.agents.values()))
        a.has_se = True
        return s, a

    def test_capacity_does_not_change_reserved_amount(self):
        amounts = []
        bounds = []
        for capacity in (0, .25, .5, 1, 2):
            s, a = self.specimen(init_binding=capacity, init_harshness=.8)
            pressure(s, a, 1, 1)
            amounts.append(s.parts(a)[2])
            bounds.append(s.parts(a)[1])
        self.assertEqual(amounts, [.8]*5)
        self.assertEqual(bounds, sorted(bounds))
        self.assertEqual(bounds[0], 0)
        self.assertAlmostEqual(bounds[-1], .2)

    def test_control_does_not_change_severity(self):
        for control in (0, .5, 1):
            s, a = self.specimen(init_harshness=.6, init_strength=control)
            pressure(s, a, 1, 0)
            self.assertAlmostEqual(s.parts(a)[2], .6)
            self.assertEqual(a.se, control)

    def test_severity_zero_leaves_binding_intact(self):
        s, a = self.specimen(init_harshness=0)
        pressure(s, a, 1, 1)
        self.assertEqual(s.parts(a), (0, 1, 0))

    def test_rebinding_is_bounded_and_conserves_stocks(self):
        for rate in (0, .5, 1):
            s, a = self.specimen(init_harshness=1, pure_rebinding=rate)
            pressure(s, a, 2, 1)
            self.assertEqual((a.A, a.L), (2, 1))
            self.assertAlmostEqual(s.parts(a)[2], 2-rate)
            self.assertAlmostEqual(sum(s.parts(a)), 2)
        # Even abundant libido cannot rebind an irreversible reserve.
        s, a = self.specimen(init_harshness=1, pure_rebinding=0)
        pressure(s, a, 1, 100)
        self.assertEqual(s.parts(a), (0, 0, 1))

    def test_zero_binding_does_not_disable_independent_reserve(self):
        s, a = self.specimen(init_binding=0, init_harshness=1)
        self.assertIsInstance(s, FusionSimulation)
        pressure(s, a, 1, 0)
        s.act(a)
        self.assertEqual(s.parts(a), (0, 0, 1))
        p = make_params(fusion=1, init_binding=0, binding_mut_sd=0, defusion=0)
        self.assertIs(type(Simulation(p)), Simulation)

    def test_new_trait_is_midparent_inherited(self):
        s, a = self.specimen()
        b = list(s.agents.values())[1]
        s.harshnesses[a.id], s.harshnesses[b.id] = .2, .8
        s.birth(a, b)
        self.assertEqual(s.harshness(s.agents[s.next_id-1]), .5)

    def test_neutral_marker_does_not_select_the_new_traits_or_change_rng(self):
        for conservation in (0, 1):
            kw = dict(fusion=1, init_pop=20, K=24, superego_effects=0, conservation=conservation)
            a = Simulation(make_params(init_superego=.1, **kw), seed=19)
            b = Simulation(make_params(init_superego=.9, **kw), seed=19)
            for _ in range(100):
                a.advance(); b.advance()
                self.assertEqual(a.rng.getstate(), b.rng.getstate())
                self.assertEqual(a.harshnesses, b.harshnesses)
                self.assertEqual(a.bindings, b.bindings)
                for x, y in zip(a.agents.values(), b.agents.values()):
                    self.assertEqual((x.id, x.A, x.L, x.G, x.health, x.band, x.hid),
                                     (y.id, y.A, y.L, y.G, y.health, y.band, y.hid))

    def test_legacy_source_is_unchanged_and_trajectories_match(self):
        folder = Path(__file__).parent/'fixtures/pre_decoupling'
        for name in ('sim.py', 'params.py', 'fusion.py'):
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),
                             PRE_DECOUPLING_ENGINE[name])
        for world, conservation, effects in product(('core', 'bands-war'), (0, 1), (0, 1)):
            p = make_params(world, fusion=1, defusion_coupled=1, init_superego=.5,
                            conservation=conservation, superego_effects=effects)
            oldp = LegacyParams(**{k:v for k,v in asdict(p).items()
                                    if k in LegacyParams.__dataclass_fields__})
            old, new = LegacySimulation(oldp, seed=27), Simulation(p, seed=27)
            for _ in range(60):
                old.advance(); new.advance()
                self.assertEqual(old.rng.getstate(), new.rng.getstate())
                self.assertEqual(state(old), state(new))
                self.assertEqual(old.bindings, new.bindings)
                self.assertEqual(old.pure, new.pure)


class PassiveMeasurements(unittest.TestCase):
    def test_exact_price_components_include_mutation_and_start_band(self):
        # Band0 has only carriers; band1 only non-carriers.
        start = {0:(1,0), 1:(0,1)}
        p = price_accounting(start, {0,1}, [(0,1)])
        self.assertAlmostEqual(p['delta'], 1/6)
        self.assertAlmostEqual(p['between'], 1/6)
        self.assertEqual(p['within'], 0)
        self.assertEqual(p['transmission'], 0)
        self.assertAlmostEqual(p['residual'], 0)
        p = price_accounting({0:(1,0), 1:(0,0)}, {0,1}, [(0,0)])
        self.assertEqual(p['between'], 0)
        self.assertAlmostEqual(p['within'], 1/6)
        self.assertAlmostEqual(p['transmission'], -1/3)
        self.assertAlmostEqual(p['delta'], -1/6)
        self.assertAlmostEqual(p['residual'], 0)
        self.assertIsNone(price_accounting(start, set(), [])['delta'])

    def test_observer_has_no_effect_on_full_state_or_random_stream(self):
        for world, fusion, legacy, costs in product(('core','bands-war'), (0,1), (0,1), (0,1)):
            p = make_params(world, fusion=fusion, defusion_coupled=legacy,
                            init_superego=.5, stress_cost=.006*costs, stress_fert=.04*costs)
            bare, watched = Simulation(p, seed=6), Simulation(p, seed=6)
            obs = Measurements(watched, burn=0)
            for _ in range(45):
                bare.advance(); watched.advance()
                self.assertEqual(bare.rng.getstate(), watched.rng.getstate())
                self.assertEqual(state(bare), state(watched))
                self.assertEqual(vars(bare.w), vars(watched.w))
            report = obs.export()
            self.assertLess(report['summary']['price']['max_abs_residual'], 1e-12)

    def test_damage_is_observed_even_with_no_aggression_discharge(self):
        s = Simulation(frozen_params(fusion=1, dmg=.05, binding_mut_sd=0, harshness_mut_sd=0), seed=2)
        a, b = list(s.agents.values())[:2]
        a.A, a.L, a.has_se = 1, 1, False
        obs = Measurements(s, burn=0)
        s.attack(a,b)
        self.assertEqual(obs.people[a.id]['counts']['zero_discharge_attacks'], 1)
        self.assertAlmostEqual(obs.people[a.id]['counts']['health_lost_done'], .05)
        self.assertEqual(a.A, 1)

    def test_injury_credit_uses_healed_wounds_not_last_blow(self):
        s = Simulation(frozen_params(dmg=.05), seed=2)
        a, b, victim = list(s.agents.values())[:3]
        obs = Measurements(s, burn=0)
        s.attack(a,victim)
        obs.heal(victim.id,.4)
        s.attack(b,victim)
        s.die(victim,'injury')
        self.assertAlmostEqual(obs.people[a.id]['counts']['injury_death_credit'], .375)
        self.assertAlmostEqual(obs.people[b.id]['counts']['injury_death_credit'], .625)

    def test_lrs_includes_child_deaths_and_excludes_founders_and_late_births(self):
        p = frozen_params(max_age=30, maturity=5)
        s = Simulation(p, seed=3)
        obs = Measurements(s, burn=0)
        mom, dad = list(s.agents.values())[:2]
        obs.begin_year()
        s.birth(mom,dad)
        c = s.agents[s.next_id-1]
        c.female = True  # update static record too, a deliberate measurement fixture
        obs.people[c.id]['female'] = True
        s.die(c,'age')
        s.t = 40
        report = obs.export()
        row = report['summary']['lrs'][f"{int(c.has_se)}:F"]
        self.assertEqual(row['n'], 1)
        self.assertEqual(row['offspring_born'], 0)
        self.assertEqual(row['offspring_matured'], 0)
        self.assertEqual(sum(r['n'] for r in report['summary']['lrs'].values()), 1)

    def test_exposure_counts_actual_person_years(self):
        s = Simulation(frozen_params(), seed=3)
        obs = Measurements(s,burn=0)
        obs.begin_year()
        s.die(next(iter(s.agents.values())),'age')
        s.t += 1
        obs.end_year()
        obs.begin_year()
        self.assertEqual(sum(r['person_years'] for r in obs.totals.values()), 7)


if __name__ == '__main__':
    unittest.main()
