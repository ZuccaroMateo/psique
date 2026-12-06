"""Fusion mechanics and exact comparison against the frozen pre-fusion engine."""
import hashlib
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from psique.params import make_params
from psique.sim import Simulation
from psique.fusion import FusionSimulation
from psique.reduction import frozen_params
from psique.record import Recorder
from fixtures.pre_fusion import PRE_FUSION_ENGINE
from fixtures.pre_fusion.params import Params as OldParams
from fixtures.pre_fusion.sim import Simulation as OldSimulation, Agent as OldAgent


def stable(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [stable(v) for v in value]
    if hasattr(value, "id"):
        return value.id
    return value


def state(sim, exclude_marker=False):
    fields = [k for k in OldAgent.__slots__ if not (exclude_marker and k == "has_se")]
    return stable({
        "agents": [[getattr(a, k) for k in fields] for a in sim.agents.values()],
        "households": {k: sorted(v) for k, v in sim.households.items()},
        "next": [sim.next_id, sim.next_hid],
        "newborns": [(a.id, b.id) for a, b in sim.newborns],
        "history": sim.history,
    })


def sample(**kw):
    p = frozen_params(fusion=1, defusion_coupled=1, binding_mut_sd=0, init_binding=1, **kw)
    sim = Simulation(p, seed=17)
    a, b = list(sim.agents.values())[:2]
    a.has_se = b.has_se = False
    return sim, a, b


def pressure(sim, a, A, L):
    a.A = 0
    a.L = L
    sim.pure[a.id] = 0
    sim.add_aggression(a, A)


class FrozenReduction(unittest.TestCase):
    def test_oracle_has_not_been_modified(self):
        folder = Path(__file__).parent / "fixtures/pre_fusion"
        for name in ("sim.py", "params.py"):
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                             PRE_FUSION_ENGINE[name])

    def test_zero_fusion_is_the_same_engine_and_random_stream(self):
        for world, costs, conservation, marker, p0 in product(
                ("core", "bands", "bands-war"), ("both", "neither"), (0, 1), (0, 1), (0.1, 0.9)):
            with self.subTest(world=world, costs=costs, conservation=conservation, marker=marker,p0=p0):
                overrides = dict(conservation=conservation, superego_effects=marker, init_superego=p0)
                if costs == "neither":
                    overrides.update(stress_cost=0, stress_fert=0)
                p = make_params(world, **overrides)
                common = {k: v for k,v in asdict(p).items() if k in OldParams.__dataclass_fields__}
                old, new = OldSimulation(OldParams(**common),seed=13), Simulation(p,seed=13)
                self.assertIs(type(new), Simulation)
                self.assertEqual(state(old), state(new))
                for _ in range(25):
                    old.advance()
                    new.advance()
                    self.assertEqual(old.rng.getstate(), new.rng.getstate())
                    self.assertEqual(state(old), state(new))
                    self.assertEqual(vars(old.w),vars(new.w))

    def test_zero_fixed_capacity_is_also_core(self):
        p=make_params(fusion=1, defusion_coupled=1, init_binding=0, binding_mut_sd=0, init_superego=0.5)
        sim=Simulation(p, seed=4)
        self.assertIs(type(sim), Simulation)
        common={k:v for k,v in asdict(p).items() if k in OldParams.__dataclass_fields__}
        old=OldSimulation(OldParams(**common),seed=4)
        for _ in range(50):
            old.advance(); sim.advance()
            self.assertEqual(old.rng.getstate(),sim.rng.getstate())
            self.assertEqual(state(old),state(sim))


class FusionMechanics(unittest.TestCase):
    def test_factory_and_partition_conserve_total_aggression(self):
        sim,a,b=sample()
        self.assertIsInstance(sim,FusionSimulation)
        for has_se,cap,A,L,s in product((False,True),(0,0.2,1,3),(0,0.4,3),(0,0.1,2),(0,0.8,1)):
            a.has_se,a.se=has_se,s
            sim.bindings[a.id]=cap
            pressure(sim,a,A,L)
            free,bound,pure=sim.parts(a)
            self.assertGreaterEqual(min(free,bound,pure),0)
            self.assertAlmostEqual(free+bound+pure,A)
            self.assertLessEqual(bound,sim.p.fusion*cap*L+1e-12)
            if not has_se:
                self.assertEqual(pure,0)

    def test_superego_takes_share_before_libido_binds(self):
        sim,a,b=sample()
        a.has_se,a.se=True,0.8
        pressure(sim,a,2,10)
        free,bound,pure=sim.parts(a)
        self.assertAlmostEqual(pure,1.6)
        self.assertAlmostEqual(bound,0.4)
        self.assertAlmostEqual(free,0)

    def test_mastery_spends_bound_aggression_and_pays_libido(self):
        sim,a,b=sample()
        a.A,a.L=3,2
        sim.mastery(a)
        self.assertEqual((a.A,a.L),(2,1))
        self.assertEqual(sim.fusion_counts["bound_mastery"],1)
        self.assertEqual(sim.w.attacks,0)
        self.assertEqual(sim.w.births,0)

    def test_mastery_cannot_spend_pure_superego_aggression(self):
        sim,a,b=sample()
        a.has_se,a.se=True,1
        pressure(sim,a,3,2)
        sim.mastery(a)
        self.assertEqual((a.A,a.L),(3,2))

    def test_sex_spends_only_available_bound_energy(self):
        sim,a,b=sample()
        a.A,a.L,b.A,b.L=3,2,2,2
        sim.sex(a,b)
        self.assertEqual((a.A,a.L,b.A,b.L),(2,1,1.5,1.5))
        self.assertEqual(sim.fusion_counts["bound_sex"],1.5)

    def test_attack_cannot_discharge_bound_energy(self):
        sim,a,b=sample()
        a.A,a.L=1,2
        sim.attack(a,b)
        self.assertEqual(a.A,1)
        self.assertEqual(sim.fusion_counts["free_discharge"],0)

    def test_pure_aggression_has_a_legitimate_outlet(self):
        sim,a,b=sample()
        a.has_se,a.se=True,1
        pressure(sim,a,1,0)
        b.legit_by[a.id]=sim.t+2
        sim.attack(a,b)
        self.assertEqual(a.A,0)
        self.assertEqual(a.G,0)
        self.assertEqual(sim.w.punish,1)
        self.assertEqual(sim.fusion_counts["pure_discharge"],1)

    def test_pure_aggression_cannot_normally_discharge_on_protected_target(self):
        sim,a,b=sample()
        a.has_se,a.se=True,1
        pressure(sim,a,1,0)
        sim.attack(a,b)
        self.assertEqual(a.A,1)
        self.assertGreater(a.G,0)

    def test_no_noise_means_no_pure_aggression_escape(self):
        sim,a,b=sample(init_superego=1,veto=1)
        a.has_se,a.se=True,1
        pressure(sim,a,3,0)
        sim._move(b,a.hid)
        sim.act(a)
        self.assertEqual(sim.fusion_counts["escapes"],0)
        self.assertEqual(sim.w.attacks,0)

    def test_noise_escape_can_bypass_veto_but_still_produces_deed_guilt(self):
        sim,a,b=sample(noise=0.3,init_superego=1,veto=1)
        a.has_se,a.se=True,1
        pressure(sim,a,1,0)
        sim._move(b,a.hid)
        with patch.object(sim.rng,"random",return_value=0):
            sim.act(a)
        self.assertEqual(sim.fusion_counts["escapes"],1)
        self.assertEqual(a.A,0)
        self.assertGreater(a.G,0)

    def test_binding_is_inherited_without_extra_draw_when_mutation_zero(self):
        sim,a,b=sample()
        sim.bindings[a.id],sim.bindings[b.id]=2,1
        sim.birth(a,b)
        child=sim.agents[sim.next_id-1]
        self.assertEqual(sim.binding(child),1.5)

    def test_neutral_marker_remains_neutral_with_evolving_binding(self):
        kw=dict(fusion=1,binding_mut_sd=0.04,superego_effects=0,init_pop=20,K=24)
        a=Simulation(make_params(init_superego=0.1,**kw),seed=8)
        b=Simulation(make_params(init_superego=0.9,**kw),seed=8)
        for _ in range(90):
            a.advance(); b.advance()
            self.assertEqual(a.rng.getstate(),b.rng.getstate())
            for x,y in zip(a.agents.values(),b.agents.values()):
                self.assertEqual((x.id,x.A,x.L,x.G,x.health,x.band,x.hid),
                                 (y.id,y.A,y.L,y.G,y.health,y.band,y.hid))
            self.assertEqual(a.bindings,b.bindings)

    def test_recorder_keeps_binding_and_mastery_events(self):
        sim,a,b=sample()
        rec=Recorder(sim)
        a.A,a.L=1,1
        sim.mastery(a)
        rec.frame(sim)
        self.assertEqual(rec.agents[0]["binding"],1)
        self.assertEqual(len(rec.steps[-1]["ma"]),3)
        self.assertAlmostEqual(sum(sim.parts(a)),a.A)

    def test_binding_alone_does_not_erase_tension(self):
        sim,a,b=sample()
        a.A,a.L,a.G=2,2,1
        self.assertEqual(sim.tension(a),5)
        self.assertEqual(sim.parts(a),(0,2,0))


class PersistentReserve(unittest.TestCase):
    def test_mastery_does_not_reduce_an_existing_pure_reserve(self):
        sim,a,b=sample()
        a.has_se,a.se=True,0.5
        pressure(sim,a,2,2)
        before=sim.pure[a.id]
        sim.mastery(a)
        self.assertEqual(sim.pure[a.id],before)
        self.assertEqual(sim.parts(a)[2],before)
        self.assertEqual(a.A,1)

    def test_sex_does_not_discharge_pure_energy(self):
        sim,a,b=sample()
        a.has_se,a.se=True,0.5
        pressure(sim,a,2,2)
        sim.sex(a,b)
        self.assertEqual(sim.pure[a.id],1)
        self.assertEqual(a.A,1)

    def test_reserves_remain_within_total_stock_in_full_runs(self):
        for conservation in (0,1):
            sim=Simulation(make_params(fusion=1,conservation=conservation,
                                       init_superego=0.5,init_pop=30,K=36),seed=5)
            for _ in range(100):
                sim.advance()
                for a in sim.agents.values():
                    self.assertGreaterEqual(sim.pure.get(a.id,0),0)
                    self.assertLessEqual(sim.pure.get(a.id,0),a.A+1e-10)
                    self.assertAlmostEqual(sum(sim.parts(a)),a.A)
                    self.assertGreaterEqual(a.L,0)


class SolitaryMastery(unittest.TestCase):
    def test_mastery_is_available_without_another_person(self):
        sim,a,b=sample()
        a.A,a.L=1,1
        self.assertEqual(sim.present(a),[])
        sim.act(a)
        self.assertEqual(sim.fusion_counts["mastery"],1)
        self.assertEqual((a.A,a.L),(0,0))
