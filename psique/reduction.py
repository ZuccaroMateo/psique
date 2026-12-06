"""Controlled assays of the existing core against toy 1.

These use Simulation's normal actions/steps. Frozen demography and a linear
event readout isolate components; they do NOT demonstrate demographic fitness
equivalence or replace the production model with a second toy simulator.
"""
from dataclasses import asdict
from statistics import mean

from .params import make_params
from .sim import Simulation
from .toy import ToyParams, delta_w


def frozen_params(**overrides):
    settings = dict(
        init_pop=4, K=100, init_superego=0.5, mut_sd=0, flip=0,
        pair_rate=0, conceive=0, max_age=10**9,
        m_infant=0, m_infant_fall=0, m_adult=0, m_old=0, m_old_rise=0,
        starve_k=0, starve_child=0, injury_k=0, stress_cost=0,
        stress_fert=0, fert_hunger=0, child_dep=0,
        libido_rate=0, aggression_rate=1, init_libido=0, init_aggression=1,
        init_ego=0, init_radius=1, n_acts=1, noise=0, danger_scale=0,
        ego_tie=0, break_A=10**12, break_L=10**12,
        veto=1, guilt_deed=0.5, guilt_wish=0, guilt_fade=0,
        w_victim=0, w_kin=0, w_band=0, n_witness=0,
        k_band=0, cath_pull=0, hostility_w=0, displace_w=0,
        ambivalence_w=0, pull_base=1, route1=1,
        snatch=0, dmg=0, gift=0, hunger_w=0, love_w=0,
        record_every=10**9)
    settings.update(overrides)
    return make_params("core", **settings)


def paired_core(s=0.8, chi=0, seed=0):
    """Two same-type pairs, one available object each: exact assortment e=1."""
    sim = Simulation(frozen_params(init_strength=s, conservation=chi), seed=seed)
    for carries in (False, True):
        pair = [a for a in sim.agents.values() if a.has_se == carries]
        assert len(pair) == 2
        sim._move(pair[1], pair[0].hid)
    return sim


def pair_assay(s=0.8, chi=0, seed=0, horizons=(25, 100, 400), delta=1):
    """Read real attack/guilt/pressure events using a declared linear readout.

    No births/deaths are allowed, so these scores are not reproductive fitness.
    In same-type pairs, attacks by S/N equal attacks received by S/N.
    No witnessing means h=0. The event-based flow readout should recover toy 1;
    the actual pressure stock provides a separate, deliberately different score.
    """
    sim = paired_core(s, chi, seed)
    q = ToyParams(s=s, e=1, h=0, chi=chi, delta=delta)
    pressure_sum = {False: 0.0, True: 0.0}
    rows = []
    for step in range(1, max(horizons) + 1):
        sim.advance()
        by_type = {k: [a for a in sim.agents.values() if a.has_se == k]
                   for k in (False, True)}
        pressure = {k: mean(a.A for a in group) for k, group in by_type.items()}
        for k in pressure_sum:
            pressure_sum[k] += pressure[k]
        if step not in horizons:
            continue
        n_s, n_n = len(by_type[True]), len(by_type[False])
        rates = {"S": sim.w.att_S / n_s / step, "N": sim.w.att_N / n_n / step}
        deed_rate = mean(a.G for a in by_type[True]) / step
        harm_advantage = q.c * (rates["N"] - rates["S"])
        flow_dam = (pressure[True] - pressure[False]) / step
        stock_dam = (pressure_sum[True] - pressure_sum[False]) / step
        rows.append(dict(
            seed=seed, s=s, chi=chi, horizon=step, toy_parameters=asdict(q),
            attack_rates=rates, deed_guilt_rate=deed_rate,
            residual_pressure=pressure[True], dammed_flow=flow_dam,
            mean_pressure_stock=stock_dam,
            flow_readout=harm_advantage - deed_rate - delta * flow_dam,
            stock_readout=harm_advantage - deed_rate - delta * stock_dam,
            toy_delta_w=delta_w(0.5, q),
            population=len(sim.agents), births=sim.w.births,
            deaths=sum((sim.w.d_age, sim.w.d_hunger, sim.w.d_injury, sim.w.d_stress)),
            breakthroughs=sim.w.breakthroughs, punishments=sim.w.punish))
    return rows


def target_assay(s=0.8, targets=1, trials=5000, seed=0):
    """Independent frozen one-act trials; the actual act routine chooses targets.

    All targets are in the household. State is reset BETWEEN trials, not within
    an act. With positive displacement utility, an attack is possible whenever
    at least one target escapes its independent veto: probability 1-s**targets.
    """
    sim = Simulation(frozen_params(init_pop=targets + 1, init_superego=1,
                                   init_strength=s), seed=seed)
    actor = next(iter(sim.agents.values()))
    for other in list(sim.agents.values())[1:]:
        sim._move(other, actor.hid)
    for _ in range(trials):
        for agent in sim.agents.values():
            agent.A = agent.L = agent.G = agent.H = agent.food = 0
            agent.health = 1
            agent.cath.clear()
            agent.legit_by.clear()
        actor.A = 1
        sim.act(actor)
    return dict(seed=seed, s=s, targets=targets, trials=trials,
                attacks=sim.w.attacks, observed=sim.w.attacks / trials,
                expected=1 - s**targets, toy_single_object=1 - s)


def legitimate_assay(chi=0):
    """Conservation does not switch off lifting a transgressor's protection."""
    sim = paired_core(s=1, chi=chi)
    actor = next(a for a in sim.agents.values() if a.has_se)
    target = next(a for a in sim.agents.values()
                  if a.hid == actor.hid and a is not actor)
    actor.A = 1
    target.legit_by[actor.id] = sim.t + 1
    sim.act(actor)
    return dict(chi=chi, attacks=sim.w.attacks, punishments=sim.w.punish,
                guilt=actor.G, residual_pressure=actor.A)
