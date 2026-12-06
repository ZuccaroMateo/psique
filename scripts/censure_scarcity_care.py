"""Compare punishment seeking with and without priority for child care."""
import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from psique.conflict import ConflictSimulation
from psique.params import make_params
from scripts.censure_band_recovery import estimate


YEARS = 190
SEEDS = 64
PHASES = ("scarcity", "recovery", "normal")
SEVERITIES = (0.5, 1.0)


def phase(year):
    if year < 40:
        return "normal"
    position = (year-40) % 30
    if position < 8:
        return "scarcity"
    if position < 20:
        return "recovery"
    return "normal"


def counters(world):
    w = world.w
    return Counter(births=w.births, child_deaths=w.d_child, hunger_deaths=w.d_hunger,
                   injury_deaths=w.d_injury, gifts_to_children=w.gift_child,
                   attacks=w.attacks, provocations=world.provocations, sanctions=world.sanctions,
                   provocations_with_care=world.provocations_with_care,
                   displaced_care=world.provocations_displacing_care-world.care_protected,
                   defended_care=world.care_protected)


def simulate(job):
    seed, pulsed, severity, protect = job
    p = make_params("core", K=50, init_pop=40, init_superego=1, record_every=YEARS+1)
    world = ConflictSimulation(p, seed, severity=severity, motive=4, provocation_food_loss=0,
                               measure_care_displacement=True, protect_child_care=protect)
    phases = {name: Counter() for name in PHASES}
    for year in range(YEARS):
        if not world.agents:
            break
        name = phase(year)
        p.K = 32 if pulsed and name == "scarcity" else 50
        stats = phases[name]
        adults = sum(world.is_adult(agent) for agent in world.agents.values())
        stats["adult_years"] += adults
        stats["child_years"] += len(world.agents) - adults
        before = counters(world)
        world.advance()
        added = counters(world)
        added.subtract(before)
        stats.update(added)
        if year + p.maturity <= YEARS:
            stats["eligible_births"] += added["births"]
        for agent in world.agents.values():
            if agent.born >= 0 and world.age(agent) == p.maturity:
                phases[phase(agent.born)]["recruits"] += 1
                if year >= YEARS-40:
                    phases[phase(agent.born)]["recent_recruits"] += 1
    assert world.food_wasted == 0
    assert world.sanctions <= world.provocations
    assert sum(row["recruits"] for row in phases.values()) <= sum(
        row["eligible_births"] for row in phases.values())
    inactive_counter = "displaced_care" if protect else "defended_care"
    assert all(row[inactive_counter] == 0 for row in phases.values())
    total = Counter()
    for row in phases.values():
        total.update(row)
    total["survivors"] = len(world.agents)
    total["present"] = int(bool(world.agents))
    phases["all"] = total
    return job, {name: dict(row) for name, row in phases.items()}


def metrics(row):
    rates = {}
    for name, numerator, denominator in (
        ("attacks_per_adult_year", "attacks", "adult_years"),
        ("gifts_per_child_year", "gifts_to_children", "child_years"),
        ("child_deaths_per_child_year", "child_deaths", "child_years"),
    ):
        rates[name] = row.get(numerator, 0) / max(1, row.get(denominator, 0))
    keys = ("provocations", "sanctions", "provocations_with_care", "displaced_care",
            "defended_care", "births", "eligible_births", "recruits", "recent_recruits",
            "hunger_deaths", "injury_deaths")
    final_outcomes = {key: row[key] for key in ("survivors", "present") if key in row}
    return dict(rates, **{key: row.get(key, 0) for key in keys}, **final_outcomes)


def summarize(raw):
    rows = []
    for pulsed in (False, True):
        for severity in SEVERITIES:
            for name in (*PHASES, "all"):
                groups = {protect: [metrics(raw[seed, pulsed, severity, protect][name])
                                    for seed in range(SEEDS)]
                          for protect in (False, True)}
                comparisons = {}
                for key in groups[False][0]:
                    a = [row[key] for row in groups[False]]
                    b = [row[key] for row in groups[True]]
                    comparisons[key] = dict(ordinary=statistics.mean(a),
                                            protect=statistics.mean(b),
                                            difference=estimate([x-y for x, y in zip(b, a)]))
                rows.append(dict(pulsed=pulsed, severity=severity, phase=name, metrics=comparisons))
    return rows


def main():
    jobs = [(seed, pulsed, severity, protect) for seed in range(SEEDS)
            for pulsed in (False, True) for severity in SEVERITIES for protect in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        raw = dict(pool.map(simulate, jobs, chunksize=4))
    result = dict(seeds=SEEDS, years=YEARS, founder_count=40, ordinary_food=50, scarce_food=32,
                  protocol="Five cycles after year 40 of eight scarcity, twelve recovery and ten "
                           "ordinary years. Stable controls use the same calendar without scarcity. "
                           "Provocation spends an action and no food. Rescue policy substitutes "
                           "child feeding only when the same nested-choice draw without the "
                           "provocation option would have selected a positive child food gift. "
                           "Recruit phase tracks birth year; births after the follow-up cutoff "
                           "are excluded from eligible_births.",
                  intervals="paired-seed normal 95% intervals",
                  rows=summarize(raw), replications=[dict(seed=seed, pulsed=pulsed, severity=severity,
                                               protect=protect, phases=values)
                                          for (seed, pulsed, severity, protect), values in raw.items()])
    path = Path(__file__).resolve().parents[1] / "results" / "censure-scarcity-care.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
