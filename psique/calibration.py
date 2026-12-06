"""Demographic calibration measurements and scoring, independent of invasion outcomes."""
from dataclasses import asdict
import math
import statistics

from .experiments import BENCHMARKS, life_table
from .record import CAUSES
from .sim import Simulation


class LifeRecorder:
    """Record only the births, deaths and population counts needed for a life table."""
    def __init__(self, sim):
        self.agents, self.steps, self.pending_deaths = [], [], []
        sim.rec = self
        for a in sim.agents.values():
            self.register(a)
        self.frame(sim)

    def register(self, a):
        self.agents.append({"kind": "agent", "id": a.id, "f": int(a.female), "born": a.born,
                            "mo": a.mother.id if a.mother else -1,
                            "fa": a.father.id if a.father else -1})

    def frame(self, sim):
        self.steps.append({"kind": "step", "t": sim.t, "N": len(sim.agents),
                           "de": self.pending_deaths})
        self.pending_deaths = []

    def death(self, aid, cause):
        self.pending_deaths += [aid, CAUSES[cause]]

    def attack(self, *args):
        pass

    def love(self, *args):
        pass

    def sex(self, *args):
        pass

    def pair(self, *args):
        pass


def period_metrics(history, burn=300):
    """Post-burn period counts; discard windows that overlap the burn-in."""
    records = [r for r in history if r["t"] > burn
               and r["t"] - r.get("window", {}).get("steps", 0) >= burn]
    totals = {}
    for r in records:
        for key, value in r.get("window", {}).items():
            totals[key] = totals.get(key, 0) + value
    exposure = totals.get("band_steps", 0)
    adult_deaths = totals.get("d_adult", 0)
    extinction_rate = totals.get("extinctions", 0) / exposure if exposure else None
    f_values = [(r["F_between"], r["window"]["steps"]) for r in records
                if r.get("F_between") is not None and math.isfinite(r.get("F_between", float("nan")))]
    f_time = sum(weight for _, weight in f_values)
    return {
        "band_years": exposure, "adult_deaths": adult_deaths,
        "war_deaths_adult": totals.get("d_war_adult", 0),
        "war_share": totals.get("d_war_adult", 0) / adult_deaths if adult_deaths else None,
        "raid_involvements": 2 * totals.get("raids", 0),
        "raid_involvement_rate": 2 * totals.get("raids", 0) / exposure if exposure else None,
        "band_extinctions": totals.get("extinctions", 0),
        "extinction_hazard_generation": 28 * extinction_rate if extinction_rate is not None else None,
        "extinction_probability_generation": -math.expm1(-28 * extinction_rate)
                                            if extinction_rate is not None else None,
        "F": sum(value * weight for value, weight in f_values) / f_time if f_time else None,
    }


def measure(prm, seed):
    sim = Simulation(prm, seed=seed)
    recorder = LifeRecorder(sim)
    sim.run()
    records = recorder.agents + recorder.steps
    result = {"seed": seed, "parameters": asdict(prm), "completed": sim.t == prm.steps and bool(sim.agents),
              "demography": life_table(prm, records), "period": period_metrics(sim.history)}
    raw = {"life_records": records, "history": sim.history}
    return result, raw


def targets(scenario):
    out = [{"section": "demography", "key": key, "lo": lo, "hi": hi,
            "target": (lo + hi) / 2, "origin": "existing BENCHMARKS",
            "bounded": key in ("surv15", "violent")}
           for key, _, _, (lo, hi), _ in BENCHMARKS if scenario != "bands-war" or key != "violent"]
    if scenario != "core":
        # Working tolerances for the reference points in MODEL_BASIS 17.7.
        # They are calibration choices, not claimed empirical confidence intervals.
        war = scenario == "bands-war"
        world = (
            ("war_share", 0.11 if war else 0.0, 0.17 if war else 0.02, 0.14 if war else 0.009, True),
            ("raid_involvement_rate", 0.5 if war else 0.1, 2.0 if war else 0.5, 1.0 if war else 0.25, False),
            ("extinction_probability_generation", 0.016 if war else 0.0, 0.31 if war else 0.016,
             0.17 if war else 0.0, True),
            ("F", 0.05, 0.15, 0.075, True),
        )
        out += [{"section": "period", "key": key, "lo": lo, "hi": hi, "target": target,
                 "origin": "MODEL_BASIS 17.7 reference plus explicit working tolerance", "bounded": bounded}
                for key, lo, hi, target, bounded in world]
    return out


def evaluate(runs, scenario):
    checks = []
    for target in targets(scenario):
        values = [r[target["section"]].get(target["key"]) for r in runs if r["completed"]]
        values = [v for v in values if v is not None and math.isfinite(v)]
        avg = statistics.mean(values) if values else None
        se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) >= 2 else None
        interval = [max(0, avg - 2 * se), avg + 2 * se] if se is not None else None
        if interval and target["bounded"]:
            interval[1] = min(1, interval[1])
        lo, hi = target["lo"], target["hi"]
        inside = avg is not None and lo <= avg <= hi and len(values) == len(runs)
        interval_inside = inside and interval is not None and lo <= interval[0] and interval[1] <= hi
        width = (hi - lo) / 2
        error = ((avg - target["target"]) / width) ** 2 if avg is not None else 1e6
        margin = min(avg - lo, hi - avg) / width if avg is not None else -1e6
        checks.append(dict(target, mean=avg, se=se, interval_2se=interval,
                           n=len(values), mean_in_range=inside, interval_in_range=interval_inside,
                           squared_error=error, margin=margin))
    return {"scenario": scenario, "n_seeds": len(runs), "completed": sum(r["completed"] for r in runs),
            "failed_means": sum(not c["mean_in_range"] for c in checks),
            "failed_intervals": sum(not c["interval_in_range"] for c in checks),
            "min_margin": min(c["margin"] for c in checks),
            "loss": statistics.mean(c["squared_error"] for c in checks),
            "checks": checks}
