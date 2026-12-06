"""Prespecified component comparisons with passive individual measurements.

Execute on a frozen copy of the source (scripts/frozen_run.py). Each per-seed file
is immutable, strict JSON gzip; resume validates the exact protocol and hashes.
"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
from itertools import product
import json
import math
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, stdev
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psique.params import make_params, Params
from psique.sim import Simulation
from psique.measurements import Measurements
from psique.experiments import engine_signature

ARMS = {
    "core": dict(fusion=0, defusion=0, fusion_escape=0),
    "binding": dict(fusion=1, defusion=0, fusion_escape=0),
    "reserve": dict(fusion=1, defusion=1, fusion_escape=0),
    "full": dict(fusion=1, defusion=1, fusion_escape=1),
}
COSTS = {"neither": dict(stress_cost=0, stress_fert=0),
         "both": dict(stress_cost=Params().stress_cost, stress_fert=Params().stress_fert)}
WORLDS = ("core", "bands", "bands-war")


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def write_json(path, data):
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False)+"\n", encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(values):
    seeds = sorted(values)
    xs = [values[s] for s in seeds]
    m = mean(xs) if xs else None
    se = stdev(xs)/math.sqrt(len(xs)) if len(xs)>1 else None
    return dict(n_pairs=len(xs), seeds=seeds, differences=xs, mean=m, se=se,
                two_se_interval=[m-2*se, m+2*se] if se is not None else None)


def subtract(a, b):
    return {s:a[s]-b[s] for s in a.keys() & b.keys()
            if a[s] is not None and b[s] is not None}


def difference(a, b):
    return a-b if a is not None and b is not None else None


def worker(job):
    index, identity, pdict, seed, burn, destination = job
    p = Params(**pdict)
    sim = Simulation(p, seed=seed)
    obs = Measurements(sim, burn=burn)
    history = sim.run()
    measured = obs.export()
    rates = measured["summary"]["rates"]
    lrs = measured["summary"]["lrs"]
    metrics = {k: difference(rates["1"][k], rates["0"][k]) for k in rates["0"]}
    metrics.update({
        "lrs_F_born": difference(lrs["1:F"]["offspring_born"], lrs["0:F"]["offspring_born"]),
        "lrs_F_matured": difference(lrs["1:F"]["offspring_matured"], lrs["0:F"]["offspring_matured"]),
        "lrs_M_born": difference(lrs["1:M"]["offspring_born"], lrs["0:M"]["offspring_born"]),
        "lrs_M_matured": difference(lrs["1:M"]["offspring_matured"], lrs["0:M"]["offspring_matured"]),
    })
    metrics.update({"price_"+k:v for k,v in measured["summary"]["price"].items()
                    if k in ("between","within","transmission","delta")})
    final_share = history[-1]["freq_se"] if sim.agents else None
    metrics["final_share"] = final_share
    row = clean(dict(index=index, identity=identity, seed=seed, parameters=pdict,
                     observed_until=sim.t, extinct=not bool(sim.agents),
                     final_share=final_share, metrics=metrics,
                     measurements=measured["summary"], counts=measured["totals"]))
    destination = Path(destination)
    temporary = destination.with_suffix(".partial")
    payload = dict(summary=row, history=history, measurements=measured)
    with gzip.open(temporary, "wt", encoding="utf8", compresslevel=1) as stream:
        json.dump(clean(payload), stream, allow_nan=False, separators=(",",":"))
    temporary.replace(destination)
    row["file"] = destination.name
    row["sha256"] = sha(destination)
    return row


def summarize(rows):
    cells = {}
    for row in rows:
        cells.setdefault(tuple(row["identity"]), {})[row["seed"]] = row
    effects, changes, interactions = [], [], []
    metrics = sorted(rows[0]["metrics"]) if rows else []
    for cost, world, p0, conservation in sorted({tuple(k[:4]) for k in cells}):
        grouped = {}
        for arm in ARMS:
            tr = cells.get((cost,world,p0,conservation,arm,1), {})
            nt = cells.get((cost,world,p0,conservation,arm,0), {})
            per_metric = {}
            for metric in metrics:
                # The world-extinction indicator is separately retained.
                # Lost alleles are valid zero/one prevalence, not extinct worlds.
                left = {s:r["metrics"][metric] for s,r in tr.items() if not r["extinct"]}
                right = {s:r["metrics"][metric] for s,r in nt.items() if not r["extinct"]}
                values = subtract(left,right)
                per_metric[metric] = values
                effects.append(dict(cost=cost, world=world, p0=p0, conservation=conservation,
                                    arm=arm, metric=metric, effect=estimate(values)))
            grouped[arm] = per_metric
        for left,right,label in (("binding","core","binding-core"),("reserve","binding","reserve-binding"),
                                 ("full","reserve","escapes"),("full","core","full-core")):
            for metric in metrics:
                changes.append(dict(cost=cost,world=world,p0=p0,conservation=conservation,
                                    contrast=label,metric=metric,
                                    effect=estimate(subtract(grouped[left][metric],grouped[right][metric]))))
    for world,p0,conservation,arm,metric in sorted({
            (r["world"],r["p0"],r["conservation"],r["arm"],r["metric"]) for r in effects}):
        relevant = {r["cost"]:r["effect"] for r in effects if
                    (r["world"],r["p0"],r["conservation"],r["arm"],r["metric"]) ==
                    (world,p0,conservation,arm,metric)}
        if set(relevant) == {"neither","both"}:
            values = {cost:dict(zip(row["seeds"],row["differences"])) for cost,row in relevant.items()}
            interactions.append(dict(world=world,p0=p0,conservation=conservation,arm=arm,metric=metric,
                                     neither_minus_both=estimate(subtract(values["neither"],values["both"]))))
    return dict(effects=effects, changes=changes, cost_interactions=interactions,
                simulations=len(rows), whole_world_extinctions=sum(r["extinct"] for r in rows),
                uncertainty="paired seeds; exploratory mean +/- 2 SE, no multiplicity correction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("fusion-components"))
    parser.add_argument("--costs",nargs="+",choices=tuple(COSTS),default=["neither","both"])
    parser.add_argument("--seeds",type=int,default=16)
    parser.add_argument("--seed-start",type=int,default=9000)
    parser.add_argument("--steps",type=int,default=1700)
    parser.add_argument("--burn",type=int,default=300)
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if min(args.seeds,args.steps,args.jobs) < 1 or not 0 <= args.burn < args.steps:
        parser.error("positive seeds/steps/jobs and 0 <= burn < steps required")
    output=args.output
    output.mkdir(parents=True,exist_ok=args.resume)
    (output/"runs").mkdir(exist_ok=True)
    script_hash=sha(Path(__file__))
    protocol=dict(schema="fusion-components-v2",engine_sha256=engine_signature(),
        driver_sha256=script_hash,worlds=WORLDS,arms=ARMS,costs={k:COSTS[k] for k in args.costs},
        seed_values=list(range(args.seed_start,args.seed_start+args.seeds)),
        steps=args.steps,burn=args.burn,founder_shares=[.1,.9],conservation=[1,0],neutral_controls=True,
        binding_initial=1,binding_mut_sd=.04,init_harshness=.8,harshness_mut_sd=.04,
        defusion_coupled=0,pure_rebinding=0,culture=0,biological_refit=False,
        primary="incremental paired changes in final gene prevalence relative to neutral marker",
        secondary="exposure-corrected harm/reproduction, completed-cohort LRS, realized Price accounting",
        limitations=["fixed injury per attack can cause harm with zero discharge",
                     "binding adds sexual discharge utility; no direct causal separation of that pathway",
                     "harshness is a model trait, not an age/maturity measure",
                     "Price covariances include drift; not a causal identification of group selection",
                     "fusion worlds have not been independently demographically calibrated"])
    protocol=clean(protocol)
    pp=output/"protocol.json"
    if pp.exists():
        if json.loads(pp.read_text(encoding="utf8")) != protocol:
            raise ValueError("Cannot resume a different protocol/source")
    else:
        write_json(pp,protocol)
    indexpath=output/"index.json"
    journal=output/"index.jsonl"
    if journal.exists():
        rows=[json.loads(line) for line in journal.read_text(encoding="utf8").splitlines() if line]
    else:
        rows=json.loads(indexpath.read_text(encoding="utf8")) if indexpath.exists() else []
    completed={r["index"]:r for r in rows}
    if len(completed) != len(rows):
        raise ValueError("Duplicate trajectory identities")
    for row in rows:
        if sha(output/"runs"/row["file"]) != row["sha256"]:
            raise ValueError("Existing result hash changed")
    started=time.perf_counter()
    # Complete the no-cost regime before its direct-cost sensitivity.
    for cost in args.costs:
        jobs=[]
        for world,p0,conservation,arm,effects,seed in product(
                WORLDS,(.1,.9),(1,0),ARMS,(1,0),protocol["seed_values"]):
            identity=[cost,world,p0,conservation,arm,effects]
            pdict=asdict(make_params(world,**COSTS[cost],**ARMS[arm],
                init_superego=p0,conservation=conservation,superego_effects=effects,
                defusion_coupled=0,pure_rebinding=0,steps=args.steps))
            index="--".join(map(str,identity+[seed]))
            if index not in completed:
                jobs.append((index,identity,pdict,seed,args.burn,str(output/"runs"/(index+".json.gz"))))
        print(f"{cost}: {len(jobs)} new trajectories; {len(completed)} already indexed",flush=True)
        with Pool(args.jobs) as pool:
            for row in pool.imap_unordered(worker,jobs):
                completed[row["index"]]=row
                with journal.open("a",encoding="utf8") as stream:
                    stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                    stream.flush()
                n=len(completed)
                if n%16 == 0:
                    print(f"Completed {n}; elapsed {time.perf_counter()-started:.1f}s; "
                          f"last={row['identity']}/{row['seed']}",flush=True)
        rows=sorted(completed.values(),key=lambda r:r["index"])
        write_json(indexpath,rows)
        write_json(output/"summary.json",summarize(rows))
        print(f"{cost}: complete; summary and per-seed measurements saved",flush=True)
    write_json(output/"summary.json",summarize(rows))
    write_json(output/"status.json",dict(complete=True,simulations=len(rows),elapsed_seconds=time.perf_counter()-started))
    print(f"Complete: {len(rows)} trajectories, elapsed {time.perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__":
    main()
