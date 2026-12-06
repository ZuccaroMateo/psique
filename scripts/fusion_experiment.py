"""Fusion x direct-tension-cost comparison, with an explicit legacy reduction bridge."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from psique import experiments as X
from psique.params import Params, make_params
from scripts.stress_sensitivity import effect_values, linear_contrast, format_estimate, dump
from scripts.rebuild_baseline import tail_summary
from fixtures.pre_fusion import PRE_FUSION_ENGINE
from fixtures.pre_fusion.params import Params as OldParams

WORLDS = ("core","bands","bands-war")
COSTS = {"both": dict(stress_cost=0.006,stress_fert=0.04),
         "neither": dict(stress_cost=0,stress_fert=0)}
KEYS = [(d,c) for d in ("invade","resist") for c in ("on","off")]
METRICS = ("N","tension_S","tension_N","guilt_S","attacks_pa","births_ps","strength",
           "aggression","binding","free_A_S","bound_A_S","pure_A_S","free_A_N",
           "bound_A_N","pure_A_N","mastery_pa","escape_pa","raids_per_band_year")
OLD_FIELDS = set(OldParams.__dataclass_fields__)


def validate_document(data, prm, legacy=False):
    signature = PRE_FUSION_ENGINE if legacy else X.engine_signature()
    if data.get("engine_sha256") != signature:
        raise ValueError("Unrecognized source; legacy hashes must remain original")
    project = lambda values: {k:v for k,v in values.items() if k in OLD_FIELDS} if legacy else values
    if data["parameters"] != project(asdict(prm)):
        raise ValueError("Different biological or experimental parameters")
    seeds=list(range(1000,1016))
    if data["seed_values"] != seeds:
        raise ValueError("Different seed labels")
    cs={(c["direction"],c["conservation"],c["kind"]):c for c in data["conditions"]}
    expected={(d,c,k) for d,c in KEYS for k in ("superego","neutral")}
    if len(data["conditions"])!=8 or set(cs)!=expected:
        raise ValueError("Missing or duplicate cells")
    for (d,c,k),cell in cs.items():
        q=replace(prm,init_superego=0.1 if d=="invade" else 0.9,
                  conservation=int(c=="on"),superego_effects=int(k=="superego"))
        if cell["parameters"]!=project(asdict(q)):
            raise ValueError("Different cell parameters")
        if sorted(r["seed"] for r in cell["runs"])!=seeds:
            raise ValueError("Missing or duplicate per-seed outcomes")
    return cs


def summarize(documents):
    effects,changes,interactions=[],[],[]
    for world,contexts in documents.items():
        groups={}
        for cost,levels in contexts.items():
            for level,data in levels.items():
                cs={(c["direction"],c["conservation"],c["kind"]):c for c in data["conditions"]}
                for d,c in KEYS:
                    tr,nr=cs[d,c,"superego"]["runs"],cs[d,c,"neutral"]["runs"]
                    values=effect_values(tr,nr)
                    groups[cost,d,c,level]=values
                    effects.append(dict(world=world,cost=cost,fusion=level,direction=d,conservation=c,
                        effect=linear_contrast({"effect":values},{"effect":1}),
                        superego_extinct=sum(r["extinct"] for r in tr),
                        neutral_extinct=sum(r["extinct"] for r in nr),
                        superego_tail={k:tail_summary(tr,k) for k in METRICS},
                        neutral_tail={k:tail_summary(nr,k) for k in METRICS}))
        for cost in COSTS:
            for d,c in KEYS:
                on=groups.get((cost,d,c,"on")); off=groups.get((cost,d,c,"off"))
                if on is not None and off is not None:
                    changes.append(dict(world=world,cost=cost,direction=d,conservation=c,
                        change=linear_contrast({"on":on,"off":off},{"on":1,"off":-1})))
        for d,c in KEYS:
            names={f"{cost}_{level}":groups.get((cost,d,c,level))
                   for cost in COSTS for level in ("on","off")}
            if all(v is not None for v in names.values()):
                interactions.append(dict(world=world,direction=d,conservation=c,
                    interaction=linear_contrast(names,{"neither_on":1,"neither_off":-1,
                                                       "both_on":-1,"both_off":1})))
    return dict(interpretation="Effects are final superego-minus-neutral frequency. Fusion changes "
                "are differences of those effects, matched by seed. The cost interaction is fusion's "
                "change with neither cost minus its change with both costs. Exploratory +/-2 SE "
                "intervals condition on matched whole-world survival. The old references retain "
                "their original hashes and are reused only through the documented zero-fusion bridge.",
                effects=effects,changes=changes,cost_interactions=interactions)


def save(folder,summary,complete=False):
    summary["status"]="complete" if complete else "in_progress"
    dump(folder/"summary.json",summary)
    lines=[f"Fusion experiment: {summary['status']}",summary["interpretation"],"",
           "Superego minus neutral, percentage points:"]
    for r in summary["effects"]:
        lines.append(f"{r['world']:9} costs={r['cost']:7} fusion={r['fusion']:3} "
                     f"{r['direction']:6} cons={r['conservation']:3} {format_estimate(r['effect'])}")
    lines+=["","Change caused by enabling fusion (paired difference in differences):"]
    for r in summary["changes"]:
        lines.append(f"{r['world']:9} costs={r['cost']:7} {r['direction']:6} "
                     f"cons={r['conservation']:3} {format_estimate(r['change'])}")
    lines+=["","Fusion x removal of direct costs:"]
    for r in summary["cost_interactions"]:
        lines.append(f"{r['world']:9} {r['direction']:6} cons={r['conservation']:3} "
                     f"{format_estimate(r['interaction'])}")
    (folder/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def reduction_record(local_results):
    """Find a successful full suite for exactly this engine and oracle."""
    root=Path(__file__).resolve().parents[1]
    required=("psique/sim.py","psique/params.py","psique/fusion.py","psique/experiments.py",
              "tests/test_fusion.py","tests/fixtures/pre_fusion/sim.py",
              "tests/fixtures/pre_fusion/params.py")
    hashes={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in required}
    for candidate in sorted(local_results.glob("*/manifest.json"),reverse=True):
        data=json.loads(candidate.read_text(encoding="utf-8"))
        if data.get("exit_code")!=0 or any(data.get("source_sha256",{}).get(k)!=v for k,v in hashes.items()):
            continue
        output=candidate.parent/"output.txt"
        if not output.exists(): continue
        text=output.read_text(encoding="utf-8")
        if "\nOK\n" in text and "test_zero_fusion_is_the_same_engine_and_random_stream" in text:
            return dict(manifest=str(candidate),sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),source_sha256=hashes,
                        coverage="48 scenario/cost/conservation/marker/founder contexts, 25 years each; "
                                 "full agent states and RNG, plus fixed-zero-capacity and mechanics tests",
                        limitation="Regression evidence for the zero branch, not a formal proof for all possible inputs.")
    raise ValueError("Run the full unittest suite on this source before reusing pre-fusion references")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("fusion-experiment"))
    parser.add_argument("--local-results",type=Path,default=Path(__file__).resolve().parents[1]/"results/local")
    parser.add_argument("--baseline-run",default="20261130T204021Z-847367d5")
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.jobs<1: parser.error("--jobs must be positive")
    bridge=reduction_record(args.local_results)
    folder=args.output
    folder.mkdir(parents=True,exist_ok=args.resume)
    protocol=dict(version=1,worlds=WORLDS,costs=COSTS,fusion_levels=[0,1],
        init_binding=1,binding_mut_sd=0.04,defusion=1,defusion_coupled=1,fusion_escape=1,
        mastery_discharge=1,mastery_w=1,
        seeds=list(range(1000,1016)),steps=1700,culture=0,
        founder_shares=[0.1,0.9],conservation=[1,0],neutral_controls=True,
        primary="Paired change in superego-minus-neutral effect caused by fusion, for both cost regimes",
        secondary="cost-by-fusion interaction and recorded mechanisms",
        new_simulations=768,reused_legacy_simulations=768,
        engine_sha256=X.engine_signature(),legacy_engine_sha256=PRE_FUSION_ENGINE,
        zero_fusion_bridge=bridge,biological_refit=False,
        caveat="Numerical build choices are hypotheses, not fitted to superego success; "
               "new fusion demography is not independently calibrated.")
    # JSON normalizes tuple values before a potential resume comparison.
    protocol=json.loads(json.dumps(protocol))
    pp=folder/"protocol.json"
    if pp.exists():
        if json.loads(pp.read_text(encoding="utf-8"))!=protocol:
            raise ValueError("Resume source/protocol changed")
    else: dump(pp,protocol)
    documents={w:{} for w in WORLDS}
    provenance={}
    for world in WORLDS:
        for cost in COSTS:
            source=args.local_results/args.baseline_run/"source/stress-sensitivity"/f"{world}--{cost}.json"
            content=source.read_bytes(); data=json.loads(content)
            validate_document(data,make_params(world,**COSTS[cost]),legacy=True)
            target=folder/f"{world}--{cost}--off.json"
            if target.exists() and target.read_bytes()!=content:
                raise ValueError("Different existing reference copy")
            target.write_bytes(content)
            documents[world][cost]={"off":data}
            provenance[target.name]=dict(source=str(source),sha256=hashlib.sha256(content).hexdigest(),
                                        original_engine_sha256=data["engine_sha256"])
    dump(folder/"baseline-provenance.json",provenance)
    save(folder,summarize(documents))
    started=time.monotonic()
    for world in WORLDS:
        for cost in COSTS:
            p=make_params(world,fusion=1,**COSTS[cost])
            target=folder/f"{world}--{cost}--on.json"
            if target.exists() and args.resume:
                data=json.loads(target.read_text(encoding="utf-8"))
                validate_document(data,p)
            else:
                print(f"START {world}/{cost}: fusion on, 128 runs",flush=True)
                result=X.invasion(p,16,n_jobs=args.jobs)
                data=X.invasion_document(p,result,scenario=world)
                validate_document(data,p)
                dump(target,data)
                print(f"DONE {world}/{cost}: {result['elapsed']:.1f}s",flush=True)
            documents[world][cost]["on"]=data
            result=summarize(documents)
            save(folder,result)
            for d in ("invade","resist"):
                r=next(r for r in result["changes"] if
                       (r["world"],r["cost"],r["direction"],r["conservation"])==(world,cost,d,"on"))
                print(f"FUSION CHANGE {world}/{cost}, {d}, conservation on: "
                      f"{format_estimate(r['change'])}",flush=True)
    summary=summarize(documents)
    save(folder,summary,complete=True)
    dump(folder/"completion.json",dict(finished_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.monotonic()-started,new_simulations=768,reused_simulations=768,
        completed_conditions=12,
        world_extinctions=sum(r["superego_extinct"]+r["neutral_extinct"] for r in summary["effects"]),
        data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in folder.glob("*--*.json")}))
    print((folder/"summary.txt").read_text(encoding="utf-8"),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
