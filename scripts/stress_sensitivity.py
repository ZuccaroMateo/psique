"""Factorial sensitivity of superego selection to direct tension costs.

Biology stays calibrated. Only stress_cost and stress_fert are ablated.
Endpoints are compared with a neutral marker WITHIN each environment, then
contrasted across environments by seed. This is not a demographic recalibration.
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psique import experiments as X
from psique.params import Params, make_params
from scripts.rebuild_baseline import tail_summary

BASELINES = {
    "core": "20261130T183753Z-3777ae32",
    "bands": "20261130T184041Z-c8e17b7f",
    "bands-war": "20261130T184852Z-72f883f5",
}
PROFILES = {
    "both": dict(stress_cost=Params().stress_cost, stress_fert=Params().stress_fert),
    "mortality_only": dict(stress_cost=Params().stress_cost, stress_fert=0),
    "fertility_only": dict(stress_cost=0, stress_fert=Params().stress_fert),
    "neither": dict(stress_cost=0, stress_fert=0),
}
KEYS = [(d, c) for d in ("invade", "resist") for c in ("on", "off")]
METRICS = ("N", "tension_S", "tension_N", "guilt_S", "attacks_pa",
           "breakthrough_share", "share_punish", "strength", "aggression",
           "births_ps", "F_between", "raids_per_band_year")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cells(document):
    return {(c["direction"], c["conservation"], c["kind"]): c
            for c in document["conditions"]}


def validate(document, prm, seeds):
    if document.get("engine_sha256") != X.engine_signature():
        raise ValueError("Different simulation/experiment code")
    expected_seeds = list(range(1000, 1000 + seeds))
    if document.get("seed_values") != expected_seeds:
        raise ValueError("Different seed list")
    if document.get("parameters") != asdict(prm):
        raise ValueError("Different biological or experimental parameters")
    cs = cells(document)
    expected_keys = {(d, c, k) for d, c in KEYS for k in ("superego", "neutral")}
    if len(document["conditions"]) != 8 or set(cs) != expected_keys:
        raise ValueError("Incomplete or duplicate experiment cells")
    for (d, c, k), cell in cs.items():
        expected = asdict(replace(prm, init_superego=0.1 if d == "invade" else 0.9,
                                conservation=int(c == "on"),
                                superego_effects=int(k == "superego")))
        if cell["parameters"] != expected:
            raise ValueError(f"Different cell parameters: {(d, c, k)}")
        if sorted(r["seed"] for r in cell["runs"]) != expected_seeds:
            raise ValueError("Missing or duplicate per-seed records")
    return cs


def effect_values(treatment, neutral):
    def living(runs):
        return {r["seed"]: r["final_share"] for r in runs
                if not r["extinct"] and r["final_share"] is not None
                and math.isfinite(r["final_share"])}
    tr, nr = living(treatment), living(neutral)
    return {s: tr[s] - nr[s] for s in sorted(tr.keys() & nr.keys())}


def linear_contrast(groups, weights):
    """Match the same seeds BEFORE combining effects and calculating uncertainty."""
    matched = sorted(set.intersection(*(set(groups[k]) for k in weights)))
    values = [sum(weights[k] * groups[k][seed] for k in weights) for seed in matched]
    avg = mean(values) if values else None
    se = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return dict(n_pairs=len(values), seeds=matched, differences=values, mean=avg, se=se,
                two_se_interval=[avg - 2 * se, avg + 2 * se] if se is not None else None)


def summarize(documents):
    rows, changes, interactions = [], [], []
    for world, datasets in documents.items():
        grouped = {}
        for profile, document in datasets.items():
            for d, c in KEYS:
                cs = cells(document)
                tr, nr = cs[d, c, "superego"]["runs"], cs[d, c, "neutral"]["runs"]
                values = effect_values(tr, nr)
                grouped.setdefault((d, c), {})[profile] = values
                rows.append(dict(world=world, profile=profile, direction=d, conservation=c,
                    effect=linear_contrast({"effect": values}, {"effect": 1}),
                    superego_extinct=sum(r["extinct"] for r in tr),
                    neutral_extinct=sum(r["extinct"] for r in nr),
                    superego_tail={k: tail_summary(tr, k) for k in METRICS},
                    neutral_tail={k: tail_summary(nr, k) for k in METRICS}))
        for (d, c), groups in grouped.items():
            if "both" not in groups:
                continue
            for profile in ("mortality_only", "fertility_only", "neither"):
                if profile in groups:
                    changes.append(dict(world=world, profile=profile, direction=d, conservation=c,
                        change=linear_contrast(groups, {profile: 1, "both": -1})))
            if all(k in groups for k in PROFILES):
                interactions.append(dict(world=world, direction=d, conservation=c,
                    interaction=linear_contrast(groups, {
                        "both": 1, "mortality_only": -1, "fertility_only": -1, "neither": 1})))
    return dict(
        interpretation="Final-share effects are superego minus neutral within each environment. "
        "Changes are each ablation's effect minus the both-costs effect, matched by seed "
        "(difference in differences). The interaction is both - mortality_only - fertility_only + neither. "
        "Intervals are exploratory +/-2 SE, conditional on matched whole-world survival. "
        "Reused baseline runs add no independent seeds. Demography was not refitted or revalidated.",
        effects=rows, changes_from_both=changes, factorial_interactions=interactions)


def format_estimate(row):
    if row["mean"] is None or row["se"] is None:
        return "insufficient matched data"
    return f"{100 * row['mean']:+.1f} +/- {200 * row['se']:.1f} pp (n={row['n_pairs']})"


def save_summary(folder, summary, complete):
    summary["status"] = "complete" if complete else "in_progress"
    dump(folder / "summary.json", summary)
    lines = [f"Tension-cost sensitivity: {summary['status']}", summary["interpretation"], "",
             "Superego minus neutral:"]
    for row in summary["effects"]:
        lines.append(f"{row['world']:9} {row['profile']:15} {row['direction']:6} "
                     f"{row['conservation']:3} {format_estimate(row['effect'])}; "
                     f"extinct={row['superego_extinct']}/{row['neutral_extinct']}")
    lines += ["", "Change relative to both costs (difference in differences):"]
    for row in summary["changes_from_both"]:
        lines.append(f"{row['world']:9} {row['profile']:15} {row['direction']:6} "
                     f"{row['conservation']:3} {format_estimate(row['change'])}")
    lines += ["", "Mortality x fertility interaction:"]
    for row in summary["factorial_interactions"]:
        lines.append(f"{row['world']:9} {row['direction']:6} "
                     f"{row['conservation']:3} {format_estimate(row['interaction'])}")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("stress-sensitivity"))
    parser.add_argument("--baseline-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/local")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=args.resume)
    protocol = dict(version=1, worlds=list(BASELINES), profiles=PROFILES,
        seed_values=list(range(1000, 1016)), steps=1700, record_every=25, culture=0,
        founder_shares=[0.1, 0.9], conservation=[1, 0], marker_controls=[1, 0],
        engine_sha256=X.engine_signature(), defaults=asdict(Params()),
        primary_endpoint="final presence-gene frequency minus neutral frequency",
        primary_contrast="neither minus both under conservation on; rare and common starts",
        secondary_contrasts="individual ablations, conservation off, and factorial interaction",
        uncertainty="exploratory +/-2 SE over paired per-seed contrasts; no equivalence claims",
        exclusion="whole-world extinction; counts reported separately; no imputation",
        recalibration=False, new_simulations=1152, reused_simulations=384)
    protocol_file = folder / "protocol.json"
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Resume protocol or source does not match")
    else:
        dump(protocol_file, protocol)
    documents, provenance = {}, {}
    # Check all old references BEFORE launching any new simulations.
    for world, run in BASELINES.items():
        source = args.baseline_root / run / "source/invasion.json"
        content = source.read_bytes()
        data = json.loads(content)
        validate(data, make_params(world), 16)
        target = folder / f"{world}--both.json"
        if target.exists() and target.read_bytes() != content:
            raise ValueError("Existing baseline copy differs")
        target.write_bytes(content)
        documents[world] = {"both": data}
        provenance[world] = dict(path=str(source), sha256=hashlib.sha256(content).hexdigest(),
                                 reused_runs=128)
    dump(folder / "baseline-provenance.json", provenance)
    save_summary(folder, summarize(documents), complete=False)
    started = time.monotonic()
    for world in BASELINES:
        for profile in ("mortality_only", "fertility_only", "neither"):
            prm = make_params(world, **PROFILES[profile])
            destination = folder / f"{world}--{profile}.json"
            if destination.exists() and args.resume:
                data = json.loads(destination.read_text(encoding="utf-8"))
                validate(data, prm, 16)
                print(f"REUSED COMPLETED {world}/{profile}", flush=True)
            else:
                print(f"START {world}/{profile}: 128 simulations", flush=True)
                res = X.invasion(prm, seeds=16, n_jobs=args.jobs)
                data = X.invasion_document(prm, res, scenario=world)
                validate(data, prm, 16)
                dump(destination, data)
                print(f"DONE {world}/{profile}: {res['elapsed']:.1f}s", flush=True)
            documents[world][profile] = data
            save_summary(folder, summarize(documents), complete=False)
            for d in ("invade", "resist"):
                row = next(r for r in summarize(documents)["effects"]
                           if (r["world"], r["profile"], r["direction"], r["conservation"]) ==
                           (world, profile, d, "on"))
                print(f"RESULT {world}/{profile}, {d}, conservation on: "
                      f"{format_estimate(row['effect'])}", flush=True)
    summary = summarize(documents)
    save_summary(folder, summary, complete=True)
    dump(folder / "completion.json", dict(
        finished_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.monotonic() - started,
        new_simulations=1152, reused_simulations=384,
        completed_conditions=sum(len(v) for v in documents.values()),
        all_world_extinctions=sum(r["superego_extinct"] + r["neutral_extinct"]
                                 for r in summary["effects"]),
        data_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(folder.glob("*--*.json"))}))
    print((folder / "summary.txt").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
