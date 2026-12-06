"""Rebuild the five baseline comparisons on frozen source, retaining raw data and paired contrasts."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
from uuid import uuid4

if __package__:
    from . import frozen_run
else:
    import frozen_run


def paired(left, right):
    """Difference over matching, surviving seeds; the interval is exploratory +/- 2 SE."""
    a = {r["seed"]: r["final_share"] for r in left if not r["extinct"] and r["final_share"] is not None}
    b = {r["seed"]: r["final_share"] for r in right if not r["extinct"] and r["final_share"] is not None}
    seeds = sorted(a.keys() & b.keys())
    values = [a[s] - b[s] for s in seeds]
    effect = statistics.mean(values) if values else None
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) >= 2 else None
    return {"n_pairs": len(values), "seeds": seeds, "differences": values,
            "mean": effect, "se": se,
            "two_se_interval": [effect - 2 * se, effect + 2 * se] if se is not None else None}


TAIL_METRICS = ("F_between", "F_strength", "strength", "strength_gene", "strength_culture",
                "radius", "tension_S", "tension_N", "guilt_S", "prot_out", "prot_band",
                "raids_per_band_year")


def tail_summary(runs, metric):
    """Equal-weight seed means over the last fifth; missing types are not zeros."""
    values = []
    for run in runs:
        if run["extinct"]:
            continue
        history = run["history"]
        tail = history[-max(1, int(len(history) * 0.2)):]
        observed = [r[metric] for r in tail if r.get(metric) is not None]
        if observed:
            values.append(statistics.mean(observed))
    return {"mean": statistics.mean(values) if values else None,
            "se": statistics.stdev(values) / math.sqrt(len(values)) if len(values) >= 2 else None,
            "n_seeds": len(values)}


def summarize(entries):
    datasets = {}
    contrasts = []
    culture = []
    model_signature = None
    for entry in entries:
        if entry["kind"] != "invasion":
            continue
        run_root = Path(entry["local_run"])
        provenance = json.loads((run_root / "manifest.json").read_text(encoding="utf-8"))
        signature = {k: v for k, v in provenance["source_sha256"].items() if k.startswith(("psique/", "psyche/"))}
        if model_signature is not None and signature != model_signature:
            raise ValueError("Model source changed between baseline conditions; do not combine these runs.")
        model_signature = signature
        data = json.loads((run_root / "source" / "invasion.json").read_text(encoding="utf-8"))
        cells = {(c["direction"], c["conservation"], c["kind"]): c for c in data["conditions"]}
        datasets[entry["name"]] = cells
        for direction in ("invade", "resist"):
            for conservation in ("on", "off"):
                treatment = cells[(direction, conservation, "superego")]
                neutral = cells[(direction, conservation, "neutral")]
                tr, nr = treatment["runs"], neutral["runs"]
                contrasts.append({
                    "name": entry["name"], "direction": direction, "conservation": conservation,
                    "treatment_mean": statistics.mean([r["final_share"] for r in tr if not r["extinct"]])
                                      if any(not r["extinct"] for r in tr) else None,
                    "neutral_mean": statistics.mean([r["final_share"] for r in nr if not r["extinct"]])
                                    if any(not r["extinct"] for r in nr) else None,
                    "treatment_extinct": sum(r["extinct"] for r in tr),
                    "neutral_extinct": sum(r["extinct"] for r in nr),
                    "paired": paired(tr, nr),
                    "treatment_tail": {key: tail_summary(tr, key) for key in TAIL_METRICS},
                    "neutral_tail": {key: tail_summary(nr, key) for key in TAIL_METRICS},
                    "independent_diff": treatment["summary"]["diff"],
                    "independent_z": treatment["summary"]["z"],
                })
    for world in ("bands", "bands-war"):
        if world not in datasets or world + "-culture" not in datasets:
            continue
        for direction in ("invade", "resist"):
            for conservation in ("on", "off"):
                key = (direction, conservation, "superego")
                nkey = (direction, conservation, "neutral")
                base, cultural = datasets[world], datasets[world + "-culture"]
                controls_identical = base[nkey]["runs"] == cultural[nkey]["runs"]
                culture.append({"world": world, "direction": direction, "conservation": conservation,
                                "neutral_runs_identical": controls_identical,
                                "paired": paired(cultural[key]["runs"], base[key]["runs"])})
    return {"interpretation": "Effects are culture-minus-no-culture or superego-minus-neutral among "
                             "matched surviving seeds. Intervals are exploratory +/- 2 SE, not equivalence tests. "
                             "Identical neutral controls are reused, never counted as extra independent seeds.",
            "model_sha256": model_signature,
            "baseline_contrasts": contrasts, "culture_contrasts": culture}


def save_summary(folder, summary):
    frozen_run.write_json(folder / "summary.json", summary)
    fields = ("name", "direction", "conservation", "n_pairs", "difference_pp", "se_pp",
              "lower_2se_pp", "upper_2se_pp", "treatment_extinct", "neutral_extinct")
    rows = []
    for item in summary["baseline_contrasts"]:
        estimate = item["paired"]
        interval = estimate["two_se_interval"]
        rows.append(dict(name=item["name"], direction=item["direction"], conservation=item["conservation"],
                         n_pairs=estimate["n_pairs"],
                         difference_pp=100 * estimate["mean"] if estimate["mean"] is not None else None,
                         se_pp=100 * estimate["se"] if estimate["se"] is not None else None,
                         lower_2se_pp=100 * interval[0] if interval else None,
                         upper_2se_pp=100 * interval[1] if interval else None,
                         treatment_extinct=item["treatment_extinct"], neutral_extinct=item["neutral_extinct"]))
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [summary["interpretation"], "", "Superego minus neutral (percentage points, paired +/- 2 SE):"]
    for row in rows:
        if row["difference_pp"] is None or row["se_pp"] is None:
            estimate = "insufficient matched data"
        else:
            estimate = f'{row["difference_pp"]:+.1f} +/- {2 * row["se_pp"]:.1f}'
        lines.append(f'{row["name"]:18} {row["direction"]:7} cons={row["conservation"]:3} {estimate} '
                     f'(n={row["n_pairs"]}, extinct={row["treatment_extinct"]}/{row["neutral_extinct"]})')
    lines += ["", "Culture minus no culture (percentage points, paired +/- 2 SE):"]
    for row in summary["culture_contrasts"]:
        estimate = row["paired"]
        effect = estimate["mean"]
        se = estimate["se"]
        text = f"{100 * effect:+.1f} +/- {200 * se:.1f}" if effect is not None and se is not None else "insufficient data"
        lines.append(f'{row["world"]:12} {row["direction"]:7} cons={row["conservation"]:3} {text} '
                     f'(n={estimate["n_pairs"]}, identical controls={row["neutral_runs_identical"]})')
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1700)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--summarize", type=Path, help="rebuild summary from an existing batch manifest")
    args = parser.parse_args()
    if args.summarize:
        data = json.loads(args.summarize.read_text(encoding="utf-8"))
        save_summary(args.summarize.parent, summarize(data["runs"]))
        return 0
    if min(args.seeds, args.steps, args.jobs) < 1:
        parser.error("seeds, steps and jobs must be positive")
    root = frozen_run.ROOT
    folder = root / frozen_run.RESULTS / ("baseline-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                                  + "-" + uuid4().hex[:8])
    folder.mkdir(parents=True)
    manifest = {"host": socket.gethostname(), "started_utc": datetime.now(timezone.utc).isoformat(),
                "seeds": args.seeds, "steps": args.steps, "jobs": args.jobs, "runs": []}
    path = folder / "manifest.json"
    frozen_run.write_json(path, manifest)
    runner = root / "scripts" / "frozen_run.py"
    plan = []
    for name, scenario, weight in (("core", "core", 0), ("bands", "bands", 0),
                                   ("bands-war", "bands-war", 0), ("bands-culture", "bands", 0.5),
                                   ("bands-war-culture", "bands-war", 0.5)):
        command = ["invade", "--scenario", scenario, "--set", f"culture={weight}", "--seeds", str(args.seeds),
                   "--steps", str(args.steps), "--jobs", str(args.jobs), "--json", "invasion.json"]
        plan.append((name, "invasion", command))
    for scenario in ("core", "bands", "bands-war"):
        plan.append(("demography-" + scenario, "demography",
                     ["demography", "--scenario", scenario, "--set", "init_superego=0.5",
                      "--seeds", "3", "--jobs", str(min(3, args.jobs))]))
    plan.append(("hawk-dove", "check", ["hawkdove", "--seeds", "4", "--jobs", str(args.jobs)]))
    try:
        for name, kind, arguments in plan:
            if name.endswith("-culture"):
                base = name[:-len("-culture")]
                prior = next(r for r in manifest["runs"] if r["name"] == base)
                arguments = arguments + ["--neutral-from", str(Path(prior["local_run"]) / "source" / "invasion.json")]
            print(f"START {name}: {' '.join(arguments)}", flush=True)
            command = [sys.executable, "-X", "utf8", "-B", str(runner), "run", "--"] + arguments
            log = folder / f"{name}.runner.txt"
            with log.open("w", encoding="utf-8") as output:
                result = subprocess.run(command, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"))
            matches = [s[len("Results: "):] for s in log.read_text(encoding="utf-8").splitlines()
                       if s.startswith("Results: ")]
            entry = {"name": name, "kind": kind, "command": command, "exit_code": result.returncode,
                     "local_run": matches[-1] if matches else None}
            manifest["runs"].append(entry)
            frozen_run.write_json(path, manifest)
            print(f"DONE {name}: exit={result.returncode}, local_run={entry['local_run']}", flush=True)
            if not matches or (result.returncode != 0 and not (kind == "demography" and result.returncode == 1)):
                raise RuntimeError(f"{name} failed; see {log}")
        save_summary(folder, summarize(manifest["runs"]))
        manifest["exit_code"] = 0
    except Exception:
        manifest["exit_code"] = 1
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        frozen_run.write_json(path, manifest)
    print(f"BASELINE COMPLETE: {folder}", flush=True)
    return manifest["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
