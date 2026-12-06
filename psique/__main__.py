"""Command line: python3 -m psique <command> [options]

Commands
  run       one band (or several seeds of it), with a readable report
  invade    the core invasion test: superego vs id+ego, conservation on and off
  hawkdove  the external check: the Hawk-Dove equilibrium V/C
  view      record one band and write an animated page (band_replay.html)
  demography  the band's life table against hunter-gatherer benchmarks
  toy       toy 1's analytic result for any parameters
  toy3      toy 3: other bands, outsiders as an outlet, selection between bands
  check     the reduction checks (add --fast to skip the slow Hawk-Dove test)
  params    every parameter, its default and what it means
"""
import argparse
import csv
import math
import sys
from dataclasses import asdict, fields, replace

from . import console as C
from . import experiments as X
from . import toy
from .params import Params, SCENARIOS, coerce, describe, make_params
from .sim import Simulation


# ------------------------------------------------------------------ helpers

def parse_sets(pairs):
    out = {}
    for item in pairs or []:
        for part in item.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise ValueError(f"'--set {part}' needs the form name=value")
            k, v = part.split("=", 1)
            out[k.strip()] = coerce(k.strip(), v.strip())
    return out


def changed_from_defaults(prm):
    base = Params()
    return {f.name: getattr(prm, f.name) for f in fields(Params)
            if getattr(prm, f.name) != getattr(base, f.name)}


def fmt_params(d):
    return ", ".join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v}" for k, v in d.items())


def generations(steps):
    return max(1, round(steps / 28))


def pct(x):
    return C.num(x, pct=True)


# ---------------------------------------------------------------------- run

TRAITS = (                      # label, key, fixed 0-1 scale for the curve
    ("Superego share (all ages)", "freq_se", True),
    ("Superego strength¹", "strength", True),
    ("  …its cultural part¹", "strength_culture", True),
    ("Protection radius¹", "radius", True),
    ("Aggression", "aggression", False),
    ("Libido", "libido", False),
    ("Hunger", "hunger", False),
    ("Ego strength", "ego", True),
)


def cmd_run(args):
    prm = make_params(args.scenario, **parse_sets(args.set))
    if args.steps:
        prm = replace(prm, steps=args.steps)
    if args.superego is not None:
        prm = replace(prm, init_superego=args.superego)
    mode = "contest" if args.scenario == "hawk-dove" else "core"
    seeds = list(range(args.seed, args.seed + args.seeds))
    jobs = [(prm, s, mode, "run") for s in seeds]
    runs, elapsed = X.run_jobs(jobs, args.jobs, label=f"simulating {len(jobs)} run{'s' * (len(jobs) > 1)}")
    hists = runs["run"]
    if args.csv:
        write_csv(args.csv, hists, seeds)

    many = len(hists) > 1
    sub = (f"scenario '{args.scenario}' · {'seeds ' + str(seeds[0]) + '–' + str(seeds[-1]) if many else 'seed ' + str(seeds[0])}"
           f" · {prm.steps} steps (≈ {generations(prm.steps)} generations) · food for {prm.K:g} · {elapsed:.1f}s")
    C.title("psique · minimal core" + (f" · {len(hists)} runs" if many else ""), sub)
    ch = changed_from_defaults(prm)
    if ch:
        C.say("Changed from the defaults: " + fmt_params(ch))
    if many:
        C.note("Values are means ± standard deviation across runs; curves show the mean run.")

    if mode == "contest":
        render_contest(prm, hists)
        return 0

    def series(key):
        if not many:
            return [r[key] for r in hists[0]]
        n = min(len(h) for h in hists)
        return [C.mean([h[i][key] for h in hists]) for i in range(n)]

    def at_end(key, nd=2):
        vals = [h[-1][key] for h in hists]
        return C.mean_sd(vals, nd) if many else C.num(vals[0], nd)

    def at_tail(key, as_pct=False):
        vals = [X.tail(h, key) for h in hists]
        if many:
            return C.mean_sd(vals, pct=as_pct)
        return pct(vals[0]) if as_pct else C.num(vals[0])

    extinct = sum(1 for h in hists if h[-1]["N"] == 0)
    C.section("Population")
    rows = [
        ["Band size", C.num(hists[0][0]["N"], 0), at_end("N", 0), C.spark(series("N"))],
        ["Households", "", at_end("households", 0), C.spark(series("households")[1:])],
        ["Births per step", "", at_tail("births_ps"), C.spark(series("births_ps")[1:])],
        ["Child deaths per step", "", at_tail("child_deaths_ps"), C.spark(series("child_deaths_ps")[1:])],
    ]
    C.table(["", "Start", "End", "Over the run"], rows, ["<", ">", ">", "<"])
    deaths = {"age": 0, "hunger": 0, "injury": 0, "stress": 0}
    for h in hists:
        for r in h:
            for k, v in r["deaths"].items():
                deaths[k] += v
    total = sum(deaths.values())
    if total:
        print()
        names = {"age": "illness and age", "hunger": "hunger", "injury": "injury", "stress": "tension"}
        C.say("Causes of death:  " + "   ".join(f"{names[k]} {pct(v / total)}" for k, v in deaths.items()))
    if extinct:
        C.say(C.st(f"The band died out in {extinct} of {len(hists)} runs.", "red", "bold"))

    C.section("Inherited psyche  (start → end)")
    rows = []
    for label, key, fixed in TRAITS:
        s = series(key)
        lo, hi = (0.0, 1.0) if fixed else (None, None)
        if not fixed:
            clean = [x for x in s if not C.isnan(x)]
            scale = f"{min(clean):.2f}–{max(clean):.2f}" if clean else ""
        else:
            scale = "0–1"
        rows.append([label, C.num(hists[0][0][key]), at_end(key), C.spark(s, lo=lo, hi=hi), C.st(scale, "dim")])
    C.table(["Trait", "Start", "End", "Over the run", "Curve scale"], rows, ["<", ">", ">", "<", "<"])
    C.note("¹ among agents that carry the superego-presence gene.", indent=4)

    C.section("Aggression  (last fifth of the run)")
    kv = [
        ("Attacks per adult per step", at_tail("attacks_pa"), None),
        ("…aimed at the attacker's own household", at_tail("share_household", True), "share_household"),
        ("…aimed at children", at_tail("share_child", True), "share_child"),
        ("…on legitimate targets (retaliation, punishment)", at_tail("share_punish", True), "share_punish"),
        ("…that were breakthroughs of dammed pressure", at_tail("breakthrough_share", True), "breakthrough_share"),
        ("Vetoed attack impulses per adult per step", at_tail("vetoes_pa"), None),
    ]
    width = max(C.vlen(k) for k, _, _ in kv)
    for label, val, key in kv:
        b = C.bar(C.mean([X.tail(h, key) for h in hists]), 20) if key else ""
        print("  " + C.pad(label, width) + "  " + C.pad(val, 12, ">") + "  " + b)

    if "raids_ps" in hists[0][-1]:
        C.section(f"Between bands  ({prm.n_bands} territories · last fifth of the run)")
        kv = [
            ("Bands alive at the end", at_end("bands", 0), None),
            ("Raids per year (all bands)", at_tail("raids_ps"), None),
            ("Share of raiders who carry the superego", at_tail("raiders_S_share", True), "raiders_S_share"),
            ("Share of attacks aimed at outsiders", at_tail("share_out", True), "share_out"),
            ("Superego protection of outsiders¹", at_tail("prot_out", True), "prot_out"),
            ("Superego protection of band-mates¹", at_tail("prot_band", True), "prot_band"),
            ("Between-band share of variation F", at_tail("F_between"), None),
            ("…of superego strength among carriers", at_tail("F_strength"), None),
            ("Migrants per year", at_tail("migrants_ps"), None),
        ]
        width = max(C.vlen(k) for k, _, _ in kv)
        for label, val, key in kv:
            b = C.bar(C.mean([X.tail(h, key) for h in hists]), 20) if key else ""
            print("  " + C.pad(label, width) + "  " + C.pad(val, 12, ">") + "  " + b)
        splits = sum(r.get("fissions", 0) for h in hists for r in h)
        ends = sum(r.get("extinctions", 0) for h in hists for r in h)
        print()
        C.say(f"Over the run{'s' if many else ''}: {ends} band{'s' if ends != 1 else ''} died out and {splits} split into an empty territory.")
        C.note("F near 0 means bands are genetically alike; near 1, completely different. Raiders are drawn from "
               "adults whose dammed aggression isn't forbidden against outsiders. ¹ among superego carriers.")

    C.section("Discontent  (undischarged tension per adult, last fifth of the run)")
    ts = C.mean([X.tail(h, "tension_S") for h in hists])
    tn = C.mean([X.tail(h, "tension_N") for h in hists])
    top = max([x for x in (ts, tn) if not C.isnan(x)] + [1e-9])
    for label, key, v in (("Superego agents", "tension_S", ts), ("Id+ego agents", "tension_N", tn)):
        print("  " + C.pad(label, 18) + C.pad(at_tail(key), 12, ">") + "  " + C.bar(v / top if not C.isnan(v) else v, 24, "magenta"))
    print("  " + C.pad("Guilt (superego)", 18) + C.pad(at_tail("guilt_S"), 12, ">"))
    C.note("Tension is libido + aggression + guilt still waiting for discharge at the end of a step. "
           "It costs survival and fertility, but selection only counts children. '—' means no agent of that type is left.")
    print()
    return 0


def render_contest(prm, hists):
    C.section("Hawk-Dove contest")
    ser = [C.mean(col) for col in zip(*[[r["attack_prob"] for r in h] for h in hists])]
    target = prm.hd_V / prm.hd_C
    end = C.mean([X.tail(h, "attack_prob") for h in hists])
    C.table(["", "Value"], [
        ["Expected attack probability V/C", C.num(target)],
        ["Simulated (last fifth)", C.num(end)],
        ["Over the run", C.spark(ser)],
    ], ["<", ">"])
    print()


def write_csv(path, hists, seeds):
    keys = [k for k in hists[0][0] if k not in ("deaths", "window")]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed"] + keys + ["deaths_age", "deaths_hunger", "deaths_injury", "deaths_stress"])
        for seed, h in zip(seeds, hists):
            for r in h:
                d = r.get("deaths", {})
                w.writerow([seed] + [r[k] for k in keys] + [d.get("age", 0), d.get("hunger", 0),
                                                            d.get("injury", 0), d.get("stress", 0)])
    print(C.st(f"  wrote {path}", "dim"))


# ------------------------------------------------------------------- invade

def cmd_invade(args):
    prm = make_params(args.scenario, **parse_sets(args.set))
    if args.steps:
        prm = replace(prm, steps=args.steps)
    res = X.invasion(prm, args.seeds, args.jobs, neutral_from=args.neutral_from)
    if args.json:
        X.write_invasion_json(args.json, prm, res, args.scenario)
        C.say(f"Wrote seed-labelled data to {args.json}")
    n = args.seeds
    C.title("Invasion test · superego vs id+ego",
            f"{n} seeds per condition · {prm.steps} steps (≈ {generations(prm.steps)} generations) · "
            f"food for {prm.K:g} · veto weight {prm.veto:g} · {res['elapsed']:.0f}s")
    ch = {k: v for k, v in changed_from_defaults(prm).items() if k not in ("init_superego",)}
    if ch:
        C.say("Changed from the defaults: " + fmt_params(ch))
    C.note("Every condition is paired with a neutral marker: the same presence gene with no effect. "
           "The marker shows what chance (drift) alone does in a band this size, so the superego is "
           "judged against it, not against its starting share. Bands that died out are counted apart.")

    rows_all = res["rows"]
    for dname, p0 in res["directions"]:
        head = ("Can a rare superego spread?" if dname == "invade" else "Can a common superego hold?")
        C.section(f"{head}  (starts in {pct(p0)} of the band)")
        rows = []
        for cons in ("on", "off"):
            for kind in ("superego", "neutral"):
                r = rows_all[(dname, cons, kind)]
                label = "Superego" if kind == "superego" else C.st("Neutral marker", "dim")
                vs = ""
                if kind == "superego":
                    vs = signed_points(r["diff"], r["z"])
                alive = r["runs"] - r["extinct"]
                died = C.st(str(r["extinct"]), "yellow") if r["extinct"] else "0"
                rows.append([f"conservation {cons}" if kind == "superego" else "", label,
                             C.mean_sd(r["final"], pct=True), f"{r['rose']}/{alive}", str(r["won"]),
                             str(r["lost"]), died, vs])
        C.table(["", "Gene", "Final share", "Rose", "Took over", "Lost", "Band died", "Against drift"], rows,
                ["<", "<", ">", ">", ">", ">", ">", ">"])
        print()
        for cons in ("on", "off"):
            a, b = rows_all[(dname, cons, "superego")], rows_all[(dname, cons, "neutral")]
            w = X.strength_word(a["z"])
            if w == "clear":
                verb = ("spreads further than drift alone" if a["diff"] > 0 else "does worse than drift alone") \
                    if dname == "invade" else ("holds better than drift alone" if a["diff"] > 0 else "is pushed back harder than drift alone")
            elif w == "weak":
                verb = "leans " + ("ahead of" if a["diff"] > 0 else "behind") + " drift, but not clearly"
            else:
                verb = "can't be told apart from drift"
            C.say(f"Conservation {cons}: the superego ends at {pct(C.mean(a['final']))} against "
                  f"{pct(C.mean(b['final']))} for the neutral marker, so it {verb} "
                  f"({abs(a['z']):.1f} standard errors).", bullet="•")

    C.section("Rare vs. common: selection per generation")
    C.say("Point gains can't be compared between a 10% and a 90% start (from 90% there are only 10 points left "
          "to gain). This uses the standard selection coefficient instead: the change in share over the first "
          f"{X.EARLY_STEPS} steps (≈ {X.EARLY_STEPS // X.GEN_STEPS} generations), divided by p·(1−p). "
          "Positive means favoured, against the neutral marker.")
    print()
    rows = []
    for cons in ("on", "off"):
        rare = rows_all[("invade", cons, "superego")]
        common = rows_all[("resist", cons, "superego")]
        fd = common["sel_diff"] - rare["sel_diff"]
        rows.append([f"conservation {cons}", sel_text(rare["sel_diff"], rare["sel_z"]),
                     sel_text(common["sel_diff"], common["sel_z"]), C.st(C.num(fd, 3, sign=True), "bold")])
    C.table(["", "When rare (10%)", "When common (90%)", "Common − rare"], rows)
    C.note("Selection coefficients per generation, superego minus neutral marker, with the strength of the evidence. "
           "'Common − rare' above 0 means positive frequency dependence: the superego gains more once it's common.")

    C.section("What toy 1 predicts")
    ref = X.toy_reference(res.get("e_band"))
    kin = res.get("kin_share", float("nan"))
    C.say(f"In this band {pct(kin)} of attacks hit the attacker's own household, so kin, who share the gene "
          f"about half the time, take most of the harm. In toy 1's terms that's an assortment of e ≈ "
          f"{res['e_band']:.2f}, far above the worked example's 0.05.")
    print()
    rows = []
    for label, r in ref.items():
        for chi in (1, 0):
            q = r[chi]
            rows.append([f"{label} (e = {r['e']:.2f})" if chi == 1 else "", f"conservation {'on' if chi else 'off'}",
                         favour(q["rare"]), favour(q["common"]), C.st(f"{q['common'] - q['rare']:+.3f}", "bold")])
    C.table(["Toy 1", "", "When rare", "When common", "Common − rare"], rows, ["<", "<", "<", "<", ">"])
    C.note("Toy 1's signature is that conservation adds positive frequency dependence (self-financing "
           "punishment once the superego is common). Its parameters aren't fitted to the simulation, so compare "
           "directions, not sizes.")

    C.section("Life in the band  (last fifth of each surviving run, mean over seeds)")
    rows = []
    for dname, p0 in res["directions"]:
        for cons in ("on", "off"):
            for kind in ("superego", "neutral"):
                r = rows_all[(dname, cons, kind)]
                rows.append([f"{pct(p0)} start · cons. {cons} · {'superego' if kind == 'superego' else 'neutral'}",
                             C.num(C.mean(r["N"]), 0), C.num(C.mean(r["attacks"])),
                             pct(C.mean(r["household"])), pct(C.mean(r["punish"])),
                             C.num(C.mean(r["tension_S"])), C.num(C.mean(r["tension_N"])),
                             C.num(C.mean(r["guilt"]))])
    C.table(["Condition", "Band", "Attacks", "On kin", "On legit.", "Tension S", "Tension id+ego", "Guilt"], rows)
    if any(r.get("raids") for r in rows_all.values()):
        print()
        rows = []
        for dname, p0 in res["directions"]:
            for cons in ("on", "off"):
                for kind in ("superego", "neutral"):
                    r = rows_all[(dname, cons, kind)]
                    rows.append([f"{pct(p0)} start · cons. {cons} · {'superego' if kind == 'superego' else 'neutral'}",
                                 C.num(C.mean(r["raids"])), pct(C.mean(r["raiders_S"])), pct(C.mean(r["share_out"])),
                                 pct(C.mean(r["prot_out"])), C.num(C.mean(r["F"])), C.num(C.mean(r["bands"]), 1)])
        C.table(["Between bands", "Raids/band/yr", "Raiders S", "On outsiders", "Protects outsiders", "F", "Bands"], rows)
    C.note("Raids/band/yr: raids launched per occupied-band year. "
           "Attacks: per adult per step. On kin: share aimed at the attacker's own household. "
           "On legit.: share aimed at legitimate targets (retaliation and punishment). Tension S: superego agents. "
           "In neutral conditions the 'S' agents only carry the marker, so their tension matches the others'. "
           "The two neutral rows for each conservation setting are the same bands, because the marker changes nothing.")
    C.section("How to read this")
    C.say("'Against drift' is the superego's final share minus the neutral marker's, in percentage points. "
          "It's 'clear' when the gap is at least 2 standard errors, 'weak' between 1 and 2, 'none' below 1.", bullet="•")
    C.say("These are results of the minimal core. The basis rule applies: no conclusion about the superego "
          "is final until its rivals, drive fusion and the Westermarck aversion, are switched on.", bullet="•")
    print()
    return 0


def signed_points(diff, z):
    if C.isnan(diff):
        return C.st("—", "dim")
    w = X.strength_word(z)
    color = ("green" if diff > 0 else "red") if w == "clear" else ("yellow" if w == "weak" else "dim")
    return C.st(f"{100 * diff:+.0f} pts ({w})", color)


def sel_text(s, z):
    if C.isnan(s):
        return C.st("—", "dim")
    w = X.strength_word(z)
    color = ("green" if s > 0 else "red") if w == "clear" else ("yellow" if w == "weak" else "dim")
    return C.st(f"{s:+.3f} ({w})", color)


def favour(v):
    return C.st("favoured", "green") if v > 0 else C.st("disfavoured", "red")


# --------------------------------------------------------------------- view

def cmd_view(args):
    import time
    from pathlib import Path
    from .record import record_run, write_split, write_standalone
    prm = make_params(args.scenario, **parse_sets(args.set))
    if args.steps:
        prm = replace(prm, steps=args.steps)
    if args.superego is not None:
        prm = replace(prm, init_superego=args.superego)
    changed = changed_from_defaults(prm)
    C.title("Band replay", f"recording seed {args.seed} for {prm.steps} steps"
            + (f" · {fmt_params(changed)}" if changed else ""))
    t0 = time.time()
    records = record_run(prm, args.seed, args.scenario, changed)
    steps = sum(1 for r in records if r["kind"] == "step") - 1
    if args.split:
        page, data = write_split(records, args.split)
        size = data.stat().st_size
        C.say(f"Wrote {page} and {data.name} ({size / 1e6:.1f} MB) in {time.time() - t0:.0f}s.")
        C.note("The page loads run.json from its own folder, so serve the folder (or publish it); "
               "a browser won't let a file opened from disk load a neighbouring file.")
    else:
        path = write_standalone(records, args.out)
        size = path.stat().st_size
        C.say(f"Recorded {steps} years and wrote {C.st(str(path), 'bold')} ({size / 1e6:.1f} MB) in {time.time() - t0:.0f}s.")
        C.say("Open it in a browser:  " + Path(path).resolve().as_uri())
    print()
    return 0


# --------------------------------------------------------------- demography

def cmd_demography(args):
    prm = make_params(args.scenario, **parse_sets(args.set))
    if args.steps:
        prm = replace(prm, steps=args.steps)
    res = X.demography_many(prm, args.seeds, args.jobs)
    C.title("Demography · the band against hunter-gatherers",
            f"{args.seeds} runs of {prm.steps} years · cohorts born after year 300 · benchmarks from Gurven & Kaplan (2007)")
    ch = changed_from_defaults(prm)
    if ch:
        C.say("Changed from the defaults: " + fmt_params(ch))
    rows = [["Population" + (f" ({prm.n_bands} bands)" if prm.n_bands > 1 else ""), C.num(C.mean([r["N"] for r in res]), 0), "", ""]]
    ok_all = True
    for key, label, unit, (lo, hi), txt in X.BENCHMARKS:
        v = C.mean([r.get(key, float("nan")) for r in res])
        ok = lo <= v <= hi
        ok_all &= ok
        shown = pct(v) if unit == "share" else C.num(v, 1)
        rng = f"{pct(lo)}–{pct(hi)}" if unit == "share" else f"{lo:g}–{hi:g}"
        rows.append([label, shown, f"{rng}  ({txt})", C.st("in range", "green") if ok else C.st("outside", "red")])
    C.table(["Measure", "Band", "Hunter-gatherers", ""], rows, ["<", ">", "<", "<"])
    causes = {}
    for r in res:
        for k, v in r.get("causes", {}).items():
            causes[k] = causes.get(k, 0) + v / len(res)
    print()
    C.say("Causes of death:  " + "   ".join(f"{k} {pct(v)}" for k, v in causes.items()))
    C.note("The model has no infectious disease, which kills most foragers. Hunger is what holds the band "
           "at its size, so it takes much of that share; 'illness and age' is the baseline hazard standing in for the rest.")
    print()
    return 0 if ok_all else 1


# ----------------------------------------------------------------- hawkdove

def render_hawk_dove(res):
    rows = []
    for r in res["rows"]:
        rows.append([f"{r['V']:g}", f"{r['C']:g}", C.num(r["target"]), f"{r['mean']:.3f} ± {r['sd']:.3f}",
                     f"{r['mean'] - r['target']:+.3f}", C.spark(r["series"], 24), C.verdict_mark(r["ok"])])
    C.table(["V", "C", "Expected V/C", "Simulated", "Gap", "Mean attack probability", "Result"], rows,
            [">", ">", ">", ">", ">", "<", "<"])
    C.note(f"Passes when the simulated attack probability, averaged over the last fifth of {res['seeds']} runs "
           f"of {res['steps']} steps, is within {X.HD_TOLERANCE} of V/C. Targets are kept away from 0 and 1, "
           "where mutations that can't go past the edge would bias a continuous trait.")
    return all(r["ok"] for r in res["rows"])


def cmd_hawkdove(args):
    res = X.hawk_dove(args.seeds, args.jobs, args.steps)
    C.title("Hawk-Dove test · external check",
            f"aggression strength acts as the probability of attacking over food worth V; losing a fight costs C · {res['elapsed']:.0f}s")
    C.say("The only check against a result from outside the project: selection should drive the attack "
          "probability to the textbook equilibrium V/C. It tests births, deaths, inheritance, mutation and selection.")
    print()
    ok = render_hawk_dove(res)
    print()
    return 0 if ok else 1


# ---------------------------------------------------------------------- toy

def cmd_toy(args):
    names = {f.name for f in fields(toy.ToyParams)}
    q = toy.ToyParams()
    for item in args.set or []:
        for part in item.split(","):
            if not part.strip():
                continue
            k, v = part.split("=", 1)
            k = k.strip()
            if k not in names:
                raise ValueError(f"unknown toy parameter '{k}'. Toy parameters: {', '.join(sorted(names))}")
            setattr(q, k, int(float(v)) if k == "chi" else float(v))
    C.title("Toy 1 · when does a Freudian superego pay?", "the closed-form result of TOY_MODEL.md")
    C.say("dW = s·a·[ c·(e + π) − γ·(1 − s) − χ·δ·(1 − φ) ]")
    C.note("harm spared to its own kind + punishment escaped − guilt for remaining deeds − cost of dammed energy")
    print()
    C.say("Parameters: " + ", ".join(f"{k} = {getattr(q, k):g}" for k in ("s", "a", "c", "e", "gamma", "delta", "h")))
    for chi in (1, 0):
        qq = replace(q, chi=chi)
        C.section(f"Conservation {'on' if chi else 'off'}")
        ps = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        vals = [toy.delta_w(p, qq) for p in ps]
        top = max(abs(v) for v in vals) or 1.0
        rows = []
        for p, v in zip(ps, vals):
            color = "green" if v > 0 else "red"
            rows.append([pct(p), C.st(f"{v:+.3f}", color), C.bar(abs(v) / top, 20, color)])
        C.table(["Superego share p", "Advantage dW", ""], rows, [">", ">", "<"])
        print()
        C.say(toy.verdict(qq)["text"].capitalize() + ".", bullet="→")
    print()
    return 0


# --------------------------------------------------------------------- toy3

def cmd_toy3(args):
    names = {f.name for f in fields(toy.Toy3Params)} - {"chi", "F"}
    base = {"e": 0.3, "delta": 3.0}
    scen = {"omega": 0.3, "b": 0.3, "rho": 1.0}
    for item in args.set or []:
        for part in item.split(","):
            if not part.strip():
                continue
            k, v = part.split("=", 1)
            k = k.strip()
            if k not in names:
                raise ValueError(f"unknown toy 3 parameter '{k}'. Choose from: {', '.join(sorted(names))}")
            (scen if k in scen else base)[k] = float(v)
    F = toy.island_F(args.n, args.m)
    C.title("Toy 3 · can other bands change the result?",
            "toy 1 inside each band, plus outsiders as an outlet and selection between bands (TOY_MODEL.md)")
    C.say(f"Band parameters: {fmt_params(base)} (others as in toy 1). Outsiders: outlet ω = {scen['omega']:g}, "
          f"booty b = {scen['b']:g}, retaliation ρ = {scen['rho']:g}. Between bands: band size {args.n}, "
          f"{100 * args.m:g}% migrants per generation, so F = {F:.3f}.")
    cases = [
        ("One band, no outsiders (toy 1)", {}),
        ("Outsiders as an outlet", {"omega": scen["omega"]}),
        ("Outlet, booty and retaliation", scen),
        ("Between-band selection only", {"F": F}),
        ("Outlet, booty, retaliation and between-band selection", dict(scen, F=F)),
    ]
    for chi in (1, 0):
        C.section(f"Conservation {'on' if chi else 'off'}")
        rows = []
        for label, over in cases:
            q = toy.Toy3Params(chi=chi, **base, **over)
            v = toy.verdict3(q)
            color = "green" if v["invades"] and v["resists"] else ("red" if not v["invades"] and not v["resists"] else "yellow")
            rows.append([label, f"{v['rare']:+.3f}", f"{v['common']:+.3f}", C.st(v["text"], color)])
        C.table(["", "When rare", "When common", "Outcome"], rows, ["<", ">", ">", "<"])
        q = toy.Toy3Params(chi=chi, **base)
        bm = [toy.band_mean3(p, q) for p in (0.1, 0.5, 0.9)]
        print()
        C.say(f"Band fitness as the superego spreads (one band, no outlet): p = 0.1 → {bm[0]:+.2f}, "
              f"0.5 → {bm[1]:+.2f}, 0.9 → {bm[2]:+.2f}.")
    print()
    C.note("Columns are the direction of selection (positive favours the superego). Under conservation, a band "
           "with more superego agents is worse off as a band unless it can export its blocked aggression, so "
           "between-band selection helps only together with a large enough outlet.")
    print()
    return 0


# -------------------------------------------------------------------- check

def cmd_check(args):
    C.title("Reduction checks", "each switch at its special case must give the simpler model exactly")
    passed = 0
    for name, fn in X.CHECKS:
        ok, detail = fn()
        passed += ok
        print("  " + C.verdict_mark(ok) + "  " + C.st(name, "bold"))
        C.note(detail, indent=12)
    total = len(X.CHECKS)
    if not args.fast:
        C.section("Hawk-Dove test (external check)")
        res = X.hawk_dove(args.seeds, args.jobs)
        ok = render_hawk_dove(res)
        passed += ok
        total += 1
    print()
    color = "green" if passed == total else "red"
    C.say(C.st(f"{passed} of {total} checks passed.", color, "bold") +
          ("" if not args.fast else C.st("  (Hawk-Dove skipped with --fast)", "dim")))
    print()
    return 0 if passed == total else 1


# ------------------------------------------------------------------- params

def cmd_params(args):
    C.title("Parameters", "set any of them with --set name=value (several: --set a=1 --set b=2, or a=1,b=2)")
    group = None
    rows = []
    for g, name, default, help in describe():
        if args.group and args.group.lower() not in g.lower():
            continue
        if g != group:
            if rows:
                C.table(["Name", "Default", "Meaning"], rows, ["<", ">", "<"])
                rows = []
            C.section(g)
            group = g
        lines = C.wrap(help, 44)
        rows.append([name, f"{default:g}" if isinstance(default, float) else str(default), lines[0]])
        for extra in lines[1:]:
            rows.append(["", "", extra])
    if rows:
        C.table(["Name", "Default", "Meaning"], rows, ["<", ">", "<"])
    C.section("Scenarios")
    for name, (over, text) in SCENARIOS.items():
        C.say(f"{C.st(name, 'bold')}: {text}" + (f"  ({fmt_params(over)})" if over else ""), bullet="•")
    print()
    return 0


# --------------------------------------------------------------------- main

def build_parser():
    ap = argparse.ArgumentParser(prog="python3 -m psique", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="colored output")
    sub = ap.add_subparsers(dest="cmd")

    def common(p, seeds_default):
        p.add_argument("--set", action="append", metavar="NAME=VALUE", help="override a parameter (repeatable)")
        p.add_argument("--seeds", type=int, default=seeds_default, help=f"number of seeds (default {seeds_default})")
        p.add_argument("--steps", type=int, help="steps per run (overrides the scenario)")
        p.add_argument("--jobs", type=int, help="parallel processes (default: all cores)")

    p = sub.add_parser("run", help="simulate one band and report")
    common(p, 1)
    p.add_argument("--scenario", default="core", choices=list(SCENARIOS))
    p.add_argument("--seed", type=int, default=1, help="first random seed")
    p.add_argument("--superego", type=float, help="share of founders with the superego gene (shortcut for init_superego)")
    p.add_argument("--csv", help="write the recorded series to this CSV file")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("invade", help="invasion test in both directions, conservation on and off")
    common(p, 16)
    p.add_argument("--json", metavar="PATH", help="save parameters, seed-labelled histories and summaries as JSON")
    p.add_argument("--neutral-from", metavar="PATH", help="reuse identical seed-labelled neutral controls from matching JSON")
    p.add_argument("--scenario", default="core", choices=[s for s in SCENARIOS if s != "hawk-dove"])
    p.set_defaults(fn=cmd_invade)

    p = sub.add_parser("view", help="record one band and write an animated page to open in a browser")
    p.add_argument("--set", action="append", metavar="NAME=VALUE", help="override a parameter (repeatable)")
    p.add_argument("--steps", type=int, help="years to record (default 1500)")
    p.add_argument("--seed", type=int, default=1, help="random seed")
    p.add_argument("--superego", type=float, help="share of founders with the superego gene")
    p.add_argument("--scenario", default="core", choices=[x for x in SCENARIOS if x != "hawk-dove"])
    p.add_argument("--out", default="band_replay.html", help="file to write (default band_replay.html)")
    p.add_argument("--split", metavar="FOLDER", help="write index.html and run.json into FOLDER instead")
    p.set_defaults(fn=cmd_view)

    p = sub.add_parser("demography", help="life table of the band against hunter-gatherer benchmarks")
    common(p, 3)
    p.add_argument("--scenario", default="core", choices=[x for x in SCENARIOS if x != "hawk-dove"])
    p.set_defaults(fn=cmd_demography)

    p = sub.add_parser("hawkdove", help="the Hawk-Dove external check")
    common(p, 4)
    p.set_defaults(fn=cmd_hawkdove)

    p = sub.add_parser("toy", help="toy 1's analytic result")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="toy parameter: s, a, c, e, gamma, delta, h")
    p.set_defaults(fn=cmd_toy)

    p = sub.add_parser("toy3", help="toy 3: other bands, outsiders as an outlet, selection between bands")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="toy parameter: s, a, c, e, gamma, delta, h, omega, b, rho")
    p.add_argument("--n", type=int, default=30, help="band size for F (default 30)")
    p.add_argument("--m", type=float, default=0.05, help="migrants per generation for F (default 0.05)")
    p.set_defaults(fn=cmd_toy3)

    p = sub.add_parser("check", help="run the reduction checks")
    p.add_argument("--fast", action="store_true", help="skip the slow Hawk-Dove test")
    p.add_argument("--seeds", type=int, default=4, help="seeds for the Hawk-Dove test")
    p.add_argument("--jobs", type=int)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("params", help="list the parameters")
    p.add_argument("--group", help="only groups whose name contains this text")
    p.set_defaults(fn=cmd_params)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    C.set_color(args.color)
    if not getattr(args, "fn", None):
        C.title("psique · an evolutionary simulation of the Freudian psyche",
                "the minimal core of MODEL_BASIS.md")
        rows = [["run", "one band (add --seeds 8 for several), with a readable report"],
                ["invade", "the core question: can a superego invade, and hold, against id+ego agents?"],
                ["hawkdove", "external check: selection reaches the Hawk-Dove equilibrium V/C"],
                ["view", "record a band and write an animated page to open in a browser"],
                ["demography", "the band's life table against hunter-gatherer benchmarks"],
                ["toy", "toy 1's analytic prediction"],
                ["toy3", "toy 3: can other bands change the result?"],
                ["check", "reduction checks (--fast skips Hawk-Dove)"],
                ["params", "every parameter with its meaning"]]
        C.table(["Command", "What it does"], rows, ["<", "<"])
        print()
        C.say("Example:  python3 -m psique run --superego 0.5")
        C.say("Help for one command:  python3 -m psique invade --help")
        print()
        return 0
    try:
        return args.fn(args)
    except ValueError as e:
        print(C.st("error: ", "red", "bold") + str(e), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
