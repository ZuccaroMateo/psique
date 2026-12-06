"""Experiments on the minimal core: runs over many seeds, the invasion test,
the Hawk-Dove test and the reduction checks (MODEL_BASIS.md, sections 12-13)."""
import hashlib
import json
import math
from pathlib import Path
import os
from dataclasses import asdict, replace
from multiprocessing import Pool

from .console import Progress, mean, sd
from .params import Params, make_params
from .sim import Simulation
from . import toy

# ---------------------------------------------------------------- running


def _simulate(job):
    index, prm_dict, seed, mode, tag = job
    sim = Simulation(Params(**prm_dict), seed=seed, mode=mode)
    hist = sim.run()
    for r in hist:
        r.pop("window", None)
    return index, tag, seed, hist


def run_jobs(jobs, n_jobs=None, label="running"):
    """Return histories in input job order within each tag, regardless of worker timing."""
    n_jobs = n_jobs or min(len(jobs), os.cpu_count() or 1)
    payload = [(i, asdict(p), seed, mode, tag) for i, (p, seed, mode, tag) in enumerate(jobs)]
    completed = {}
    bar = Progress(len(payload), label)
    if n_jobs <= 1:
        results = map(_simulate, payload)
        for index, tag, seed, hist in results:
            completed[index] = (tag, hist)
            bar.tick()
    else:
        with Pool(n_jobs) as pool:
            for index, tag, seed, hist in pool.imap_unordered(_simulate, payload):
                completed[index] = (tag, hist)
                bar.tick()
    elapsed = bar.close()
    out = {}
    for index in range(len(payload)):
        tag, hist = completed[index]
        out.setdefault(tag, []).append(hist)
    return out, elapsed


def tail(hist, key, frac=0.2):
    """Average of `key` over the last fraction of a run's records."""
    n = max(1, int(len(hist) * frac))
    return mean([r[key] for r in hist[-n:]])


def final(hist, key):
    return hist[-1][key] if hist else float("nan")


# --------------------------------------------------------------- invasion

CONDITIONS = (
    ("on", "superego", {"conservation": 1, "superego_effects": 1}),
    ("on", "neutral", {"conservation": 1, "superego_effects": 0}),
    ("off", "superego", {"conservation": 0, "superego_effects": 1}),
    ("off", "neutral", {"conservation": 0, "superego_effects": 0}),
)
DIRECTIONS = (("invade", 0.1), ("resist", 0.9))


def welch(xs, ys):
    """Difference of means and its size in standard errors."""
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    ys = [y for y in ys if y is not None and math.isfinite(y)]
    d = mean(xs) - mean(ys)
    if len(xs) < 2 or len(ys) < 2:
        return d, float("nan")          # missing data cannot provide evidence
    se = math.sqrt(sd(xs) ** 2 / len(xs) + sd(ys) ** 2 / len(ys))
    return d, (d / se if se > 0 else (0.0 if d == 0 else math.copysign(float("inf"), d)))


def strength_word(z):
    z = abs(z)
    return "clear" if z >= 2 else ("weak" if z >= 1 else "none")


GEN_STEPS = 28          # fixed 28-year reporting reference; parental generation length is measured separately
EARLY_STEPS = 280       # window for the early selection coefficient (about 10 generations)


def early_selection(hist, p0, record_every):
    """Selection coefficient per generation near the starting share:
    (p_t - p_0) / (p_0 (1 - p_0) g), the standard estimate from dp = s p (1-p).
    None if the band died out before the end of the window."""
    k = EARLY_STEPS // record_every
    if len(hist) <= k or hist[k]["N"] == 0:
        return None
    pt = mean([hist[i]["freq_se"] for i in range(max(1, k - 1), min(len(hist), k + 2))])
    g = EARLY_STEPS / GEN_STEPS
    return (pt - p0) / (p0 * (1 - p0) * g)



def engine_signature():
    """Reject cached controls produced by different simulation or experiment code."""
    folder = Path(__file__).parent
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("sim.py", "params.py", "fusion.py", "measurements.py", "experiments.py", "__main__.py")}


def neutral_cache(path, prm, seeds, directions):
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("engine_sha256") != engine_signature():
        raise ValueError("neutral cache was produced by different code")
    expected_seeds = list(range(1000, 1000 + seeds))
    if document.get("seed_values") != expected_seeds:
        raise ValueError("neutral cache seed list does not match this experiment")
    cells = {(c["direction"], c["conservation"], c["kind"]): c for c in document["conditions"]}
    cached = {}
    for direction, p0 in directions:
        for conservation in ("on", "off"):
            tag = (direction, conservation, "neutral")
            cell = cells.get(tag)
            if cell is None:
                raise ValueError(f"neutral cache is missing {tag}")
            expected = asdict(replace(prm, init_superego=p0, conservation=int(conservation == "on"),
                                      superego_effects=0))
            actual = dict(cell["parameters"])
            # The neutral marker bypasses cultural copying, so only this weight may differ.
            actual["culture"] = expected["culture"]
            if actual != expected:
                raise ValueError(f"neutral cache parameters do not match {tag}")
            records = sorted(cell["runs"], key=lambda r: r["seed"])
            if [r["seed"] for r in records] != expected_seeds:
                raise ValueError(f"neutral cache has missing or duplicate seeds in {tag}")
            cached[tag] = [r["history"] for r in records]
    metadata = {"source": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "reused_runs": sum(len(h) for h in cached.values())}
    return cached, metadata


def invasion(prm, seeds, n_jobs=None, directions=DIRECTIONS, neutral_from=None):
    cached, cache_info = neutral_cache(neutral_from, prm, seeds, directions) if neutral_from else ({}, None)
    jobs = []
    for dname, p0 in directions:
        for cons, kind, over in CONDITIONS:
            if kind == "neutral" and cached:
                continue
            q = replace(prm, init_superego=p0, **over)
            for s in range(seeds):
                jobs.append((q, 1000 + s, "core", (dname, cons, kind)))
    runs, elapsed = run_jobs(jobs, n_jobs, label=f"{len(jobs)} runs")
    runs.update(cached)
    res = {"elapsed": elapsed, "seeds": seeds, "rows": {}, "directions": directions,
           "simulations": len(jobs), "neutral_cache": cache_info}
    for (dname, cons, kind), hists in runs.items():
        p0 = dict(directions)[dname]
        alive = [h for h in hists if final(h, "N") > 0]          # extinct bands are reported apart
        fin = [final(h, "freq_se") for h in alive]
        sel = [early_selection(h, p0, prm.record_every) for h in hists]
        res["rows"][(dname, cons, kind)] = {
            "p0": p0,
            "runs": len(hists),
            "per_seed": [{"seed": 1000 + i, "extinct": final(h, "N") == 0,
                          "final_share": final(h, "freq_se"),
                          "early_selection": early_selection(h, p0, prm.record_every),
                          "history": h} for i, h in enumerate(hists)],
            "final": fin,
            "rose": sum(1 for x in fin if x > p0),
            "won": sum(1 for x in fin if x >= 0.95),
            "lost": sum(1 for x in fin if x <= 0.05),
            "extinct": len(hists) - len(alive),
            "sel": [x for x in sel if x is not None],
            "N": [tail(h, "N") for h in alive],
            "attacks": [tail(h, "attacks_pa") for h in alive],
            "household": [tail(h, "share_household") for h in alive],
            "punish": [tail(h, "share_punish") for h in alive],
            "tension_S": [tail(h, "tension_S") for h in alive],
            "tension_N": [tail(h, "tension_N") for h in alive],
            "guilt": [tail(h, "guilt_S") for h in alive],
            "vetoes": [tail(h, "vetoes_pa") for h in alive],
            "raids": [tail(h, "raids_per_band_year") for h in alive if "raids_per_band_year" in h[-1]],
            "raiders_S": [tail(h, "raiders_S_share") for h in alive if "raids_ps" in h[-1]],
            "share_out": [tail(h, "share_out") for h in alive if "raids_ps" in h[-1]],
            "prot_out": [tail(h, "prot_out") for h in alive if "raids_ps" in h[-1]],
            "F": [tail(h, "F_between") for h in alive if "raids_ps" in h[-1]],
            "bands": [final(h, "bands") for h in alive if "raids_ps" in h[-1]],
        }
    for dname, _ in directions:
        for cons in ("on", "off"):
            a = res["rows"].get((dname, cons, "superego"))
            b = res["rows"].get((dname, cons, "neutral"))
            if a and b:
                a["diff"], a["z"] = welch(a["final"], b["final"])
                a["sel_diff"], a["sel_z"] = welch(a["sel"], b["sel"])
    # assortment for the toy: share of attacks on the attacker's own household
    # (neutral bands), times the chance that a household member shares the gene
    kin_share = mean([x for (d, c, k), r in res["rows"].items() if k == "neutral" for x in r["household"]])
    res["kin_share"] = kin_share
    res["e_band"] = 0.5 * kin_share if not math.isnan(kin_share) else float("nan")
    return res


def invasion_document(prm, res, scenario="core"):
    """A seed-labelled, strict-JSON record; undefined estimates are represented by null."""
    conditions = []
    for (direction, conservation, kind), row in res["rows"].items():
        parameters = replace(prm, init_superego=row["p0"],
                             conservation=int(conservation == "on"),
                             superego_effects=int(kind == "superego"))
        conditions.append({
            "direction": direction, "conservation": conservation, "kind": kind,
            "parameters": asdict(parameters),
            "summary": {k: v for k, v in row.items() if k != "per_seed"},
            "runs": row["per_seed"],
        })
    document = {"schema_version": 1, "scenario": scenario, "parameters": asdict(prm),
                "seed_values": list(range(1000, 1000 + res["seeds"])),
                "elapsed_seconds": res["elapsed"], "conditions": conditions,
                "engine_sha256": engine_signature(), "simulations": res["simulations"],
                "neutral_cache": res["neutral_cache"]}

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(v) for v in value]
        return value

    return finite(document)


def write_invasion_json(path, prm, res, scenario="core"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(invasion_document(prm, res, scenario),
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")


def toy_reference(e_band=None):
    """Toy 1's prediction, for its worked example and for the band's own assortment."""
    out = {}
    for label, e in (("worked example", 0.05), ("this band", e_band)):
        if e is None or (isinstance(e, float) and math.isnan(e)):
            continue
        row = {"e": e}
        for chi in (1, 0):
            q = toy.ToyParams(e=e, chi=chi)
            row[chi] = {"text": toy.verdict(q)["text"],
                        "rare": toy.delta_w(0.1, q), "common": toy.delta_w(0.9, q)}
        out[label] = row
    return out


# -------------------------------------------------------------- Hawk-Dove

HD_SETTINGS = ((2.0, 5.0), (3.0, 5.0))
HD_TOLERANCE = 0.07


def hawk_dove(seeds=4, n_jobs=None, steps=None, settings=HD_SETTINGS):
    base = make_params("hawk-dove")
    if steps:
        base = replace(base, steps=steps)
    jobs = []
    for V, C in settings:
        q = replace(base, hd_V=V, hd_C=C)
        for s in range(seeds):
            jobs.append((q, 2000 + s, "contest", (V, C)))
    runs, elapsed = run_jobs(jobs, n_jobs, label=f"Hawk-Dove, {len(jobs)} runs")
    rows = []
    for V, C in settings:
        hists = runs.get((V, C), [])
        vals = [tail(h, "attack_prob") for h in hists]
        m = mean(vals)
        rows.append({"V": V, "C": C, "target": V / C, "values": vals, "mean": m, "sd": sd(vals),
                     "ok": abs(m - V / C) <= HD_TOLERANCE,
                     "series": [mean(col) for col in zip(*[[r["attack_prob"] for r in h] for h in hists])]})
    return {"rows": rows, "elapsed": elapsed, "seeds": seeds, "steps": base.steps}


# ------------------------------------------------------- reduction checks


def _small(**kw):
    base = dict(init_pop=60, K=70.0, steps=120, record_every=10, init_superego=0.5)
    base.update(kw)
    return make_params("core", **base)


def _trajectory(sim, steps):
    out = []
    for _ in range(steps):
        sim.advance()
        out.append((len(sim.agents), sim.w.attacks, sim.w.births))
    return out


def check_neutral_marker():
    a = Simulation(_small(superego_effects=0, init_superego=0.5), seed=7)
    b = Simulation(_small(superego_effects=0, init_superego=0.0), seed=7)
    ok = _trajectory(a, 120) == _trajectory(b, 120)
    return ok, "a band with a neutral marker follows exactly the same path as one without it"


def check_zero_strength():
    kw = dict(init_strength=0.0, mut_sd=0.0)
    a = Simulation(_small(superego_effects=1, **kw), seed=8)
    b = Simulation(_small(superego_effects=0, **kw), seed=8)
    ok = _trajectory(a, 120) == _trajectory(b, 120)
    return ok, "superego strength 0 gives exactly the same run as having no superego"


def check_conservation_off():
    sim = Simulation(_small(conservation=0), seed=9)
    ok = True
    for _ in range(80):
        sim.advance()
        for a in sim.agents.values():
            if sim.is_adult(a) and (a.A > 1e-12 or a.L > 1e-12):
                ok = False
    return ok, "with conservation off, no adult carries libido or aggression from one step to the next"


def check_veto_zero():
    sim = Simulation(_small(veto=0.0), seed=10)
    vetoes = 0
    for _ in range(80):
        sim.advance()
        vetoes += sim.w.vetoes
    return vetoes == 0, f"veto weight 0: {vetoes} vetoes (expected 0); only anticipated guilt acts"


def check_full_veto():
    sim = Simulation(_small(veto=1.0, init_strength=1.0, init_radius=1.0, mut_sd=0.0,
                            break_A=1e9, init_superego=1.0, flip=0.0), seed=11)
    transg = 0
    for _ in range(80):
        sim.advance()
        transg += sim.w.transg_S
    return transg == 0, (f"veto 1, full strength, universal radius, no breakthrough: "
                         f"{transg} transgressions by superego agents (expected 0)")


def check_no_guilt():
    sim = Simulation(_small(guilt_deed=0.0, guilt_wish=0.0), seed=12)
    sim.run(80)
    g = max((a.G for a in sim.agents.values()), default=0.0)
    sim2 = Simulation(_small(guilt_deed=0.0, guilt_wish=0.5), seed=12)
    sim2.run(80)
    g2 = max((a.G for a in sim2.agents.values()), default=0.0)
    ok = g == 0.0 and g2 > 0.0
    return ok, f"no deed or wish weight: max guilt {g:.2f} (expected 0); wish weight alone: {g2:.2f} (expected > 0)"


def check_guilt_for_life():
    sim = Simulation(_small(guilt_fade=0.0), seed=13)
    sim.run(80)
    return sim.guilt_drops == 0, f"guilt fade 0: guilt fell {sim.guilt_drops} times (expected 0)"


def check_no_displacement():
    # Hunger (taking food) and noise (the unconscious) can also aim attacks
    # elsewhere, so both are switched off to isolate the mechanism.
    def count(route1):
        sim = Simulation(_small(route1=route1, noise=0.0, hunger_w=0.0), seed=14)
        n = 0
        for _ in range(80):
            sim.advance()
            n += sim.w.nonprimary
        return n
    off, on = count(0.0), count(1.0)
    return off == 0 and on > 0, (f"with noise and hunger motives off: {off} attacks off the primary target "
                                 f"when change of object is 0 (expected 0), {on} when it is 1 (expected > 0)")


def check_no_dependence():
    sim = Simulation(_small(child_dep=0.0), seed=15)
    sim.run(40)
    deps = [sim.dependence(a) for a in sim.agents.values()]
    return max(deps, default=0.0) == 0.0, "child dependence 0: every child forages a full share"


def check_determinism():
    sim = Simulation(_small(noise=0.0), seed=16)
    picks = {sim.choose([0.1, 0.5, 0.3]) for _ in range(200)}
    return picks == {1}, "noise 0: the ego always takes the best option (psychic determinism)"


def check_toy_formula():
    worst = 0.0
    for chi in (0, 1):
        for p in (0.01, 0.3, 0.7, 0.99):
            for s in (0.2, 0.5, 0.8, 0.95):
                for e in (0.0, 0.05, 0.3):
                    for h in (0.5, 1.0, 3.0):
                        q = toy.ToyParams(s=s, e=e, h=h, chi=chi, delta=2.0)
                        worst = max(worst, abs(toy.delta_w(p, q) - toy.bookkeeping_delta_w(p, q)))
    return worst < 1e-9, f"toy 1's formula matches explicit bookkeeping of the flows (max error {worst:.1e})"


def check_toy3_formula():
    worst = 0.0
    for chi in (0, 1):
        for p in (0.01, 0.2, 0.5, 0.8, 0.99):
            for om in (0.0, 0.3, 2.0):
                for b in (0.0, 0.4):
                    for rho in (0.0, 0.7):
                        q = toy.Toy3Params(chi=chi, omega=om, b=b, rho=rho, delta=2.0, e=0.1)
                        worst = max(worst, abs(toy.band_mean3(p, q) - toy.bookkeeping_band_mean3(p, q)))
                        q0 = toy.Toy3Params(chi=chi, delta=2.0, e=0.1)
                        worst = max(worst, abs(toy.within3(p, q0) - toy.delta_w(p, q0)))
    return worst < 1e-9, f"toy 3 matches explicit bookkeeping, and reduces to toy 1 with one band (max error {worst:.1e})"


def check_bands_apart():
    p = make_params("core", n_bands=3, init_pop=30, K=36.0, raids=0.0, migration=0.0, fission=0.0,
                    band_min=0, steps=150, init_superego=0.5)
    sim = Simulation(p, seed=17)
    out, moved = 0, 0
    bands = {a.id: a.band for a in sim.agents.values()}
    for _ in range(150):
        sim.advance()
        out += sim.w.att_out
        for a in sim.agents.values():
            if a.id in bands and bands[a.id] != a.band:
                moved += 1
            if a.mother is not None and a.mother.band != a.band and not sim.is_adult(a):
                moved += 1
    ok = out == 0 and moved == 0
    return ok, (f"three bands with raids, migration and splitting off: {out} attacks across bands and "
                f"{moved} band changes (expected 0 and 0)")


def check_one_band_inert():
    base = dict(init_pop=60, K=70.0, steps=120, init_superego=0.5)
    a = Simulation(make_params("core", **base), seed=18)
    b = Simulation(make_params("core", raids=0.9, migration=0.5, fission=0.9, conflict_rule=0.8, **base), seed=18)
    ok = _trajectory(a, 120) == _trajectory(b, 120)
    return ok, "with one band, the band settings change nothing: the run is exactly the core"


def check_culture_inert():
    base = dict(init_pop=60, K=70.0, steps=120, init_superego=0.5)
    a = Simulation(make_params("core", **base), seed=19)
    b = Simulation(make_params("core", parent_share=0.1, love_copy=0.0, copy_models=7, copy_sd=0.3, **base), seed=19)
    ok = _trajectory(a, 120) == _trajectory(b, 120)
    return ok, "cultural weight 0: the culture settings change nothing, the superego is genes only"


def check_vertical_copy():
    sim = Simulation(_small(culture=1.0, parent_share=1.0, copy_sd=0.0, flip=0.0, init_superego=1.0), seed=20)
    mom, dad = [a for a in sim.agents.values()][:2]
    mom.female, dad.female = True, False
    mom.se, dad.se, mom.rad, dad.rad = 0.2, 0.6, 0.5, 0.9
    sim.birth(mom, dad)
    c = sim.agents[sim.next_id - 1]
    ok = abs(c.se - 0.4) < 1e-12 and abs(c.rad - 0.7) < 1e-12
    return ok, (f"culture 1, parents only, no copying error: the child's superego is the parents' average "
                f"(strength {c.se:.2f}, expected 0.40; radius {c.rad:.2f}, expected 0.70)")


def check_viability():
    p = make_params("core", steps=300)
    sizes = []
    for seed in (21, 22, 23):
        sim = Simulation(p, seed=seed)
        sim.run()
        sizes.append(len(sim.agents))
    ok = all(0.3 * p.K <= n <= 2 * p.K for n in sizes)
    return ok, f"default band after 300 steps: sizes {sizes} (expected between {0.3 * p.K:.0f} and {2 * p.K:.0f})"


CHECKS = (
    ("Neutral marker is neutral", check_neutral_marker),
    ("Superego strength 0 = no superego", check_zero_strength),
    ("Conservation off: nothing dams up", check_conservation_off),
    ("Veto weight 0: no vetoes", check_veto_zero),
    ("Veto weight 1: full prohibition holds", check_full_veto),
    ("Guilt weights 0: no guilt", check_no_guilt),
    ("Guilt fade 0: guilt for life", check_guilt_for_life),
    ("Change of object 0: no displacement", check_no_displacement),
    ("Child dependence 0: children forage", check_no_dependence),
    ("Noise 0: psychic determinism", check_determinism),
    ("Toy 1 formula", check_toy_formula),
    ("Toy 3 formula", check_toy3_formula),
    ("One band: band settings inert", check_one_band_inert),
    ("Bands apart without contact", check_bands_apart),
    ("Culture 0: genes only", check_culture_inert),
    ("Culture copies the parents' superego", check_vertical_copy),
    ("Population is viable", check_viability),
)


# ------------------------------------------------------------- demography

# Hunter-gatherer benchmarks (Gurven & Kaplan 2007; violence: Bowles 2009, Fry & Soderberg 2013)
BENCHMARKS = (
    ("e0", "Life expectancy at birth", "years", (21, 37), "about 31 on average"),
    ("surv15", "Children surviving to 15", "share", (0.48, 0.68), "about 57%"),
    ("adult_death", "Average age at death, if reaching 15", "years", (48, 60), "about 50–55"),
    ("tfr", "Births per woman living past 45", "births", (4.5, 7.0), "5–6"),
    ("interval", "Years between births", "years", (2.8, 4.2), "3–4"),
    ("violent", "Adult deaths from violence", "share", (0.05, 0.18), "often 10–15%, lower in some groups"),
    ("gen", "Generation length (parents' age at a birth)", "years", (24, 32), "about 28"),
)


def demography(prm, seed):
    """Life-table measures from one recorded run (cohorts born after year 300)."""
    from .record import record_run
    return life_table(prm, record_run(prm, seed))


def life_table(prm, recs):
    """Aggregate full replay records or compact life-history records identically."""
    agents = {r["id"]: r for r in recs if r["kind"] == "agent"}
    steps = [r for r in recs if r["kind"] == "step"]
    death = {}
    for st in steps:
        de = st.get("de", [])
        for i in range(0, len(de), 2):
            death[de[i]] = (st["t"], de[i + 1])
    T = steps[-1]["t"] if steps else 0
    cohort = [a for a in agents.values() if 300 <= a["born"] <= T - prm.max_age and a["id"] in death]
    if not cohort:
        return {"N": steps[-1].get("N", len(steps[-1].get("f", [])) // 8) if steps else 0}
    age = {a["id"]: death[a["id"]][0] - a["born"] for a in cohort}
    kids = {}
    for a in agents.values():
        if a["mo"] >= 0:
            kids.setdefault(a["mo"], []).append(a)
    women = [a for a in cohort if a["f"] and age[a["id"]] > 45]
    gaps, parent_ages = [], []
    for w in women:
        b = sorted(k["born"] for k in kids.get(w["id"], []))
        gaps += [y - x for x, y in zip(b, b[1:])]
    for a in agents.values():
        if a["born"] >= 300:
            for parent in ("mo", "fa"):
                if a[parent] >= 0 and a[parent] in agents:
                    parent_ages.append(a["born"] - agents[a[parent]]["born"])
    adults = [a for a in cohort if age[a["id"]] >= 15]
    causes = [death[a["id"]][1] for a in cohort]
    return {
        "N": mean([st.get("N", len(st.get("f", [])) // 8) for st in steps[300:]]),
        "e0": mean(list(age.values())),
        "surv15": mean([1.0 if age[a["id"]] >= 15 else 0.0 for a in cohort]),
        "adult_death": mean([age[a["id"]] for a in adults]),
        "tfr": mean([len(kids.get(w["id"], [])) for w in women]) if women else float("nan"),
        "interval": mean(gaps) if gaps else float("nan"),
        "violent": (sum(1 for a in adults if death[a["id"]][1] == 2) / len(adults)) if adults else float("nan"),
        "gen": mean(parent_ages) if parent_ages else float("nan"),
        "causes": {c: causes.count(k) / len(causes) for k, c in enumerate(("illness and age", "hunger", "injury", "tension"))},
    }


def _demography_job(job):
    prm_dict, seed = job
    return demography(Params(**prm_dict), seed)


def demography_many(prm, seeds=3, n_jobs=None):
    jobs = [(asdict(prm), 3000 + s) for s in range(seeds)]
    bar = Progress(len(jobs), "life tables")
    out = []
    with Pool(n_jobs or min(len(jobs), os.cpu_count() or 1)) as pool:
        for r in pool.imap_unordered(_demography_job, jobs):
            out.append(r)
            bar.tick()
    bar.close()
    return out
