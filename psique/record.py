"""Record a run step by step for the viewer (psique/viewer.html).

The data is one JSON array with one record per line:
  {"kind": "meta", ...}                       the run's settings
  {"kind": "agent", "id", "f", "born", "se", "tr", "mo", "fa"}   one per agent ever born
  {"kind": "step", "t", "f", "at", "lv", "sx", "bi", "de", "pa"}  one per step

A step's "f" is the state after that step, as a flat list of
  id, household, band, aggression, libido, guilt, hunger, health   (the last five x 100)
(meta "stride" gives the record length: 8; files from before bands used 7, without band)
and its events are what happened during it, each a flat list:
  at  attacks:   attacker, victim, legitimate (0/1), breakthrough (0/1)
  lv  love acts: actor, target, passed food (0/1)
  sx  sex acts:  a, b
  bi  births:    child
  de  deaths:    id, cause (0 age, 1 hunger, 2 injury, 3 stress)
  pa  pairings:  female, male, new household
"""
import json
from dataclasses import asdict
from pathlib import Path

from .params import Params
from .sim import Simulation

CAUSES = {"age": 0, "hunger": 1, "injury": 2, "stress": 3}
TEMPLATE = Path(__file__).with_name("viewer.html")


def _r(x):
    return int(round(100 * x))


class Recorder:
    def __init__(self, sim):
        self.sim = sim
        sim.rec = self
        self.agents = []
        self.steps = []
        self._reset()
        for a in sim.agents.values():
            self.register(a)
        self.frame(sim)

    def _reset(self):
        self.ev = {"at": [], "lv": [], "sx": [], "bi": [], "de": [], "pa": [], "ma": [], "es": []}

    # hooks called by the simulation
    def register(self, a):
        self.agents.append({
            "kind": "agent", "id": a.id, "f": int(a.female), "born": a.born, "se": int(a.has_se),
            "tr": [round(a.lib, 3), round(a.hun, 3), round(a.agg, 3), round(a.ego, 3),
                   round(a.se, 3), round(a.rad, 3)],
            "mo": a.mother.id if a.mother else -1, "fa": a.father.id if a.father else -1,
        })
        if hasattr(self.sim, "binding"):
            self.agents[-1]["binding"] = self.sim.binding(a)
            self.agents[-1]["harshness"] = self.sim.harshness(a)
        if a.mother is not None:
            self.ev["bi"].append(a.id)

    def attack(self, a, o, legit, forced):
        self.ev["at"] += [a, o, int(legit), int(forced)]

    def love(self, a, o, gift):
        self.ev["lv"] += [a, o, int(gift)]

    def sex(self, a, b):
        self.ev["sx"] += [a, b]

    def mastery(self, actor, aggression, libido):
        self.ev["ma"] += [actor, aggression, libido]

    def fusion_escape(self, actor, target):
        self.ev["es"] += [actor, target]

    def pair(self, f, m, hid):
        self.ev["pa"] += [f, m, hid]

    def death(self, aid, cause):
        self.ev["de"] += [aid, CAUSES[cause]]

    def frame(self, sim):
        flat = []
        for a in sim.agents.values():
            flat += [a.id, a.hid, a.band, _r(a.A), _r(a.L), _r(a.G), _r(a.H), _r(a.health)]
        rec = {"kind": "step", "t": sim.t, "f": flat}
        if hasattr(sim, "parts"):
            rec["fu"] = [v for a in sim.agents.values()
                         for v in (a.id, *(_r(x) for x in sim.parts(a)))]
        rec.update({k: v for k, v in self.ev.items() if v})
        self.steps.append(rec)
        self._reset()


def record_run(prm: Params, seed: int, scenario="core", changed=None):
    sim = Simulation(prm, seed=seed)
    rec = Recorder(sim)
    for _ in range(prm.steps):
        if not sim.agents:
            break
        sim.advance()
    meta = {
        "kind": "meta", "seed": seed, "scenario": scenario, "steps": sim.t,
        "maturity": prm.maturity, "K": prm.K, "changed": changed or {},
        "stride": 8, "n_bands": prm.n_bands,
        "params": asdict(prm),
    }
    return [meta] + rec.agents + rec.steps


def dump_records(records):
    """One JSON array, one record per line."""
    return "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n]\n"


def page_content():
    return TEMPLATE.read_text(encoding="utf-8")


def write_standalone(records, path):
    """A full HTML document with the data inside, to open straight from disk."""
    content = page_content()
    head, body = content.split("<!--BODY-->", 1)
    data = dump_records(records).replace("</", "<\\/")
    body = body.replace('<script id="psique-data" type="application/json"></script>',
                        '<script id="psique-data" type="application/json">' + data + "</script>", 1)
    doc = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
           "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
           + head + "</head>\n<body>\n" + body + "</body>\n</html>\n")
    Path(path).write_text(doc, encoding="utf-8")
    return Path(path)


def write_split(records, folder):
    """The page (without its document skeleton) plus run.json beside it."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text(page_content(), encoding="utf-8")
    (folder / "run.json").write_text(dump_records(records), encoding="utf-8")
    return folder / "index.html", folder / "run.json"
