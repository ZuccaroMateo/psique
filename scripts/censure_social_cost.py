"""Test recognition of provocation, nonspecific relief, and who bears injury."""
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from psique.conflict import ConflictSimulation
from psique.params import make_params
from scripts.censure_band_recovery import estimate
from scripts.censure_scarcity_care import phase


ARMS = ("no_seeking", "sham", "linked", "ordinary", "no_relief")
YEARS = 120
N = 96
LIMITS = (0.1, 0.25, 0.5, 1, 2)


class SocialCost(ConflictSimulation):
    def __init__(self, seed, arm, rates):
        self.arm = arm
        self.rates = rates
        self.control_rng = random.Random(1083311+seed)
        self.counts = Counter()
        self.calibration = Counter()
        p = make_params("core", init_pop=40, K=50, flip=0, init_superego=1, record_every=YEARS+1)
        super().__init__(p, seed, severity=1, motive=0 if arm=="no_seeking" else 4,
                         provocation_food_loss=0)

    def provoke(self, actor, target):
        if self.arm in ("sham", "resentment", "permission"):
            # Keep the spent action, target, window and relief rule constant.
            if self.arm == "resentment":
                self._add_cath(target, actor.id, 0, 0.5 * self.p.w_victim)
            if self.arm == "permission":
                actor.legit_by[target.id] = max(self.t+self.p.legit_time,
                                                actor.legit_by.get(target.id,-1))
            self.pending[actor.id] = (target.id, self.t+self.p.legit_time)
            self.provocations += 1
        else:
            super().provoke(actor, target)

    def attack(self, a, o, primary=True, forced=False, raid=False):
        need = self.punishment_need.get(o.id, 0)
        is_adult = self.is_adult(o)
        old = self.sanctions
        super().attack(a, o, primary, forced, raid)
        linked = self.sanctions > old
        self.counts["adult_hits" if is_adult else "child_hits"] += 1
        if need <= 0:
            return
        bucket = sum(need > threshold for threshold in LIMITS)
        self.calibration[bucket, linked] += 1
        if self.arm in ("ordinary", "no_relief"):
            if linked:
                self.punishment_need[o.id] = need
            elif self.arm=="ordinary" and self.control_rng.random() < self.rates[bucket]:
                self.punishment_need[o.id] = need * 0.25
        relieved = need-self.punishment_need.get(o.id, 0)
        if relieved > 0:
            self.counts["relief_events"] += 1
            self.counts["relief_amount"] += relieved


def simulate(job, model=SocialCost):
    seed, pulsed, arm, rates = job
    w = model(seed, arm, rates)
    adult_years = child_years = 0
    for year in range(YEARS):
        if not w.agents:
            break
        w.p.K = 32 if pulsed and phase(year)=="scarcity" else 50
        adults = sum(w.is_adult(a) for a in w.agents.values())
        adult_years += adults
        child_years += len(w.agents)-adults
        w.advance()
    hits = w.counts["adult_hits"]+w.counts["child_hits"]
    assert hits == w.w.attacks and w.sanctions <= w.provocations
    out = dict(total_hits=hits/(adult_years+child_years), adult_hits=w.counts["adult_hits"]/adult_years,
               child_hits=w.counts["child_hits"]/max(1,child_years),
               ordinary_adult_hits=(w.counts["adult_hits"]-w.sanctions)/adult_years,
               sanctions=w.sanctions/adult_years, provocations=w.provocations/adult_years,
               responses=w.sanctions/max(1,w.provocations),
               relief_events=w.counts["relief_events"]/adult_years,
               relief_amount=w.counts["relief_amount"]/adult_years,
               injury_deaths=w.w.d_injury/(adult_years+child_years))
    return (seed,pulsed,arm),out,w.calibration


def main():
    rates = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for pulsed in (False,True):
            counts = Counter()
            for _,_,c in pool.map(simulate,[(s,pulsed,"linked",None) for s in range(65000,65024)],chunksize=3):
                counts.update(c)
            rates[pulsed] = [min(1,counts[i,True]/max(1,counts[i,False])) for i in range(len(LIMITS)+1)]
        jobs = [(s,p,arm,rates[p]) for s in range(66000,66000+N) for p in (False,True) for arm in ARMS]
        raw = {key:row for key,row,_ in pool.map(simulate,jobs,chunksize=4)}
    summaries = {}
    for p in (False, True):
        metrics = {}
        for key in raw[66000,p,"linked"]:
            by_arm = {arm:[raw[s,p,arm][key] for s in range(66000,66000+N)] for arm in ARMS}
            metrics[key] = dict(means={a:statistics.mean(v) for a,v in by_arm.items()},
                                contrasts={a:estimate([x-y for x,y in zip(by_arm["linked"],by_arm[a])])
                                           for a in ARMS if a!="linked"})
        summaries["pulsed" if p else "stable"] = metrics
    result = dict(years=YEARS,seeds_per_arm=N, calibration_rates=rates, summary=summaries,
                  protocol="Same founders across arms. Each relief removes 75% of need. Ordinary-hit "
                           "control gives relief on non-sanction hits at need-stratified probabilities "
                           "estimated on independent seeds. Sham target receives no social signal. "
                           "Physical hits per exposed person-year; adult metrics per adult-year "
                           "and child hits per child-year. Responses are linked hits per provocation.",
                  rows=[dict(seed=s,pulsed=p,arm=a,**r) for (s,p,a),r in raw.items()])
    dest=Path(__file__).resolve().parents[1]/"results"/"censure-social-cost.json"
    dest.write_text(json.dumps(result, allow_nan=False,indent=2))
    for env,metrics in summaries.items():
        print(env)
        for key in ("total_hits","responses","relief_amount","provocations","child_hits","adult_hits","sanctions"):
            v=metrics[key]
            print(key,{a:round(m,4) for a,m in v["means"].items()},
                  {a:[round(n,4) for n in t] for a,t in v["contrasts"].items()})


if __name__=="__main__":
    main()
