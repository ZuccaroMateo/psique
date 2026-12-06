"""Separate the two effects of an invested renunciation in paired replays."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.censure_band_recovery import estimate
from scripts.censure_social_cost import SocialCost
from scripts.renunciation_third_replay import Replay


ARMS = {
    "neither": (False, False),
    "censure": (True, False),
    "need": (False, True),
    "both": (True, True),
}
METRICS = ("opportunity", "provocation", "linked_hit", "third_hit",
           "gift_opportunity", "provocation_with_gift", "linked_hit_with_gift")


class FactorialReplay(Replay):
    def __init__(self, seed, arm, capacity, require_hostility):
        super().__init__(seed, retain=True)
        self.keep_censure, self.keep_need = ARMS[arm]
        self.p.K = capacity
        self.require_hostility = require_hostility
        self.gift_available = False
        self.gift_opportunity = self.provoked_with_gift = self.hit_with_gift = False
        self.mark_with_gift = False
        self.third_hit = False

    def route_renunciation(self, actor, target, amount):
        first = self.episode is None
        if first and self.require_hostility and self._cath(actor, target.id)[1] <= 0:
            SocialCost.route_renunciation(self, actor, target, amount)
            return
        super().route_renunciation(actor, target, amount)
        if first and self.episode:
            if not self.keep_censure:
                self.inward[actor.id] -= amount
            if not self.keep_need:
                self.punishment_need[actor.id] -= amount

    def _choose_social_action(self, a, present, primary, primary_drive, shortfall, groups):
        self.gift_available = any(gift > 0 for _, (_, _, gift) in groups[2])
        choice = super()._choose_social_action(a, present, primary, primary_drive, shortfall, groups)
        self.gift_opportunity |= self.away and self.gift_available
        return choice

    def provoke(self, actor, target):
        super().provoke(actor, target)
        if self.episode and actor.id == self.episode[1]:
            self.mark_with_gift = self.away and self.gift_available
            self.provoked_with_gift |= self.mark_with_gift

    def attack(self, a, o, **kwargs):
        if self.episode:
            year, actor, loved, _ = self.episode
            if o.id == actor and a.id != loved and year < self.t <= year + 5 + self.p.legit_time:
                self.third_hit = True
        linked_with_gift = (
            self.mark_with_gift and o.id == self.episode[1] and self.mark
            and self.pending.get(o.id) == self.mark and self.mark[0] == a.id
            and self.t <= self.mark[1]
        )
        super().attack(a, o, **kwargs)
        self.hit_with_gift |= bool(linked_with_gift)

    def outcomes(self):
        assert not self.hit_with_gift or self.hit
        assert not self.hit or (self.provoked and self.third_hit)
        return [int(x) for x in (
            self.exposed, self.provoked, self.hit, self.third_hit,
            self.gift_opportunity, self.provoked_with_gift, self.hit_with_gift,
        )]


def run(seed, arm, capacity, require_hostility=False):
    world = FactorialReplay(seed, arm, capacity, require_hostility)
    for _ in range(75):
        if not world.agents:
            break
        if world.episode and world.t > world.episode[0] + 5 + world.p.legit_time:
            break
        if not world.episode and world.t >= 60:
            break
        world.advance()
    return world.episode, world.outcomes()


def sample(job):
    seed, capacity, require_hostility = job
    arms = {arm: run(seed, arm, capacity, require_hostility) for arm in ARMS}
    episode = arms["neither"][0]
    assert all(ep == episode for ep, _ in arms.values())
    return dict(seed=seed, episode=episode, arms={arm: data for arm, (_, data) in arms.items()})


def summarize(rows):
    selected = [row["arms"] for row in rows if row["episode"] is not None]
    result = {}
    for index, metric in enumerate(METRICS):
        values = [{arm: outcome[index] for arm, outcome in record.items()} for record in selected]
        result[metric] = {
            "counts": {arm: sum(v[arm] for v in values) for arm in ARMS},
            "both_vs_neither": estimate([v["both"] - v["neither"] for v in values]),
            "censure_only": estimate([v["censure"] - v["neither"] for v in values]),
            "need_only": estimate([v["need"] - v["neither"] for v in values]),
            "censure_with_need": estimate([v["both"] - v["need"] for v in values]),
            "need_with_censure": estimate([v["both"] - v["censure"] for v in values]),
            "interaction": estimate([v["both"] - v["need"] - v["censure"] + v["neither"]
                                     for v in values]),
        }
    return {"eligible": len(selected), "metrics": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=2400)
    parser.add_argument("--capacity", type=int, choices=(32, 50), default=50)
    parser.add_argument("--require-hostility", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count requires at least two bands")
    jobs = ((seed, args.capacity, args.require_hostility) for seed in range(args.seed, args.seed + args.count))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(sample, jobs, chunksize=16))
    summary = summarize(rows)
    payload = dict(seed=args.seed, count=args.count, capacity=args.capacity, metrics=METRICS,
                   require_hostility=args.require_hostility, summary=summary, rows=rows)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
