"""Paired replay of the first invested renunciation in each simulated band."""
import argparse
import json
from pathlib import Path

from scripts.censure_social_cost import SocialCost


class Replay(SocialCost):
    def __init__(self, seed, retain):
        self.retain = retain
        self.episode = None
        self.away = False
        self.mark = None
        self.exposed = self.provoked = self.hit = False
        super().__init__(seed, "linked", None)

    def route_renunciation(self, actor, target, amount):
        love, _ = self._cath(actor, target.id)
        super().route_renunciation(actor, target, amount)
        if self.episode is None and love > 0 and amount > 0 and actor.id not in self.pending:
            self.episode = (self.t, actor.id, target.id, amount)
            if not self.retain:
                self.inward[actor.id] -= amount
                self.punishment_need[actor.id] -= amount

    def _choose_social_action(self, a, present, primary, primary_drive, shortfall, groups):
        self.away = bool(self.episode and a.id == self.episode[1]
                         and self.episode[0] < self.t <= self.episode[0] + 5
                         and all(o.id != self.episode[2] for o in present)
                         and any(groups[2])
                         and any(o.alive and self.is_adult(o) and o.food > 0 and o.band == a.band
                                 for o in present)
                         and a.id not in self.pending)
        self.exposed |= self.away
        return super()._choose_social_action(a, present, primary, primary_drive, shortfall, groups)

    def provoke(self, actor, target):
        super().provoke(actor, target)
        if self.episode and actor.id == self.episode[1]:
            self.mark = self.pending[actor.id] if self.away else None
            self.provoked |= self.away

    def attack(self, a, o, **kwargs):
        linked = (self.episode and o.id == self.episode[1] and self.mark
                  and self.pending.get(o.id) == self.mark and self.mark[0] == a.id
                  and self.t <= self.mark[1])
        super().attack(a, o, **kwargs)
        if linked:
            self.hit = True
            self.mark = None


def run(seed, retain):
    w = Replay(seed, retain)
    for _ in range(75):
        if not w.agents or (w.episode and w.t > w.episode[0] + 5 + w.p.legit_time):
            break
        if not w.episode and w.t >= 60:
            break
        w.advance()
    return w.episode, [int(x) for x in (w.exposed, w.provoked, w.hit)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=350000)
    start = parser.parse_args().seed
    rows = []
    for seed in range(start, start + 1000):
        ep, on = run(seed, True)
        other, off = run(seed, False)
        assert ep == other
        if ep:
            rows.append(dict(seed=seed, episode=ep, retained=on, dissipated=off))
    out = {}
    for i, name in enumerate(("opportunity", "provocation", "linked_hit")):
        d = [r["retained"][i] - r["dissipated"][i] for r in rows]
        out[name] = dict(retained=sum(r["retained"][i] for r in rows),
                         dissipated=sum(r["dissipated"][i] for r in rows),
                         gain=d.count(1), loss=d.count(-1))
    path = Path(__file__).resolve().parents[1] / "results" / f"renunciation-third-replay-{start}.json"
    path.write_text(json.dumps(dict(summary=out, rows=rows)), encoding="utf8")
    print(len(rows), out)
