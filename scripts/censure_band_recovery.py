"""Test for persistent losses of cooperation after a temporary shock."""
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from psique.params import make_params


SIZE = 12
SEEDS = 128
BURN_IN = 80
PULSE_END = 110
END = 270
WINDOWS = ((60, 80), (110, 130), (150, 190), (190, 230), (230, 270))
PULSES = ((0.0, 0), (0.25, 10), (0.55, 10), (0.9, 10),
          (0.25, 30), (0.55, 30), (0.9, 30))


def schedule(seed):
    rng = random.Random(seed + 914200)
    return [
        [(actor, (actor + rng.randrange(1, SIZE)) % SIZE, rng.random(), rng.random())
         for actor in rng.sample(range(SIZE), SIZE)]
        for _ in range(END)
    ]


def replay(encounters, amplitude, duration, authority, feedback, p, *,
           recovery="contingent", windows=WINDOWS):
    resentment = [[0.0] * SIZE for _ in range(SIZE)]
    received = [0.0] * SIZE
    pressure = [0.4] * SIZE
    attack_counts = [0] * END
    gifts = [0] * END
    gift_weight = math.exp(0.15 / p.noise)
    retention = 1 - p.cath_decay
    for t, meetings in enumerate(encounters):
        forced_probability = amplitude if PULSE_END-duration <= t < PULSE_END else 0
        pressure_rule = "contingent" if t < PULSE_END else recovery
        for actor, target, choice, shock in meetings:
            # Mix the memory of this partner with a weaker generalization
            # from other encounters in the same band.
            directed = resentment[actor][target]
            general = (received[actor] - directed) / (SIZE - 2)
            remembered = feedback * (0.75 * directed + 0.25 * max(0, general))
            hostility = remembered / (1 + remembered)
            scope = {"none": 0, "fixed": 1, "gradual": 1-hostility}[authority]
            utility = -0.7 + p.hostility_w * hostility - scope * pressure[actor]
            attack_weight = math.exp(utility / p.noise)
            draw = choice * (attack_weight + gift_weight + 1)
            attack = shock < forced_probability or draw < attack_weight
            if pressure_rule != "frozen":
                pressure[actor] *= 0.8
                if pressure_rule == "automatic" or not attack:
                    pressure[actor] += 0.2
            if attack:
                resentment[target][actor] += p.w_victim
                received[target] += p.w_victim
                attack_counts[t] += 1
            else:
                gifts[t] += draw < attack_weight + gift_weight
        for actor, partners in enumerate(resentment):
            received[actor] *= retention
            for target in range(SIZE):
                partners[target] *= retention
    return [(sum(attack_counts[a:b]), sum(gifts[a:b])) for a, b in windows]


def estimate(samples):
    center = statistics.mean(samples)
    margin = 1.96 * statistics.stdev(samples) / math.sqrt(len(samples))
    return [center, center-margin, center+margin]


def main():
    p = make_params("core")
    samples = defaultdict(list)
    for seed in range(SEEDS):
        encounters = schedule(seed)
        for authority in ("none", "fixed", "gradual"):
            for feedback in (0, 0.5, 1, 2):
                baseline = replay(encounters, 0, 0, authority, feedback, p)
                for amplitude, duration in PULSES:
                    observed = (replay(encounters, amplitude, duration, authority, feedback, p)
                                if duration else baseline)
                    assert observed[0] == baseline[0]
                    if not feedback:
                        assert observed[-1] == baseline[-1]
                    for (a, b), (attacks, gifts), (base_attacks, base_gifts) in zip(
                            WINDOWS, observed, baseline):
                        exposure = SIZE * (b-a)
                        samples[authority, feedback, amplitude, duration, a, b].append((
                            attacks / exposure, gifts / exposure,
                            (attacks - base_attacks) / exposure, (gifts - base_gifts) / exposure))
    rows = []
    for (authority, feedback, amplitude, duration, start, stop), paired in samples.items():
        rates = dict(zip(("attacks", "gifts", "attack_delta", "gift_delta"),
                         map(estimate, zip(*paired))))
        rows.append(dict(authority=authority, feedback=feedback, amplitude=amplitude,
                         duration=duration, start=start, stop=stop, **rates))
    result = dict(seeds=SEEDS, band_size=SIZE, windows=WINDOWS,
                  interval="normal 95% intervals across paired seeds",
                  parameters=dict(victim=p.w_victim, decay=p.cath_decay,
                                  hostility=p.hostility_w, noise=p.noise),
                  protocol="Fixed population and matched meetings. Attack, gift, or rest. "
                           "The gift is a cooperation decision without a food budget. "
                           "The pulse forces a share of meetings into aggression. "
                           "The last pulse round is 109 in every paired scenario. "
                           "The same schedule and variates persist after the pulse. "
                           "Hostility is a saturating function of 75% dyadic resentment "
                           "and 25% mean resentment for other partners.",
                  rows=rows)
    path = Path(__file__).resolve().parents[1] / "results" / "censure-band-recovery.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
