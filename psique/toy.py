"""Toy 1 (TOY_MODEL.md): the closed-form fitness advantage of the superego.

    dW = s*a*[ c*(e + pi) - gamma*(1 - s) - chi*delta*(1 - phi) ]
    pi  = chi * min(s*p/(1 - p*s), h)          punishment per unit of transgression
    phi = min(1, h*(1 - p*s)/(s*p))            share of blocked energy that finds a target
"""
from dataclasses import dataclass


@dataclass
class ToyParams:
    s: float = 0.8       # superego strength: share of aggression toward band-mates it blocks
    a: float = 1.0       # aggression build-up
    c: float = 1.0       # cost of aggression received
    e: float = 0.05      # assortment: share of attacks falling on one's own type
    gamma: float = 0.5   # deed guilt
    delta: float = 1.0   # cost of dammed energy
    h: float = 1.0       # punishment one unit of transgression can absorb
    chi: int = 1         # conservation on (1) or off (0)


def punishment(p, q: ToyParams):
    if not q.chi or p <= 0:
        return 0.0
    # At p=s=1 there are no transgressions. Use the finite p->1
    # limit for a hypothetical rare transgressor, not a realized flow ratio.
    transgression = 1 - p * q.s
    return q.h if transgression <= 0 else min(q.s * p / transgression, q.h)


def absorbed(p, q: ToyParams):
    if not q.chi or p <= 0 or q.s <= 0:
        return 1.0
    return min(1.0, q.h * (1 - p * q.s) / (q.s * p))


def delta_w(p, q: ToyParams):
    """Fitness of superego agents minus id+ego agents at superego frequency p."""
    pi, phi = punishment(p, q), absorbed(p, q)
    return q.s * q.a * (q.c * (q.e + pi) - q.gamma * (1 - q.s) - q.chi * q.delta * (1 - phi))


def bookkeeping_delta_w(p, q: ToyParams):
    """The same quantity from explicit flows between types (a check on the formula)."""
    A = {"N": q.a, "S": (1 - q.s) * q.a}
    x = {"S": p, "N": 1 - p}
    T = x["N"] * A["N"] + x["S"] * A["S"]
    D = q.chi * q.s * q.a * p
    P = min(D, q.h * T) if q.chi else 0.0
    phi = P / D if D > 0 else 1.0
    pi = P / T if T > 0 else 0.0
    recv = {}
    for i in "SN":
        tot = 0.0
        for j in "SN":
            share = (q.e if i == j else 0.0) + (1 - q.e) * x[i]
            tot += x[j] * A[j] * share
        recv[i] = tot / x[i] if x[i] > 0 else 0.0
    WS = -q.c * recv["S"] - q.c * pi * A["S"] - q.gamma * q.s * A["S"] - q.chi * q.delta * (1 - phi) * q.s * q.a
    WN = -q.c * recv["N"] - q.c * pi * A["N"]
    return WS - WN


def equilibria(q: ToyParams, n=4000):
    """Interior frequencies where dW changes sign, with their stability."""
    ps = [(i + 0.5) / n for i in range(n)]
    vals = [delta_w(p, q) for p in ps]
    out = []
    for i in range(len(ps) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            kind = "stable" if vals[i] > 0 > vals[i + 1] else "threshold"
            out.append((round((ps[i] + ps[i + 1]) / 2, 3), kind))
    return out, vals[0], vals[-1]


def verdict(q: ToyParams):
    eq, low, high = equilibria(q)
    invades = low > 0
    resists = high > 0
    if invades and resists and not eq:
        text = "the superego spreads from any frequency and takes over"
    elif not invades and not resists and not eq:
        text = "the superego loses at every frequency"
    elif not invades and resists:
        thr = [p for p, k in eq if k == "threshold"]
        text = f"bistable: the superego loses below p = {thr[0]:.2f} and takes over above it" if thr else "bistable"
    elif not invades and not resists and eq:
        thr = [p for p, k in eq if k == "threshold"]
        st = [p for p, k in eq if k == "stable"]
        text = (f"the superego loses below p = {thr[0]:.2f}; above it, it rises to a stable mix at "
                f"p = {st[0]:.2f}, where id+ego agents persist as outlets") if thr and st else "mixed"
    elif invades and not resists:
        st = [p for p, k in eq if k == "stable"]
        text = f"the superego invades but stops at a stable mix at p = {st[0]:.2f}" if st else "mixed"
    else:
        text = "mixed"
    return {"invades": invades, "resists": resists, "equilibria": eq, "text": text}


# ======================================================================
# Toy 3 (TOY_MODEL.md, part 2): many bands.
#
# Toy 1 inside each band, plus:
#   outsiders as an outlet: blocked energy left after punishing transgressors
#     at home goes to outsiders, up to omega per superego agent; only the
#     rest dams up. A raid brings booty b per unit to the raider and draws
#     retaliation rho per unit onto the whole raiding band.
#   selection between bands (Price equation): the superego's share changes as
#     F * dWbar/dp  +  (1 - F) * dW_within,   with F the share of genetic
#     variance that lies between bands (island model: F = 1 / (1 + 2 n m)).
# ======================================================================

@dataclass
class Toy3Params(ToyParams):
    omega: float = 0.0   # outlet: aggression a superego agent can send to outsiders
    b: float = 0.0       # booty per unit of aggression sent to outsiders
    rho: float = 0.0     # retaliation the band receives per unit it sends
    F: float = 0.0       # share of variance between bands (0 = one band, toy 1)


def island_F(n, m):
    """Between-band share of variance in Wright's island model (one-parent transmission)."""
    return 1.0 / (1.0 + 2.0 * n * m)


def _flows3(p, q: Toy3Params):
    """Per superego agent: punished at home, sent to outsiders, dammed."""
    D = q.s * q.a
    T = q.a * (1 - p * q.s)
    if not q.chi or p <= 0:
        return 0.0, 0.0, 0.0
    home = min(D, q.h * T / p)
    rest = D - home
    out = min(rest, q.omega)
    return home, out, rest - out


def within3(p, q: Toy3Params):
    """Fitness of superego minus id+ego agents inside one band."""
    _, out, dam = _flows3(p, q)
    pi = punishment(p, q)
    return q.s * q.a * (q.c * (q.e + pi) - q.gamma * (1 - q.s)) - q.delta * dam + q.b * out


def band_mean3(p, q: Toy3Params):
    """Mean fitness of a band at superego share p (up to terms set by other bands)."""
    home, out, dam = _flows3(p, q)
    T = q.a * (1 - p * q.s)
    return (-q.c * (T + p * home) - p * q.gamma * q.s * (1 - q.s) * q.a
            - p * q.delta * dam + p * q.b * out - q.c * q.rho * p * out)


def bookkeeping_band_mean3(p, q: Toy3Params):
    """band_mean3 from explicit per-type fitness (a check on the formula)."""
    home, out, dam = _flows3(p, q)
    A = {"N": q.a, "S": (1 - q.s) * q.a}
    x = {"S": p, "N": 1 - p}
    T = x["N"] * A["N"] + x["S"] * A["S"]
    pi = (p * home) / T if T > 0 else 0.0
    recv = {}
    for i in "SN":
        tot = 0.0
        for j in "SN":
            share = (q.e if i == j else 0.0) + (1 - q.e) * x[i]
            tot += x[j] * A[j] * share
        recv[i] = tot / x[i] if x[i] > 0 else 0.0
    retal = q.c * q.rho * p * out                  # spread over the whole band
    WS = -q.c * recv["S"] - q.c * pi * A["S"] - q.gamma * q.s * A["S"] - q.delta * dam + q.b * out - retal
    WN = -q.c * recv["N"] - q.c * pi * A["N"] - retal
    return p * WS + (1 - p) * WN


def gradient3(p, q: Toy3Params, eps=1e-4):
    """Direction of selection on the superego's share (Price equation, up to p(1-p))."""
    lo, hi = max(1e-6, p - eps), min(1 - 1e-6, p + eps)
    slope = (band_mean3(hi, q) - band_mean3(lo, q)) / (hi - lo)
    return q.F * slope + (1 - q.F) * within3(p, q)


def verdict3(q: Toy3Params, n=2000):
    ps = [(i + 0.5) / n for i in range(n)]
    vals = [gradient3(p, q) for p in ps]
    eq = []
    for i in range(len(ps) - 1):
        if vals[i] * vals[i + 1] < 0:
            eq.append((round((ps[i] + ps[i + 1]) / 2, 2), "stable" if vals[i] > 0 > vals[i + 1] else "threshold"))
    invades, resists = vals[0] > 0, vals[-1] > 0
    thr = [x for x, k in eq if k == "threshold"]
    st = [x for x, k in eq if k == "stable"]
    if invades and resists and not eq:
        text = "spreads from any share and takes over"
    elif not invades and not resists and not eq:
        text = "loses at every share"
    elif not invades and resists:
        text = f"bistable: loses below {thr[0]:.2f}, takes over above it" if thr else "bistable"
    elif invades and not resists:
        text = f"invades, then settles in a stable mix at {st[0]:.2f}" if st else "invades but can't take over"
    else:
        text = (f"loses below {thr[0]:.2f}; above it rises to a stable mix at {st[0]:.2f}"
                if thr and st else "mixed")
    return {"invades": invades, "resists": resists, "equilibria": eq, "text": text,
            "rare": vals[0], "common": vals[-1]}
