"""The minimal core of the model (MODEL_BASIS.md, section 13, step 1).

One band of households. Each step (about a year):
  1. unpaired adults pair at random (lifelong pairs, random partner choice);
  2. drives build up: hunger in everyone, libido and aggression in adults;
  3. everyone forages a share of the food that regrows (children less, by dependence);
  4. adults act: attack, love act or sex, chosen by the ego with noise;
     the superego vetoes or charges anticipated guilt for attacks on protected targets;
  5. food in hand is eaten; what isn't eaten is lost (no stores in the core);
  6. undischarged libido and aggression dam up (conservation on) or vanish (off);
  7. deaths (age, hunger, injury, tension), then births.

With several bands (extension 9) each band holds a territory with its own food.
People meet only their own band, except in raids and when migrating. Between steps
4 and 5, bands raid; after births, small bands die out and large ones split into
empty territories. With one band all of this is inert and the run is the core.

Also a "contest" mode used only for the Hawk-Dove reduction test.
"""
import math
import random

from .params import Params

H_CAP = 6.0          # unmet hunger can't pile up beyond this
CATH_CAP = 200       # longest gap for which lazy cathexis decay is tabulated


class Agent:
    __slots__ = (
        "id", "female", "born", "alive", "hid", "band", "partner", "mother", "father",
        # inherited traits
        "lib", "hun", "agg", "ego", "has_se", "se", "rad",
        "se_g", "rad_g", "se_c", "rad_c",   # genetic and cultural parts of the superego (se, rad = expressed)
        # states
        "L", "A", "H", "G", "health", "food", "gap", "ptop", "score",
        "wfrac",          # share of current wounds inflicted by other bands (for counting war deaths)
        # relationships: other id -> [libidinal, aggressive, last update step]
        "cath",
        # agents for whom this agent is a legitimate target: id -> until step
        "legit_by",
    )

    def __init__(self, aid, female, born):
        self.id, self.female, self.born = aid, female, born
        self.alive = True
        self.hid = None
        self.band = 0
        self.partner = None
        self.mother = self.father = None
        self.L = self.A = self.H = self.G = 0.0
        self.health = 1.0
        self.wfrac = 0.0
        self.food = 0.0
        self.gap = 0
        self.ptop = 0.0
        self.score = 0.0
        self.cath = {}
        self.legit_by = {}


class Window:
    """Event counters for one recording window."""
    NAMES = (
        "steps", "attacks", "att_S", "att_N", "att_household", "att_band", "att_child",
        "transg", "transg_S", "transg_N", "punish", "punish_by_S", "vetoes", "breakthroughs",
        "nonprimary", "love", "gift_child", "sex", "births", "d_age", "d_hunger",
        "d_injury", "d_stress", "d_child", "kin_kills",
        "att_out", "raids", "raiders", "raiders_S", "raid_kills", "migrants", "fissions", "extinctions",
        "d_war", "band_steps", "d_war_adult", "d_adult",
    )

    def __init__(self):
        for n in self.NAMES:
            setattr(self, n, 0)


def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


class Simulation:
    def __new__(cls, prm, seed=0, mode="core"):
        if (cls is Simulation and getattr(prm, "fusion", 0) > 0
                and (prm.init_binding > 0 or prm.binding_mut_sd > 0
                     or (not prm.defusion_coupled and prm.defusion > 0))):
            from .fusion import FusionSimulation
            return object.__new__(FusionSimulation)
        return object.__new__(cls)

    def __init__(self, prm: Params, seed=0, mode="core"):
        self.p = prm
        self.rng = random.Random(seed)
        self.mode = mode
        self.t = 0
        self.agents = {}
        self.households = {}
        self.next_id = 0
        self.next_hid = 0
        self.se_on = bool(prm.superego_effects)
        self.decay = [(1.0 - prm.cath_decay) ** k for k in range(CATH_CAP + 1)]
        self.w = Window()
        self.history = []
        self.newborns = []
        self.pool = []
        self.guilt_drops = 0          # used by the reduction checks
        self.observer = None          # passive demographic and harm measurements
        self.rec = None               # optional Recorder (psique/record.py), for the viewer
        self.multi = prm.n_bands > 1
        nb = prm.n_bands
        self.bpool = {}
        self.grudge = [[0.0] * nb for _ in range(nb)]      # grudge[victim band][raiding band]
        self.conflict_until = [-1] * nb
        self._found()
        self.history.append(self.snapshot())

    # ------------------------------------------------------------------ setup
    def _new_household(self):
        self.next_hid += 1
        self.households[self.next_hid] = set()
        return self.next_hid

    def _move(self, a, hid):
        if a.hid is not None:
            old = self.households.get(a.hid)
            if old is not None:
                old.discard(a.id)
                if not old:
                    del self.households[a.hid]
        a.hid = hid
        self.households[hid].add(a.id)

    def _founding_band_count(self):
        return self.p.n_bands

    def _found(self):
        p, rng = self.p, self.rng
        founders = []
        for band, _ in [(b, i) for b in range(self._founding_band_count()) for i in range(p.init_pop)]:
            age = rng.randint(p.maturity, p.maturity + 25)
            a = Agent(self.next_id, rng.random() < 0.5, -age)
            self.next_id += 1
            sd = p.mut_sd
            a.lib = max(0.0, p.init_libido + rng.gauss(0, sd))
            a.hun = max(0.0, p.init_hunger + rng.gauss(0, sd))
            a.agg = max(0.0, p.init_aggression + rng.gauss(0, sd))
            a.ego = clip(p.init_ego + rng.gauss(0, sd), 0, 1)
            a.se = clip(p.init_strength + rng.gauss(0, sd), 0, 1)
            a.rad = clip(p.init_radius + rng.gauss(0, sd), 0, 1)
            a.has_se = False
            a.se_g, a.rad_g = a.se, a.rad            # founders: no tradition yet
            a.se_c, a.rad_c = a.se, a.rad
            a.band = band
            self.agents[a.id] = a
            self._move(a, self._new_household())
            founders.append(a)
        # Same random draws whatever init_superego is, so a run with a neutral
        # marker follows exactly the same path as a run without one.
        rng.shuffle(founders)
        n_se = round(p.init_superego * len(founders))
        for a in founders[:n_se]:
            a.has_se = True

    # ------------------------------------------------------------- relationships
    def _cath(self, a, oid):
        e = a.cath.get(oid)
        if e is None:
            return 0.0, 0.0
        dt = self.t - e[2]
        if dt:
            f = self.decay[dt] if dt <= CATH_CAP else 0.0
            e[0] *= f
            e[1] *= f
            e[2] = self.t
        return e[0], e[1]

    def _add_cath(self, a, oid, dlib, dagg):
        e = a.cath.get(oid)
        if e is None:
            a.cath[oid] = [dlib, dagg, self.t]
        else:
            self._cath(a, oid)
            e[0] += dlib
            e[1] += dagg

    def _prune(self):
        alive = self.agents
        t = self.t
        for a in alive.values():
            if a.cath:
                for k in [k for k in a.cath if k not in alive]:
                    del a.cath[k]
            if a.legit_by:
                for k in [k for k, u in a.legit_by.items() if u < t or k not in alive]:
                    del a.legit_by[k]

    # ----------------------------------------------------------------- helpers
    def age(self, a):
        return self.t - a.born

    def is_adult(self, a):
        return self.t - a.born >= self.p.maturity

    def dependence(self, a):
        age = self.t - a.born
        m = self.p.maturity
        if age >= m:
            return 0.0
        return self.p.child_dep * (1.0 - age / m)

    def legit_for(self, target, actor):
        """True if `target` is a legitimate target for `actor` (protection lifted)."""
        return target.legit_by.get(actor.id, -1) >= self.t

    def protection(self, a, o):
        """How strongly a's superego protects o (0..1). Ignores the presence gene."""
        if self.legit_for(o, a):
            return 0.0
        d = 0 if o.hid == a.hid else (1 if o.band == a.band else 2)
        v = 3.0 * a.rad - d
        return 0.0 if v <= 0 else (1.0 if v >= 1 else v)

    def pull_aggression(self, a, o, displaced=False):
        """How strongly o draws a's aggression.

        Direct aggression follows grudges, plus significance only through
        ambivalence. Displaced aggression (after the primary target was blocked)
        goes mainly onto significant others (the owner's position, section 17).
        """
        p = self.p
        lib, agg = self._cath(a, o.id)
        sig_weight = 1.0 if o.hid == a.hid else p.friendship
        sig = lib + agg
        w = p.displace_w if displaced else p.ambivalence_w
        return p.pull_base + p.hostility_w * agg / (1 + agg) + w * sig_weight * sig / (1 + sig)

    def pull_love(self, a, o):
        p = self.p
        lib, _ = self._cath(a, o.id)
        base = 1.0 if o.hid == a.hid else 0.3
        need = 0.0
        if self.t - o.born < p.maturity:
            need = o.H - o.food
            if need < 0:
                need = 0.0
        return base + lib / (1 + lib) + p.care_w * need

    def present(self, a):
        """Who is around a this step: its household, plus a few band-mates."""
        p, rng, agents = self.p, self.rng, self.agents
        pres = [agents[i] for i in self.households[a.hid] if i != a.id]
        pool = self.bpool.get(a.band, self.pool) if self.multi else self.pool
        for _ in range(p.k_band):
            cand = None
            if a.cath and rng.random() < p.cath_pull:
                keys = list(a.cath)
                best, best_v = None, -1.0
                for k in rng.sample(keys, min(3, len(keys))):
                    o = agents.get(k)
                    if o is None or o.hid == a.hid or o.band != a.band:
                        continue
                    lib, agg = self._cath(a, k)
                    if lib + agg > best_v:
                        best, best_v = o, lib + agg
                cand = best
            if cand is None and pool:
                o = pool[rng.randrange(len(pool))]
                if o.alive and o is not a and o.hid != a.hid:
                    cand = o
            if cand is not None and cand not in pres:
                pres.append(cand)
        return pres

    def choose_nested(self, groups):
        """Two-level logit: first the kind of act, then the target.

        Choosing among all (act, target) pairs at once would favour whichever
        act has the most targets. Here the noise picks the kind of act from the
        best option of each kind, then the target within it.
        """
        kinds = [g for g in groups if g]
        best = [max(u for u, _ in g) for g in kinds]
        g = kinds[self.choose(best)]
        return g[self.choose([u for u, _ in g])][1]

    def choose(self, utils):
        """Logit choice with temperature `noise`; noise 0 = argmax (psychic determinism)."""
        tau = self.p.noise
        m = max(utils)
        if tau <= 0:
            best = [i for i, u in enumerate(utils) if u == m]
            return best[0] if len(best) == 1 else self.rng.choice(best)
        ws = [math.exp((u - m) / tau) for u in utils]
        r = self.rng.random() * sum(ws)
        acc = 0.0
        for i, w in enumerate(ws):
            acc += w
            if r <= acc:
                return i
        return len(ws) - 1

    def tension(self, a):
        return a.L + a.A + a.G

    def baseline_hazard(self, age):
        """Illness, accidents and ageing: a Siler curve (high in infancy, low in
        adulthood, rising in old age), as fitted to hunter-gatherers by Gurven & Kaplan (2007)."""
        p = self.p
        return (p.m_infant * math.exp(-p.m_infant_fall * age) + p.m_adult
                + p.m_old * math.exp(p.m_old_rise * age))

    def add_aggression(self, a, amount):
        a.A += amount

    def attack_discharge(self, a, o, amount):
        a.A = a.A - amount if a.A > amount else 0.0

    def wish_guilt(self, a):
        return self.p.guilt_wish * a.se * a.A * a.ptop

    def raid_pressure(self, a):
        return a.A

    # ------------------------------------------------------------------- acts
    def _choice_protection(self, actor, target):
        return self.protection(actor, target)

    def _veto_protection(self, actor, target, protection):
        return protection

    def _guilt_protection(self, actor, target, protection):
        return protection

    def _discount_retaliation_risk(self, actor, target):
        return self.legit_for(target, actor)

    def _attack_utility(self, a, o, aggr_value, pres, se_act, shortfall):
        """The ego's valuation of attacking o; None if the superego vetoes it."""
        p = self.p
        taken = p.snatch * o.food
        v = aggr_value + a.hun * p.hunger_w * (taken if taken < shortfall else shortfall)
        if self._discount_retaliation_risk(a, o):
            danger = p.w_victim
        else:
            kin = 0
            for x in pres:
                if x is not o and x.hid == o.hid:
                    kin += 1
            danger = p.w_victim + p.w_kin * kin + (p.w_band if p.n_witness else 0.0)
        u = v - a.ego * p.danger_scale * danger
        if se_act:
            prot = self._choice_protection(a, o)
            if prot > 0:
                pv = p.veto * a.se * self._veto_protection(a, o, prot)
                if pv > 0 and self.rng.random() < pv:      # the categorical "Thou shalt"
                    if u > 0:
                        self.w.vetoes += 1
                    return None
                harm = 1.0 + p.food_weight * taken
                guilt_protection = self._guilt_protection(a, o, prot)
                u -= (1.0 - p.veto) * p.guilt_deed * a.se * guilt_protection * harm   # moral anxiety
        return u

    def _choose_social_action(self, a, present, primary, primary_drive, shortfall, groups):
        return self.choose_nested(groups)

    def act(self, a):
        p, rng, t = self.p, self.rng, self.t
        pres = self.present(a)
        if not pres:
            return
        se_act = self.se_on and a.has_se
        # in-group/out-group rule: during conflict, aggression at home eases and love grows
        cf = p.conflict_rule if (self.multi and t <= self.conflict_until[a.band]) else 0.0
        pulls = [self.pull_aggression(a, o) for o in pres]
        top = max(pulls)
        best = [k for k, v in enumerate(pulls) if v == top]
        primary = pres[best[0] if len(best) == 1 else rng.choice(best)]
        a.ptop = self.protection(a, primary) if se_act else 0.0

        if p.conservation:
            # a strong ego bears more pressure before it breaks (reality principle)
            tol = (1.0 - p.ego_tie) + p.ego_tie * 2.0 * a.ego
            if a.A >= p.break_A * tol:                 # breakthrough (route 0)
                self.w.breakthroughs += 1
                self.attack(a, primary, primary=True, forced=True)
                return
            if a.L >= p.break_L * tol:
                pl = [self.pull_love(a, o) for o in pres]
                self.love(a, pres[max(range(len(pres)), key=pl.__getitem__)])
                return

        shortfall = a.H - a.food
        if shortfall < 0:
            shortfall = 0.0
        rest, attacks, loves, sexes = [(0.0, None)], [], [], []

        # aggression aims at its primary object; it changes object only if blocked
        primary_drive = a.A * top * (1.0 - cf)
        u_primary = self._attack_utility(a, primary, primary_drive, pres, se_act, shortfall)
        blocked = u_primary is None or u_primary <= 0
        if u_primary is not None:
            attacks.append((u_primary, ("A", primary, True)))
        for o in pres:
            if o is primary:
                continue
            aggr = p.route1 * a.A * (1.0 - cf) * self.pull_aggression(a, o, displaced=True) if blocked else 0.0
            u = self._attack_utility(a, o, aggr, pres, se_act, shortfall)
            if u is not None:
                attacks.append((u, ("A", o, False)))
        for o in pres:
            gift = 0.0
            need = o.H - o.food
            if need > 0 and a.food > 0:
                gift = min(a.food, p.gift, need)
            after = a.H - (a.food - gift)
            extra = (after if after > 0 else 0.0) - shortfall
            u = a.L * p.love_w * (1.0 + cf) * self.pull_love(a, o) - a.ego * a.hun * p.hunger_w * extra
            loves.append((u, ("L", o, gift)))
        mate = a.partner
        if mate is not None and mate.hid == a.hid and mate.alive:
            sexes.append((a.L * p.sex_w, ("S", mate, None)))

        choice = self._choose_social_action(a, pres, primary, primary_drive, shortfall,
                                            (rest, attacks, loves, sexes))
        if choice is None:
            return
        kind, o, extra = choice
        if kind == "A":
            self.attack(a, o, primary=extra)
        elif kind == "L":
            self.love(a, o, extra)
        else:
            self.sex(a, o)

    def attack(self, a, o, primary=True, forced=False, raid=False):
        p, w, t = self.p, self.w, self.t
        legit = self.legit_for(o, a)
        if self.observer is not None:
            before_health, before_A = o.health, a.A
        dmg = p.dmg
        if self.multi:                      # keep track of how much of o's wounds come from war
            war = o.band != a.band
            if war:
                dmg = p.dmg * p.raid_lethality
            lost = 1.0 - o.health
            o.wfrac = (o.wfrac * lost + (dmg if war else 0.0)) / (lost + dmg) if lost + dmg > 0 else 0.0
        o.health -= dmg
        taken = p.snatch * o.food
        o.food -= taken
        a.food += taken
        harm = 1.0 + p.food_weight * taken
        d = p.discharge * harm
        self.attack_discharge(a, o, d)
        if self.observer is not None:
            self.observer.attack(a, o, before_health, dmg, taken, before_A - a.A,
                                 legit, forced, raid, getattr(self, "_escape_actor", None) == a.id)
        w.attacks += 1
        if a.has_se:
            w.att_S += 1
        else:
            w.att_N += 1
        if o.hid == a.hid:
            w.att_household += 1
        elif o.band == a.band:
            w.att_band += 1
        else:
            w.att_out += 1
        if t - o.born < p.maturity:
            w.att_child += 1
        if not primary:
            w.nonprimary += 1
        self._add_cath(o, a.id, 0.0, p.w_victim * harm)       # the victim resents
        if self.rec is not None:
            self.rec.attack(a.id, o.id, legit, forced)
        if legit:
            w.punish += 1
            if a.has_se:
                w.punish_by_S += 1
        else:
            w.transg += 1
            if a.has_se:
                w.transg_S += 1
            else:
                w.transg_N += 1
            if self.se_on and a.has_se:
                a.G += p.guilt_deed * a.se * self.protection(a, o) * harm
            until = t + p.legit_time
            lb = a.legit_by
            if p.w_victim > 0:
                lb[o.id] = until
            if p.w_kin > 0:
                for i in self.households.get(o.hid, ()):
                    if i != a.id and i != o.id:
                        lb[i] = until
                        self._add_cath(self.agents[i], a.id, 0.0, p.w_kin * harm)
            pool = self.bpool.get(o.band, self.pool) if self.multi else self.pool
            if p.w_band > 0 and pool:
                rng = self.rng
                for _ in range(p.n_witness):
                    x = pool[rng.randrange(len(pool))]
                    if x.alive and x is not a and x is not o and x.hid != o.hid:
                        lb[x.id] = until
                        self._add_cath(x, a.id, 0.0, p.w_band * harm)
        if o.health <= 0 and o.alive:
            if o.hid == a.hid:
                w.kin_kills += 1
            if raid:
                w.raid_kills += 1
            self.die(o, "injury")

    def love(self, a, o, gift=None):
        p = self.p
        if gift is None:
            need = o.H - o.food
            gift = min(a.food, p.gift, need) if need > 0 and a.food > 0 else 0.0
        if gift > 0:
            a.food -= gift
            o.food += gift
            if self.t - o.born < p.maturity:
                self.w.gift_child += gift
        if self.observer is not None:
            self.observer.love(a, o, gift, min(a.L, p.love_discharge))
        a.L = a.L - p.love_discharge if a.L > p.love_discharge else 0.0
        if self.rec is not None:
            self.rec.love(a.id, o.id, gift > 0)
        self._add_cath(o, a.id, 0.3, 0.0)
        self._add_cath(a, o.id, 0.15, 0.0)
        self.w.love += 1

    def sex(self, a, b):
        p, t = self.p, self.t
        if self.observer is not None:
            self.observer.sex(a, b, min(a.L, p.sex_discharge),
                              min(b.L, 0.5 * p.sex_discharge))
        a.L = a.L - p.sex_discharge if a.L > p.sex_discharge else 0.0
        half = 0.5 * p.sex_discharge
        b.L = b.L - half if b.L > half else 0.0
        self.w.sex += 1
        if self.rec is not None:
            self.rec.sex(a.id, b.id)
        mom, dad = (a, b) if a.female else (b, a)
        if mom.gap > t or t - mom.born > p.fertile_until or t - mom.born < p.fertile_from:
            return
        f = 1.0 - p.stress_fert * 0.5 * (self.tension(mom) + self.tension(dad))
        hungry = mom.H - mom.food
        if hungry > 0:
            f *= max(0.0, 1.0 - p.fert_hunger * hungry)        # energetic stress
        f *= min(mom.health, dad.health)
        if f > 0 and self.rng.random() < p.conceive * f:
            self.newborns.append((mom, dad))
            mom.gap = t + p.birth_gap + 1

    # ------------------------------------------------------------- demography
    def pairing(self, adults):
        rng = self.rng
        free_f = [a for a in adults if a.alive and a.partner is None and a.female]
        free_m = [a for a in adults if a.alive and a.partner is None and not a.female]
        rng.shuffle(free_f)
        rng.shuffle(free_m)
        for f, m in zip(free_f, free_m):
            if rng.random() < self.p.pair_rate:
                self.pair(f, m)

    def pair(self, f, m):
        hid = self._new_household()
        movers = []
        for parent in (f, m):
            for i in list(self.households.get(parent.hid, ())):
                c = self.agents[i]
                if c is not parent and (c.mother is parent or c.father is parent) and not self.is_adult(c):
                    movers.append(c)
        for x in [f, m] + movers:
            self._move(x, hid)
        f.partner, m.partner = m, f
        if self.rec is not None:
            self.rec.pair(f.id, m.id, hid)
        self._add_cath(f, m.id, 1.0, 0.0)
        self._add_cath(m, f.id, 1.0, 0.0)

    def die(self, a, cause):
        if not a.alive:
            return
        if self.observer is not None:
            self.observer.death(a, cause)
        a.alive = False
        w = self.w
        setattr(w, "d_" + cause, getattr(w, "d_" + cause) + 1)
        adult = self.t - a.born >= self.p.maturity
        if adult:
            w.d_adult += 1
        if cause == "injury" and a.wfrac >= 0.5:
            w.d_war += 1
            if adult:
                w.d_war_adult += 1
        if self.rec is not None:
            self.rec.death(a.id, cause)
        if self.t - a.born < self.p.maturity:
            w.d_child += 1
        hh = self.households.get(a.hid)
        if hh is not None:
            hh.discard(a.id)
            if not hh:
                del self.households[a.hid]
        if a.partner is not None:
            a.partner.partner = None
            a.partner = None
        self.agents.pop(a.id, None)

    def _inherit_from(self, child, source):
        """Optional extension state transmitted by the core parent draw."""

    def birth(self, mom, dad):
        p, rng = self.p, self.rng
        c = Agent(self.next_id, rng.random() < 0.5, self.t)
        self.next_id += 1
        sd = p.mut_sd
        c.lib = max(0.0, 0.5 * (mom.lib + dad.lib) + rng.gauss(0, sd))
        c.hun = max(0.0, 0.5 * (mom.hun + dad.hun) + rng.gauss(0, sd))
        c.agg = max(0.0, 0.5 * (mom.agg + dad.agg) + rng.gauss(0, sd))
        c.ego = clip(0.5 * (mom.ego + dad.ego) + rng.gauss(0, sd), 0, 1)
        c.se_g = clip(0.5 * (mom.se_g + dad.se_g) + rng.gauss(0, sd), 0, 1)
        c.rad_g = clip(0.5 * (mom.rad_g + dad.rad_g) + rng.gauss(0, sd), 0, 1)
        source = mom if rng.random() < 0.5 else dad
        c.has_se = source.has_se
        mutated = rng.random() < p.flip
        if mutated:
            c.has_se = not c.has_se
        c.se, c.rad = c.se_g, c.rad_g
        c.se_c, c.rad_c = c.se_g, c.rad_g
        c.mother, c.father = mom, dad
        self._inherit_from(c, source)
        c.band = mom.band                    # copying must use the child's own band
        if p.culture > 0 and c.has_se and self.se_on:
            # A neutral marker must not change the random stream through copying.
            self.enculturate(c, mom, dad)
        self.agents[c.id] = c
        if self.rec is not None:
            self.rec.register(c)
        hid = mom.hid if mom.alive else self._new_household()
        self._move(c, hid)
        for i in self.households[hid]:
            if i == c.id:
                continue
            x = self.agents[i]
            strength = 1.0 if x is mom or x is dad else 0.3
            self._add_cath(x, c.id, strength, 0.0)
            self._add_cath(c, x.id, strength, 0.0)
        self.w.births += 1
        if self.observer is not None:
            self.observer.birth(c, mom, dad, source, mutated)

    def enculturate(self, c, mom, dad):
        """The cultural part of a new superego (MODEL_BASIS.md, section 7): copied from
        the parents' superego (vertical) and from loved adults of the band (oblique)."""
        p, rng = self.p, self.rng
        parts = []
        parents = [x for x in (mom, dad) if x.has_se]
        if parents and p.parent_share > 0:
            parts.append((p.parent_share, sum(x.se for x in parents) / len(parents),
                          sum(x.rad for x in parents) / len(parents)))
        if p.parent_share < 1:
            pool = self.bpool.get(c.band, self.pool) if self.multi else self.pool
            mat = p.maturity
            models = [x for x in pool if x.alive and x.has_se and x is not mom and x is not dad
                      and self.t - x.born >= mat and x.band == c.band]
            if models:
                home = [self.agents[i] for i in self.households.get(mom.hid, ()) if i != c.id]
                weights = []
                for m in models:
                    love = 0.0
                    for h in home:
                        love += self._cath(h, m.id)[0]
                    weights.append((1.0 - p.love_copy) + p.love_copy * love)
                total = sum(weights)
                chosen = []
                for _ in range(p.copy_models):
                    if total <= 0:
                        chosen.append(models[rng.randrange(len(models))])
                        continue
                    r = rng.random() * total
                    pick = models[-1]
                    for m, w in zip(models, weights):
                        r -= w
                        if r <= 0:
                            pick = m
                            break
                    chosen.append(pick)
                parts.append((1.0 - p.parent_share, sum(x.se for x in chosen) / len(chosen),
                              sum(x.rad for x in chosen) / len(chosen)))
        if not parts:
            return
        wsum = sum(w for w, _, _ in parts)
        c.se_c = clip(sum(w * v for w, v, _ in parts) / wsum + rng.gauss(0, p.copy_sd), 0, 1)
        c.rad_c = clip(sum(w * v for w, _, v in parts) / wsum + rng.gauss(0, p.copy_sd), 0, 1)
        k = p.culture
        c.se = clip((1 - k) * c.se_g + k * c.se_c, 0, 1)
        c.rad = clip((1 - k) * c.rad_g + k * c.rad_c, 0, 1)

    def deaths(self, agents):
        p, rng, t = self.p, self.rng, self.t
        for a in agents:
            if not a.alive:
                continue
            age = t - a.born
            if age >= p.max_age:
                self.die(a, "age")
                continue
            h_age = self.baseline_hazard(age)
            h_hun = (p.starve_child if age < p.maturity else p.starve_k) * a.H
            h_inj = p.injury_k * (1.0 - a.health)
            h_str = p.stress_cost * self.tension(a)
            h = h_age + h_hun + h_inj + h_str
            draw = rng.random()
            if draw < h:
                # Reuse the mortality draw: survival and the random stream stay
                # unchanged, while causes follow their shares of the total hazard.
                cause_draw = draw * max(1.0, h)
                if cause_draw < h_age:
                    cause = "age"
                elif cause_draw < h_age + h_hun:
                    cause = "hunger"
                elif cause_draw < h_age + h_hun + h_inj:
                    cause = "injury"
                else:
                    cause = "stress"
                self.die(a, cause)

    # ------------------------------------------------------------------- step
    def step(self):
        p, rng = self.p, self.rng
        agents = list(self.agents.values())
        mat, t = p.maturity, self.t
        adults = [a for a in agents if t - a.born >= mat]
        self.pool = agents
        if self.multi:
            # Exposure is measured at the start of the social/raid phase, before
            # deaths, dispersal and fission can change the number of occupied bands.
            self.w.band_steps += len({a.band for a in agents})
            self.migrate(adults)
            self.bpool = {}
            for a in agents:
                self.bpool.setdefault(a.band, []).append(a)
            by_band = {}
            for a in adults:
                by_band.setdefault(a.band, []).append(a)
            for b in sorted(by_band):
                self.pairing(by_band[b])
        else:
            self.pairing(adults)

        lr, ar = p.libido_rate, p.aggression_rate
        for a in agents:
            a.H = min(H_CAP, a.H + 1.0)
        for a in adults:
            a.L += lr * a.lib
            self.add_aggression(a, ar * a.agg)

        units = [1.0 - self.dependence(a) for a in agents]
        if self.multi:                                   # each territory feeds its own band
            totals = {}
            for a, u in zip(agents, units):
                totals[a.band] = totals.get(a.band, 0.0) + u
            rations = {b: (min(1.5, p.K / tot) if tot > 0 else 0.0) for b, tot in totals.items()}
            for a, u in zip(agents, units):
                a.food = rations[a.band] * u
        else:
            total = sum(units)
            ration = min(1.5, p.K / total) if total > 0 else 0.0
            for a, u in zip(agents, units):
                a.food = ration * u

        order = adults[:]
        for _ in range(p.n_acts):
            rng.shuffle(order)
            for a in order:
                if a.alive:
                    self.act(a)

        if self.multi and p.raids > 0:
            self.raid_phase(adults)

        for a in agents:
            if a.alive:
                eat = a.food if a.food < a.H else a.H
                a.H -= eat
                a.food = 0.0

        for a in adults:
            if not a.alive:
                continue
            if p.conservation:
                if self.se_on and a.has_se and a.A > 0 and p.guilt_wish > 0:
                    a.G += self.wish_guilt(a)
            else:
                a.A = 0.0                 # blocked energy simply vanishes
                a.L = 0.0
            before = a.G
            a.G *= (1.0 - p.guilt_fade)
            if a.G < before:
                self.guilt_drops += 1
        for a in agents:
            if a.alive and a.health < 1.0:
                a.health += p.heal * (1.0 - a.health)
                if self.observer is not None:
                    self.observer.heal(a.id, p.heal)

        self.deaths(agents)
        for mom, dad in self.newborns:
            if mom.alive:
                self.birth(mom, dad)
        self.newborns = []
        if self.multi:
            self.band_dynamics()
            for row in self.grudge:
                for j in range(len(row)):
                    row[j] *= 0.9

    # ------------------------------------------------------------------ bands
    def migrate(self, adults):
        """Unpaired adults without dependent children move to another band (mostly to find a mate)."""
        p, rng = self.p, self.rng
        if p.migration <= 0:
            return
        bands = sorted({a.band for a in self.agents.values()})
        if len(bands) < 2:
            return
        for a in adults:
            if not a.alive or a.partner is not None or rng.random() >= p.migration:
                continue
            if any((c.mother is a or c.father is a) and not self.is_adult(c)
                   for c in (self.agents[i] for i in self.households[a.hid] if i != a.id)):
                continue
            a.band = rng.choice([b for b in bands if b != a.band])
            self._move(a, self._new_household())
            self.w.migrants += 1

    def outsider_protection(self, a):
        """How strongly a's superego protects people of other bands (social distance 2)."""
        if not (self.se_on and a.has_se):
            return 0.0
        v = 3.0 * a.rad - 2.0
        return 0.0 if v <= 0 else (1.0 if v >= 1 else v)

    def raid_phase(self, adults):
        """A band raids when enough members want to: dammed aggression that the
        superego doesn't forbid against outsiders, weighed by the ego against the
        risk of being struck back (MODEL_BASIS.md, section 8.2)."""
        p, rng, t = self.p, self.rng, self.t
        by_band = {}
        for a in adults:
            if a.alive:
                by_band.setdefault(a.band, []).append(a)
        bands = sorted(b for b in self.bpool if any(x.alive for x in self.bpool[b]))
        if len(bands) < 2:
            return
        for b in sorted(by_band):
            members = [a for a in by_band[b] if a.alive]
            if not members:
                continue
            boost = 1.0 + (p.conflict_rule if t <= self.conflict_until[b] else 0.0)
            willing = [a for a in members
                       if self.raid_pressure(a) * boost * (1.0 - self.outsider_protection(a))
                       - a.ego * p.danger_scale * p.raid_danger > p.raid_will]
            if not willing or len(willing) < p.raid_quorum * len(members) or rng.random() >= p.raids:
                continue
            others = [c for c in bands if c != b]
            weights = [1.0 + self.grudge[b][c] for c in others]          # revenge picks the target
            r = rng.random() * sum(weights)
            target = others[-1]
            for c, wgt in zip(others, weights):
                r -= wgt
                if r <= 0:
                    target = c
                    break
            self.w.raids += 1
            self.w.raiders += len(willing)
            self.w.raiders_S += sum(1 for a in willing if a.has_se)
            for a in willing:
                victims = [x for x in self.bpool[target] if x.alive]
                if not victims or not a.alive:
                    break
                self.attack(a, victims[rng.randrange(len(victims))], primary=True, raid=True)
                if a.alive and rng.random() < p.raid_defense:
                    defenders = [x for x in victims if x.alive and self.is_adult(x)]
                    if defenders:
                        self.attack(defenders[rng.randrange(len(defenders))], a, primary=True, raid=True)
            self.grudge[target][b] += len(willing)
            self.conflict_until[b] = self.conflict_until[target] = t + p.conflict_time

    def _record_fission(self, donor, new_band):
        """Optional transition observer for a fission that moved households."""

    def band_dynamics(self):
        """Small bands die out (their households join other bands); a large band
        may split into an empty territory."""
        p, rng = self.p, self.rng
        members = {}
        for a in self.agents.values():
            members.setdefault(a.band, []).append(a)
        if p.band_min > 0:
            for b in sorted(members):
                ms = members[b]
                if not ms or len(ms) >= p.band_min:
                    continue
                others = [c for c in sorted(members) if c != b and len(members[c]) >= p.band_min]
                if not others:
                    continue
                for h in sorted({a.hid for a in ms}):
                    target = others[rng.randrange(len(others))]
                    for i in list(self.households.get(h, ())):
                        self.agents[i].band = target
                        members[target].append(self.agents[i])
                members[b] = []
                self._reset_band(b)
                self.w.extinctions += 1
        if p.fission > 0:
            empty = [b for b in range(p.n_bands) if not members.get(b)]
            if empty and rng.random() < p.fission:
                donors = [b for b in sorted(members) if len(members[b]) >= 2 * max(1, p.band_min)]
                if donors:
                    r = rng.random() * sum(len(members[b]) for b in donors)
                    donor = donors[-1]
                    for b in donors:
                        r -= len(members[b])
                        if r <= 0:
                            donor = b
                            break
                    hhs = sorted({a.hid for a in members[donor]})
                    rng.shuffle(hhs)
                    new = empty[rng.randrange(len(empty))]
                    self._reset_band(new)
                    for h in hhs[: len(hhs) // 2]:
                        for i in list(self.households.get(h, ())):
                            self.agents[i].band = new
                    if len(hhs) >= 2:
                        self._record_fission(donor, new)
                    self.w.fissions += 1

    def _reset_band(self, b):
        for row in self.grudge:
            row[b] = 0.0
        self.grudge[b] = [0.0] * len(self.grudge[b])
        self.conflict_until[b] = -1

    def step_contest(self):
        """Hawk-Dove reduction test: aggression strength = probability of attacking."""
        p, rng = self.p, self.rng
        agents = list(self.agents.values())
        t = self.t
        adults = [a for a in agents if t - a.born >= p.maturity]
        self.pool = agents
        self.pairing(adults)
        V, C = p.hd_V, p.hd_C
        order = adults[:]
        rng.shuffle(order)
        for a in order:
            a.score = 0.0
        for i in range(0, len(order) - 1, 2):
            x, y = order[i], order[i + 1]
            hx = rng.random() < clip(x.agg, 0, 1)
            hy = rng.random() < clip(y.agg, 0, 1)
            if hx and hy:
                x.score, y.score = (V, -C) if rng.random() < 0.5 else (-C, V)
                self.w.attacks += 2
            elif hx:
                x.score, y.score = V, 0.0
                self.w.attacks += 1
            elif hy:
                x.score, y.score = 0.0, V
                self.w.attacks += 1
            else:
                x.score = y.score = V / 2
        crowd = max(0.0, 1.0 - len(agents) / p.K)
        scale = 2.0 * max(C, V, 1e-9)
        for f in adults:
            m = f.partner
            if not f.female or m is None or f.gap > t:
                continue
            fert = p.hd_fert * max(0.0, 1.0 + (f.score + m.score) / scale) * crowd
            if rng.random() < fert:
                self.newborns.append((f, m))
                f.gap = t + p.birth_gap + 1
        for a in agents:
            age = t - a.born
            if age >= p.max_age:
                self.die(a, "age")
            elif rng.random() < self.baseline_hazard(age):
                self.die(a, "age")
        for mom, dad in self.newborns:
            if mom.alive:
                self.birth(mom, dad)
        self.newborns = []

    # -------------------------------------------------------------------- run
    def advance(self):
        if self.observer is not None:
            self.observer.begin_year()
        (self.step_contest if self.mode == "contest" else self.step)()
        self.t += 1
        self.w.steps += 1
        if self.observer is not None:
            self.observer.end_year()
        if self.rec is not None:
            self.rec.frame(self)
        if self.t % 50 == 0:
            self._prune()
        if self.t % self.p.record_every == 0:
            self.history.append(self.snapshot())

    def run(self, steps=None):
        steps = self.p.steps if steps is None else steps
        for _ in range(steps):
            if not self.agents:
                break
            self.advance()
        if not self.history or self.history[-1]["t"] != self.t:
            self.history.append(self.snapshot())
        return self.history

    # --------------------------------------------------------------- records
    def snapshot(self):
        t, mat = self.t, self.p.maturity
        ags = list(self.agents.values())
        n = len(ags)
        adults = [a for a in ags if t - a.born >= mat]
        S = [a for a in adults if a.has_se]
        N_ = [a for a in adults if not a.has_se]
        w = self.w
        steps = max(1, w.steps)
        n_ad = max(1, len(adults))

        def mean(xs):
            return sum(xs) / len(xs) if xs else float("nan")

        rec = {
            "t": t,
            "N": n,
            "adults": len(adults),
            "households": len(self.households),
            "freq_se": (sum(1 for a in ags if a.has_se) / n) if n else float("nan"),
            "strength": mean([a.se for a in ags if a.has_se]),
            "strength_gene": mean([a.se_g for a in ags if a.has_se]),
            "strength_culture": mean([a.se_c for a in ags if a.has_se]),
            "radius": mean([a.rad for a in ags if a.has_se]),
            "libido": mean([a.lib for a in ags]),
            "hunger": mean([a.hun for a in ags]),
            "aggression": mean([a.agg for a in ags]),
            "ego": mean([a.ego for a in ags]),
            "attack_prob": mean([clip(a.agg, 0.0, 1.0) for a in ags]),
            "tension_S": mean([self.tension(a) for a in S]),
            "tension_N": mean([self.tension(a) for a in N_]),
            "guilt_S": mean([a.G for a in S]),
            "attacks_pa": w.attacks / steps / n_ad,
            "share_household": w.att_household / w.attacks if w.attacks else float("nan"),
            "share_child": w.att_child / w.attacks if w.attacks else float("nan"),
            "share_punish": w.punish / w.attacks if w.attacks else float("nan"),
            "vetoes_pa": w.vetoes / steps / n_ad,
            "breakthrough_share": w.breakthroughs / w.attacks if w.attacks else float("nan"),
            "births_ps": w.births / steps,
            "child_deaths_ps": w.d_child / steps,
            "deaths": {"age": w.d_age, "hunger": w.d_hunger, "injury": w.d_injury, "stress": w.d_stress},
            "kin_kills": w.kin_kills,
            "window": {k: getattr(w, k) for k in Window.NAMES},
        }
        if self.multi:
            sizes, shares = {}, {}
            for a in ags:
                sizes[a.band] = sizes.get(a.band, 0) + 1
                shares[a.band] = shares.get(a.band, 0) + (1 if a.has_se else 0)
            pbar = rec["freq_se"]
            var_b = (sum(sizes[b] * (shares[b] / sizes[b] - pbar) ** 2 for b in sizes) / n) if n else float("nan")
            Sall = [a for a in ags if a.has_se]
            # how much of the variation in expressed superego strength lies between bands
            sv = [a.se for a in Sall]
            vs_tot = (sum((x - sum(sv) / len(sv)) ** 2 for x in sv) / len(sv)) if len(sv) > 1 else float("nan")
            bm = {}
            for a in Sall:
                bm.setdefault(a.band, []).append(a.se)
            mtot = sum(sv) / len(sv) if sv else float("nan")
            vs_b = (sum(len(v) * (sum(v) / len(v) - mtot) ** 2 for v in bm.values()) / len(sv)) if sv else float("nan")
            rec.update({
                "bands": len(sizes),
                "band_size": mean(list(sizes.values())),
                "F_between": (var_b / (pbar * (1 - pbar))) if n and 0 < pbar < 1 else float("nan"),
                "band_shares": {b: shares[b] / sizes[b] for b in sizes},
                "F_strength": (vs_b / vs_tot) if sv and vs_tot and vs_tot > 0 else float("nan"),
                "prot_out": mean([clip(3 * a.rad - 2, 0, 1) for a in Sall]),
                "prot_band": mean([clip(3 * a.rad - 1, 0, 1) for a in Sall]),
                "share_out": w.att_out / w.attacks if w.attacks else float("nan"),
                "raids_ps": w.raids / steps,       # whole-world total, retained for compatibility
                "raids_per_band_year": w.raids / w.band_steps if w.band_steps else 0.0,
                "raiders_S_share": w.raiders_S / w.raiders if w.raiders else float("nan"),
                "raid_kills_ps": w.raid_kills / steps,
                "migrants_ps": w.migrants / steps,
                "fissions": w.fissions,
                "extinctions": w.extinctions,
                "war_deaths": w.d_war,
                "war_deaths_adult": w.d_war_adult,
                "adult_deaths": w.d_adult,
                "all_deaths": w.d_age + w.d_hunger + w.d_injury + w.d_stress,
                "band_steps": w.band_steps,
            })
        self.w = Window()
        return rec
