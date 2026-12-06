"""Drive fusion: conserved aggression with a persistent superego reserve (basis 4.4).

A remains the total stock; partitioning never removes energy. Both kinds of
psyche bind aggression. Binding is inherited; the extra RNG is used only when
this extension is enabled. Zero global weight uses core; zero capacity leaves independent defusion active.
"""
from .sim import Simulation, clip


class FusionSimulation(Simulation):
    def __init__(self, prm, seed=0, mode="core"):
        if mode != "core":
            raise ValueError("Drive fusion is implemented for core/band mode, not contest mode.")
        self.bindings = {}
        self.harshnesses = {}
        self.pure = {}
        self.fusion_counts = self.empty_counts()
        self._escape_actor = None
        super().__init__(prm, seed=seed, mode=mode)

    @staticmethod
    def empty_counts():
        return dict(mastery=0, bound_mastery=0.0, bound_sex=0.0,
                    pure_discharge=0.0, free_discharge=0.0, escapes=0)

    def _found(self):
        super()._found()
        # Fixed initial capacity isolates the new mechanism; later variation
        # comes through explicitly parameterized inheritance mutation.
        for a in self.agents.values():
            self.bindings[a.id] = self.p.init_binding
            self.pure[a.id] = 0.0
            self.harshnesses[a.id] = self.p.init_harshness

    def harshness(self, a):
        return a.se if self.p.defusion_coupled else self.harshnesses.get(a.id, 0.0)

    def binding(self, a):
        return self.bindings.get(a.id, 0.0)

    def birth(self, mom, dad):
        capacity = 0.5 * (self.binding(mom) + self.binding(dad))
        if self.p.binding_mut_sd > 0:
            capacity += self.rng.gauss(0, self.p.binding_mut_sd)
        # Populate before the existing recorder registers the newborn.
        self.bindings[self.next_id] = max(0.0, capacity)
        self.pure[self.next_id] = 0.0
        if not self.p.defusion_coupled:
            severity = 0.5 * (self.harshness(mom) + self.harshness(dad))
            if self.p.harshness_mut_sd > 0:
                severity += self.rng.gauss(0, self.p.harshness_mut_sd)
            self.harshnesses[self.next_id] = clip(severity, 0.0, 1.0)
        super().birth(mom, dad)

    def add_aggression(self, a, amount):
        """Reserve the superego's share once, when energy is generated."""
        super().add_aggression(a, amount)
        cap = self.p.fusion * self.binding(a)
        harsh = self.harshness(a) if self.se_on and a.has_se else 0.0
        weight = min(1.0, cap) if self.p.defusion_coupled else self.p.fusion
        reserved = weight * self.p.defusion * harsh * amount
        self.pure[a.id] = self.pure.get(a.id, 0.0) + reserved
        self.rebind(a)

    def rebind(self, a):
        # One opportunity per annual generation of aggression. No energy or
        # libido is consumed by repartitioning; later acts pay the libido cost.
        if self.p.pure_rebinding <= 0:
            return
        pure = min(a.A, max(0.0, self.pure.get(a.id, 0.0)))
        room = max(0.0, self.p.fusion * self.binding(a) * a.L - (a.A - pure))
        moved = self.p.pure_rebinding * min(pure, room)
        self.pure[a.id] = pure - moved
        if self.observer is not None and moved > 0:
            self.observer.discharge(a, "rebound", moved, 0.0)

    def parts(self, a):
        """(free, bound, pure), summing to A; optional rebinding is annual."""
        cap = self.p.fusion * self.binding(a)
        # Pure energy is a persistent sub-stock, not recomputed as s*A after
        # every discharge. Libido can bind only the unreserved remainder.
        pure = min(a.A, max(0.0, self.pure.get(a.id, 0.0)))
        unreserved = max(0.0, a.A - pure)
        bound = min(unreserved, cap * a.L)
        return max(0.0, unreserved - bound), bound, pure

    def attack_pressure(self, a, o, parts=None):
        free, _, pure = self.parts(a) if parts is None else parts
        # Pure aggression has deliberate moral outlets: witnessed transgressors
        # lose protection, and unprotected outsiders can be attacked.
        return free + pure * (1.0 - self.protection(a, o))

    def raid_pressure(self, a):
        free, _, pure = self.parts(a)
        return free + pure  # the core then applies outsider protection and danger

    def wish_guilt(self, a):
        free, _, pure = self.parts(a)
        return self.p.guilt_wish * (a.se * free * a.ptop + pure)

    def attack(self, a, o, primary=True, forced=False, raid=False, escape=False):
        previous = self._escape_actor
        self._escape_actor = a.id if escape else None
        try:
            super().attack(a, o, primary=primary, forced=forced, raid=raid)
        finally:
            self._escape_actor = previous

    def attack_discharge(self, a, o, amount):
        free, _, pure = self.parts(a)
        allowed_pure = pure if self._escape_actor == a.id else pure * (1 - self.protection(a, o))
        pure_used = min(allowed_pure, amount)
        free_used = min(free, max(0.0, amount - pure_used))
        self.pure[a.id] = max(0.0, self.pure.get(a.id, 0.0) - pure_used)
        a.A = max(0.0, a.A - pure_used - free_used)
        self.fusion_counts["pure_discharge"] += pure_used
        self.fusion_counts["free_discharge"] += free_used

    def mastery(self, a):
        """A harmless outlet paid with libido; no food or fertility bonus."""
        _, bound, _ = self.parts(a)
        cap = self.p.fusion * self.binding(a)
        discharged = min(bound, self.p.mastery_discharge)
        if cap <= 0 or discharged <= 0:
            return
        libido_used = min(a.L, discharged / cap)
        discharged = min(discharged, cap * libido_used)
        a.A = max(0.0, a.A - discharged)
        a.L = max(0.0, a.L - libido_used)
        self.fusion_counts["mastery"] += 1
        self.fusion_counts["bound_mastery"] += discharged
        if self.observer is not None:
            self.observer.discharge(a, "mastery", discharged, libido_used)
        if self.rec is not None and hasattr(self.rec, "mastery"):
            self.rec.mastery(a.id, discharged, libido_used)

    def sex(self, a, b):
        # Compute both shares before either partner spends libido. Existing
        # sex then spends exactly its original libido amounts and conceives
        # with the resulting pressure stocks.
        for partner, limit in ((a, self.p.sex_discharge), (b, 0.5 * self.p.sex_discharge)):
            _, bound, _ = self.parts(partner)
            cap = self.p.fusion * self.binding(partner)
            used = min(bound, cap * min(partner.L, limit))
            partner.A = max(0.0, partner.A - used)
            self.fusion_counts["bound_sex"] += used
            if self.observer is not None:
                self.observer.discharge(partner, "bound_sex", used, 0.0)
        super().sex(a, b)

    def deaths(self, agents):
        if not self.p.conservation:
            for a in agents:
                if self.is_adult(a):
                    self.pure[a.id] = 0.0
        super().deaths(agents)

    def snapshot(self):
        steps = max(1, self.w.steps)
        rec = super().snapshot()
        adults = [a for a in self.agents.values() if self.is_adult(a)]
        carriers = [a for a in adults if a.has_se]
        others = [a for a in adults if not a.has_se]
        def avg(values):
            values = list(values)
            return sum(values) / len(values) if values else float("nan")
        rec["binding"] = avg(self.binding(a) for a in self.agents.values())
        if not self.p.defusion_coupled:
            rec["harshness_S"] = avg(self.harshness(a) for a in carriers)
            rec["harshness_N"] = avg(self.harshness(a) for a in others)
        for name, agents in (("S", carriers), ("N", others)):
            parts = [self.parts(a) for a in agents]
            for index, label in enumerate(("free_A", "bound_A", "pure_A")):
                rec[label + "_" + name] = avg(row[index] for row in parts)
        rec["mastery_pa"] = self.fusion_counts["mastery"] / steps / max(1, len(adults))
        rec["escape_pa"] = self.fusion_counts["escapes"] / steps / max(1, len(adults))
        rec["fusion_window"] = dict(self.fusion_counts)
        self.fusion_counts = self.empty_counts()
        return rec

    def act(self, a):
        if self.binding(a) <= 0 and self.pure.get(a.id, 0.0) <= 0:
            return super().act(a)
        p, rng, t = self.p, self.rng, self.t
        pres = self.present(a)
        if not pres:
            # Mastery does not require another person to be present.
            _, bound, _ = self.parts(a)
            if bound > 0 and p.mastery_discharge > 0:
                choice = self.choose_nested(([(0.0, None)],
                    [(p.mastery_w * bound, ("M", a, None))]))
                if choice is not None:
                    self.mastery(a)
            return
        se_act = self.se_on and a.has_se
        # in-group/out-group rule: during conflict, aggression at home eases and love grows
        cf = p.conflict_rule if (self.multi and t <= self.conflict_until[a.band]) else 0.0
        pulls = [self.pull_aggression(a, o) for o in pres]
        top = max(pulls)
        best = [k for k, v in enumerate(pulls) if v == top]
        primary = pres[best[0] if len(best) == 1 else rng.choice(best)]
        a.ptop = self.protection(a, primary) if se_act else 0.0
        parts = self.parts(a)
        free, bound, pure = parts
        if pure > 0 and p.noise > 0 and p.fusion_escape > 0:
            forbidden = [o for o in pres if self.protection(a, o) > 0]
            probability = min(1.0, p.noise * p.fusion_escape * pure / (1.0 + pure))
            if forbidden and rng.random() < probability:
                target = rng.choice(forbidden)
                self.fusion_counts["escapes"] += 1
                self.attack(a, target, escape=True)
                if self.rec is not None and hasattr(self.rec, "fusion_escape"):
                    self.rec.fusion_escape(a.id, target.id)
                return


        if p.conservation:
            # a strong ego bears more pressure before it breaks (reality principle)
            tol = (1.0 - p.ego_tie) + p.ego_tie * 2.0 * a.ego
            if free >= p.break_A * tol:                 # breakthrough (route 0)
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
        u_primary = self._attack_utility(a, primary, self.attack_pressure(a, primary, parts) * top * (1.0 - cf), pres, se_act, shortfall)
        blocked = u_primary is None or u_primary <= 0
        if u_primary is not None:
            attacks.append((u_primary, ("A", primary, True)))
        for o in pres:
            if o is primary:
                continue
            aggr = p.route1 * self.attack_pressure(a, o, parts) * (1.0 - cf) * self.pull_aggression(a, o, displaced=True) if blocked else 0.0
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
            sex_value = a.L * p.sex_w + p.mastery_w * min(bound, p.fusion * self.binding(a) * min(a.L, p.sex_discharge))
            sexes.append((sex_value, ("S", mate, None)))

        mastery = [(p.mastery_w * bound, ("M", a, None))] if bound > 0 and p.mastery_discharge > 0 else []
        choice = self.choose_nested((rest, attacks, loves, sexes, mastery))
        if choice is None:
            return
        kind, o, extra = choice
        if kind == "A":
            self.attack(a, o, primary=extra)
        elif kind == "M":
            self.mastery(a)
        elif kind == "L":
            self.love(a, o, extra)
        else:
            self.sex(a, o)
