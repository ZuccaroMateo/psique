"""Experimental renunciation and punishment seeking in the demographic core."""
from collections import defaultdict

from .sim import Simulation


class ConflictSimulation(Simulation):
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, prm, seed=0, *, severity=0, motive=0, provocation_food_loss=0.1,
                 measure_care_displacement=False, protect_child_care=False):
        if prm.fusion:
            raise ValueError("The conflict extension currently uses core social choices.")
        if not 0 <= provocation_food_loss < float("inf"):
            raise ValueError("Provocation food loss must be finite and nonnegative.")
        self.severity = severity
        self.motive = motive
        self.provocation_food_loss = provocation_food_loss
        self.measure_care_displacement = measure_care_displacement or protect_child_care
        self.protect_child_care = protect_child_care
        self.inward = defaultdict(float)
        self.punishment_need = defaultdict(float)
        self.pending = {}
        self.provocations = 0
        self.sanctions = 0
        self.renunciations = 0
        self.food_wasted = 0.0
        self.provocations_with_care = 0
        self.provocations_displacing_care = 0
        self.care_protected = 0
        super().__init__(prm, seed)

    def censure_severity(self, agent):
        return self.severity

    def active_pressure(self, agent):
        return self.inward.get(agent.id, 0)

    def active_punishment_need(self, agent):
        return self.punishment_need.get(agent.id, 0)

    def _target_pressure(self, actor, target):
        return self.active_pressure(actor)

    def _inward_choice_protection(self, actor, target):
        return self._choice_protection(actor, target)

    def _attack_utility(self, a, o, aggr_value, pres, se_act, shortfall):
        utility = super()._attack_utility(a, o, aggr_value, pres, se_act, shortfall)
        if utility is not None and se_act:
            severity = self.censure_severity(a)
            if severity:
                utility -= severity * self._target_pressure(a, o) * self._inward_choice_protection(a, o)
        return utility

    def punishment_candidates(self, a, present, need):
        candidates = []
        if self.motive and need > 0 and a.id not in self.pending and self.p.w_victim:
            for target in present:
                if target.alive and target.band == a.band and self.is_adult(target) and target.food > 0:
                    readiness = target.A / (1 + target.A)
                    relief = self.motive * need / (1 + need)
                    candidates.append((readiness * relief - 0.6, ("P", target, None)))
        return candidates

    def _choose_social_action(self, a, present, primary, primary_drive, shortfall, groups):
        if not (self.se_on and a.has_se and (self.motive or self.censure_severity(a))):
            return self.choose_nested(groups)
        need = self.active_punishment_need(a)
        candidates = self.punishment_candidates(a, present, need)
        checkpoint = None
        if self.measure_care_displacement and candidates:
            love_choices = groups[2]
            if any(gift > 0 and not self.is_adult(target)
                   for _, (_, target, gift) in love_choices):
                checkpoint = self.rng.getstate()
        choice = self.choose_nested((*groups, candidates))
        if checkpoint is not None and choice is not None and choice[0] == "P":
            self.provocations_with_care += 1
            after_choice = self.rng.getstate()
            try:
                self.rng.setstate(checkpoint)
                alternative = self.choose_nested(groups)
            finally:
                self.rng.setstate(after_choice)
            if (alternative is not None and alternative[0] == "L"
                    and alternative[2] > 0 and not self.is_adult(alternative[1])):
                self.provocations_displacing_care += 1
                if self.protect_child_care:
                    self.care_protected += 1
                    choice = alternative
        if choice is not None and choice[0] == "P":
            self.provoke(a, choice[1])
            return None
        if choice is None or choice[0] != "A":
            protection = self.protection(a, primary)
            practical = super()._attack_utility(a, primary, primary_drive, present, False, shortfall)
            if practical > 0 and protection > 0 and a.A > 0:
                redirected = a.A * 0.2 * a.se * protection
                self.route_renunciation(a, primary, redirected)
                self.renunciations += 1
        return choice

    def route_renunciation(self, actor, target, amount):
        actor.A -= amount
        self.inward[actor.id] += amount
        self.punishment_need[actor.id] += amount

    def provoke(self, actor, target):
        wasted = min(self.provocation_food_loss, target.food)
        target.food -= wasted
        self.food_wasted += wasted
        self._add_cath(target, actor.id, 0, 0.5 * self.p.w_victim)
        deadline = self.t + self.p.legit_time
        actor.legit_by[target.id] = max(deadline, actor.legit_by.get(target.id, -1))
        self.pending[actor.id] = (target.id, deadline)
        self.provocations += 1

    def attack(self, a, o, primary=True, forced=False, raid=False):
        witness = self.pending.get(o.id)
        sanction = witness is not None and witness[0] == a.id and self.t <= witness[1]
        super().attack(a, o, primary=primary, forced=forced, raid=raid)
        if sanction:
            self.punishment_need[o.id] *= 0.25
            del self.pending[o.id]
            self.sanctions += 1

    def step(self):
        super().step()
        for stock, retention in ((self.inward, 0.8), (self.punishment_need, 0.95)):
            for aid in list(stock):
                if aid in self.agents:
                    stock[aid] *= retention
                else:
                    del stock[aid]
        for aid, (target, deadline) in list(self.pending.items()):
            if aid not in self.agents or target not in self.agents or deadline <= self.t:
                del self.pending[aid]
