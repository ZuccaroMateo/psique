"""Experimental food-acquisition learners sharing one physical fusion engine.

Developmental sampling uses its own RNG. Only decision valuations differ among
learners. A sampled caring response is copied toward others by imitation and
directed toward the adult's own need by identification. This role transfer is
an explicit operational hypothesis, not a definition of all identification.
"""
import random
from collections import defaultdict

from .fusion import FusionSimulation
from .measurements import Measurements


KINDS = ("individual", "social", "imitation", "identification")


def hunger_context(deficit):
    return int(deficit >= 0.5)


def learner_state():
    return dict(seen=[0, 0], sample=[0.0, 0.0], frozen=False,
                own=[[0.0, 0.0], [0.0, 0.0]],
                social=[[0.0, 0.0], [0.0, 0.0]])


def update(table, context, action, reward, rate=0.2):
    table[context][action] += rate * (reward-table[context][action])


class LearningMeasurements(Measurements):
    def begin_year(self):
        s = self.sim
        if s.environment_start is not None and s.t >= s.environment_start:
            elapsed = s.t-s.environment_start
            phase = (elapsed // 30) % 2 if s.environment == "changing" else 0
            s.p.K = s.base_food * (1.3 if phase else 0.7)
        for a in s.agents.values():
            if s.is_adult(a):
                s.learners[a.id]["frozen"] = True
        s.decisions = []
        s.physiology = {a.id: (a.health, a.H) for a in s.agents.values()}
        s.children = defaultdict(list)
        for a in s.agents.values():
            if not s.is_adult(a):
                for parent in (a.mother, a.father):
                    if parent is not None:
                        s.children[parent.id].append(a.id)
        super().begin_year()

    def birth(self, child, mom, dad, source, mutated):
        # Reuse the engine's actual genetic-source draw. No extra transmission
        # draw and no inherited learned content or strategy mutation.
        self.sim.strategies[child.id] = self.sim.strategies[source.id]
        super().birth(child, mom, dad, source, mutated)

    def end_year(self):
        super().end_year()
        s = self.sim
        rewards = {}
        for aid, (health, hunger) in s.physiology.items():
            a = s.agents.get(aid)
            if a is None:
                reward = -1.0
            else:
                reward = 0.25*(a.health-health)-0.25*(a.H-hunger)
            children = s.children.get(aid, [])
            if children:
                reward -= 0.5*sum(i not in s.agents for i in children)/len(children)
            rewards[aid] = max(-1.0, min(1.0, reward))
        # Every decision that year receives the same observed annual outcome.
        # This is a coarse credit-assignment assumption, shared by both learners.
        s.feedback[s.t+s.feedback_delay].extend(
            (aid, context, action, witnesses, rewards[aid])
            for aid, context, action, witnesses in s.decisions)
        for aid, context, action, witnesses, reward in s.feedback.pop(s.t, []):
            update(s.learners[aid]["own"], context, action, reward)
            for witness in witnesses:
                update(s.learners[witness]["social"], context, action, reward)


class LearningSimulation(FusionSimulation):
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, prm, seed=0, gain=0.5, feedback_delay=0, resident="individual"):
        self.learners = defaultdict(learner_state)
        self.strategies = {}
        self.development_rng = random.Random(seed+710039)
        self.assignment_rng = random.Random(seed+910051)
        self.gain, self.feedback_delay = gain, feedback_delay
        self.resident = resident
        self.enabled = True
        self.neutral_identification = False
        self.cohort_only = None
        self.environment_start = None
        self.environment = "stable"
        self.base_food = prm.K
        self.feedback = defaultdict(list)
        self.decisions = []
        self.actor = None
        self.nearby = []
        self.learning_counts = defaultdict(lambda: defaultdict(float))
        super().__init__(prm, seed=seed)
        self.strategies = {i: resident for i in self.agents}
        LearningMeasurements(self, burn=0)

    def __getnewargs__(self):
        return (self.p,)

    def act(self, a):
        self.actor, self.nearby = a, []
        try:
            super().act(a)
        finally:
            self.actor, self.nearby = None, []

    def present(self, a):
        result = super().present(a)
        self.nearby = result
        return result

    def strategy(self, aid):
        if not self.enabled or (self.cohort_only is not None and aid not in self.cohort_only):
            return None
        kind = self.strategies[aid]
        if self.neutral_identification and kind == "identification":
            return self.resident
        return kind

    def bias(self, aid, context):
        state = self.learners[aid]
        kind = self.strategy(aid)
        if kind == "individual":
            values = state["own"][context]
            return self.gain*(values[1]-values[0])
        if kind == "social":
            values = state["social"][context]
            return self.gain*(values[1]-values[0])
        if kind == "imitation":
            return self.gain*state["sample"][context]
        if kind in ("identification", "shuffled"):
            return -self.gain*state["sample"][context]
        return 0.0

    def observe(self, child, context, response):
        state = self.learners[child.id]
        if state["frozen"]:
            return
        state["seen"][context] += 1
        if self.development_rng.randrange(state["seen"][context]) == 0:
            state["sample"][context] = response

    def choose_nested(self, groups):
        a = self.actor
        eligible = {item[1].id for group in groups for _, item in group
                    if item and item[0] == "L" and item[2] > 0
                    and max(0, a.H-a.food+item[2]) > max(0, a.H-a.food)}
        if not eligible:
            return super().choose_nested(groups)
        context = hunger_context(max(0, a.H-a.food))
        bias = self.bias(a.id, context)
        revised = []
        for group in groups:
            options = []
            for utility, item in group:
                gives = bool(item and item[0] == "L" and item[1].id in eligible)
                options.append((utility+bias if gives else utility, item))
            revised.append(options)
        choice = super().choose_nested(revised)
        gives = bool(choice and choice[0] == "L" and choice[1].id in eligible)
        witnesses = tuple(o.id for o in self.nearby if o.hid == a.hid)
        self.decisions.append((a.id, context, int(gives), witnesses))
        counts = self.learning_counts[a.id]
        counts["opportunities"] += 1
        counts["gives"] += int(gives)
        for child in self.nearby:
            need = child.H-child.food
            if (not self.is_adult(child) and a.food > 0 and need > 0
                    and (child.mother is a or child.father is a)):
                feeds_child = bool(choice and choice[0] == "L" and choice[1] is child
                                   and choice[2] > 0)
                # A feasible but omitted gift is treated as a withholding
                # response. This interpretation is a hypothesis of this assay.
                self.observe(child, hunger_context(need), 1.0 if feeds_child else -1.0)
        return choice

    def assign_identification(self, fraction=0.1):
        ids = sorted(self.agents)
        self.assignment_rng.shuffle(ids)
        count = round(fraction*len(ids))
        for aid in ids[:count]:
            self.strategies[aid] = "identification"
        return count/len(ids) if ids else None

    def prevalence(self):
        if not self.agents:
            return None
        return sum(self.strategies[i] == "identification" for i in self.agents)/len(self.agents)
