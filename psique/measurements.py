"""Passive individual records and realized gene-frequency accounting.

No random draws or writes to agents. Start-of-year exposure is discrete person-
years. Wound shares attribute injury deaths descriptively; they are not causal
counterfactuals. Price terms include realized survival, reproduction and drift.
"""
from collections import defaultdict


def price_accounting(start, survivors, births):
    """start[id]=(gene,band); births=(source_id,child_gene), all at year end."""
    n0 = len(start)
    n1 = len(survivors) + len(births)
    if not n0 or not n1:
        return dict(n_start=n0, n_end=n1, delta=None, between=None, within=None,
                    transmission=None, residual=None)
    weights = {i: int(i in survivors) for i in start}
    transmission = 0
    for source, gene in births:
        weights[source] += 1
        transmission += gene - start[source][0]
    groups = defaultdict(lambda: [0, 0, 0, 0])
    for i, (gene, band) in start.items():
        row = groups[band]
        row[0] += 1
        row[1] += gene
        row[2] += weights[i]
        row[3] += weights[i] * gene
    p0 = sum(g for g, _ in start.values()) / n0
    p1 = (sum(start[i][0] for i in survivors) + sum(g for _, g in births)) / n1
    between = sum(w * g / n for n, g, w, wg in groups.values()) / n1 - p0
    within = sum(wg - w * g / n for n, g, w, wg in groups.values()) / n1
    transmission /= n1
    delta = p1 - p0
    return dict(n_start=n0, n_end=n1, delta=delta, between=between, within=within,
                transmission=transmission, residual=delta-between-within-transmission)


def ratio(a, b):
    return a / b if b else None


class Measurements:
    def __init__(self, sim, burn=300):
        if sim.observer is not None:
            raise ValueError("An observer is already attached.")
        if sim.mode != "core":
            raise ValueError("Measurements currently cover core/band simulations.")
        self.sim, self.burn = sim, burn
        self.people = {}
        self.totals = {str(g): defaultdict(float) for g in (0, 1)}
        self.wounds = {}
        self.events = defaultdict(lambda: defaultdict(float))
        self.price = []
        self.bands = []
        self.start = {}
        self.year_births = []
        for a in sim.agents.values():
            self.register(a)
        sim.observer = self

    def register(self, a):
        self.people[a.id] = dict(
            id=a.id, gene=int(a.has_se), female=a.female, born=a.born,
            founder=a.mother is None, mother=a.mother.id if a.mother else None,
            father=a.father.id if a.father else None, band_birth=a.band,
            control=a.se, binding=self.sim.binding(a) if hasattr(self.sim, "binding") else None,
            harshness=self.sim.harshness(a) if hasattr(self.sim, "harshness") else None,
            death=None, cause=None, mature=False, counts=defaultdict(float))

    def add(self, a, key, value=1.0):
        self.people[a.id]["counts"][key] += value
        if self.sim.t >= self.burn:
            self.totals[str(int(a.has_se))][key] += value

    def begin_year(self):
        s = self.sim
        self.start = {a.id: (int(a.has_se), a.band) for a in s.agents.values()}
        self.year_births = []
        self.band_events = (s.w.extinctions, s.w.fissions)
        for a in s.agents.values():
            self.add(a, "person_years")
            age = s.t-a.born
            if age >= s.p.maturity:
                self.add(a, "adult_years")
                self.add(a, "female_adult_years" if a.female else "male_adult_years")
            if a.female and s.p.fertile_from <= age <= s.p.fertile_until:
                self.add(a, "fertile_female_years")
                if a.partner is not None:
                    self.add(a, "paired_fertile_female_years")

    def attack(self, a, victim, before_health, raw_damage, stolen, discharged,
               legitimate, forced, raid, escape):
        loss = max(0.0, min(max(0.0, before_health), raw_damage))
        for key, value in (("attacks", 1), ("raw_damage_done", raw_damage),
                           ("health_lost_done", loss), ("food_stolen", stolen),
                           ("attack_A_discharge", discharged), ("escapes", int(escape)),
                           ("raid_attacks", int(raid)), ("forced_attacks", int(forced)),
                           ("legitimate_attacks", int(legitimate)),
                           ("zero_discharge_attacks", int(discharged <= 1e-12))):
            self.add(a, key, value)
        self.add(victim, "attacks_received")
        self.add(victim, "health_lost_received", loss)
        if before_health > 0 and victim.health <= 0:
            self.add(a, "immediate_lethal_blows")
        wound = self.wounds.setdefault(victim.id, defaultdict(float))
        wound[a.id] += raw_damage
        if self.sim.t >= self.burn:
            key = f"{int(a.has_se)}>{int(victim.has_se)}:" + ("cross_band" if a.band != victim.band else "home")
            row = self.events[key]
            row["attacks"] += 1
            row["health_lost"] += loss
            row["aggression_discharged"] += discharged

    def heal(self, aid, fraction):
        wound = self.wounds.get(aid)
        if wound is None:
            return
        for actor in list(wound):
            wound[actor] *= 1-fraction
            if wound[actor] < 1e-12:
                del wound[actor]

    def death(self, a, cause):
        row = self.people[a.id]
        row["death"], row["cause"] = self.sim.t, cause
        self.add(a, "deaths")
        self.add(a, "deaths_" + cause)
        if self.sim.is_adult(a):
            self.add(a, "adult_deaths")
            self.add(a, "adult_deaths_" + cause)
        wound = self.wounds.pop(a.id, {})
        total = sum(wound.values())
        if cause == "injury" and total > 0:
            for actor, weight in wound.items():
                self.people[actor]["counts"]["injury_death_credit"] += weight/total
                if self.sim.t >= self.burn:
                    self.totals[str(self.people[actor]["gene"])]["injury_death_credit"] += weight/total

    def love(self, a, target, food, libido):
        self.add(a, "love_acts")
        self.add(a, "care_food", food)
        self.add(a, "love_L_discharge", libido)
        if self.sim.t-target.born < self.sim.p.maturity:
            self.add(a, "care_food_child", food)

    def sex(self, a, b, libido_a, libido_b):
        for person, libido in ((a, libido_a), (b, libido_b)):
            self.add(person, "sex_participations")
            self.add(person, "sex_L_discharge", libido)

    def discharge(self, a, kind, aggression, libido):
        self.add(a, kind + "_A", aggression)
        self.add(a, kind + "_L", libido)
        if kind == "mastery":
            self.add(a, "mastery_acts")

    def birth(self, child, mom, dad, source, mutated):
        self.register(child)
        self.people[child.id]["source_parent"] = source.id
        self.people[child.id]["mutation"] = bool(mutated)
        self.year_births.append((source.id, int(child.has_se)))
        for parent in (mom, dad):
            self.add(parent, "offspring_born")
            self.add(parent, "female_offspring_born" if parent.female else "male_offspring_born")
        self.add(source, "gene_copies_born")

    def end_year(self):
        s = self.sim
        for a in s.agents.values():
            row = self.people[a.id]
            if not row["mature"] and s.t-a.born >= s.p.maturity:
                row["mature"] = True
                if not row["founder"]:
                    for parent_id in (row["mother"], row["father"]):
                        parent = self.people[parent_id]
                        parent["counts"]["offspring_matured"] += 1
                        if s.t-1 >= self.burn:
                            self.totals[str(parent["gene"])]["offspring_matured"] += 1
        surviving_start = set(s.agents).intersection(self.start)
        row = price_accounting(self.start, surviving_start, self.year_births)
        row["t"] = s.t
        self.price.append(row)
        if s.t % s.p.record_every == 0:
            for b in range(s.p.n_bands):
                old = [i for i, (_, band) in self.start.items() if band == b]
                live = [a for a in s.agents.values() if a.band == b]
                self.bands.append(dict(
                    t=s.t, band=b, n_start=len(old), n_end=len(live),
                    carriers_end=sum(a.has_se for a in live),
                    emigrants=sum(i in s.agents and s.agents[i].band != b for i in old),
                    immigrants=sum(a.id in self.start and self.start[a.id][1] != b for a in live),
                    absorbed_bands_year=s.w.extinctions-self.band_events[0],
                    fissions_year=s.w.fissions-self.band_events[1]))

    def export(self):
        s = self.sim
        last_complete_birth = s.t-s.p.max_age-s.p.maturity-1
        cohort = [p for p in self.people.values()
                  if not p["founder"] and self.burn <= p["born"] <= last_complete_birth]
        if any(p["death"] is None for p in cohort):
            raise AssertionError("A purported completed cohort is still alive.")
        lrs = {}
        for gene in (0, 1):
            for female in (False, True):
                members = [p for p in cohort if p["gene"] == gene and p["female"] == female]
                lrs[f"{gene}:{'F' if female else 'M'}"] = dict(
                    n=len(members),
                    offspring_born=ratio(sum(p["counts"]["offspring_born"] for p in members), len(members)),
                    offspring_matured=ratio(sum(p["counts"]["offspring_matured"] for p in members), len(members)))
        rates = {}
        for gene, count in self.totals.items():
            rates[gene] = dict(
                attacks_per_adult_year=ratio(count["attacks"], count["adult_years"]),
                health_loss_per_adult_year=ratio(count["health_lost_done"], count["adult_years"]),
                injury_credit_per_adult_year=ratio(count["injury_death_credit"], count["adult_years"]),
                injury_deaths_per_person_year=ratio(count["deaths_injury"], count["person_years"]),
                adult_injury_deaths_per_adult_year=ratio(count["adult_deaths_injury"], count["adult_years"]),
                offspring_per_fertile_female_year=ratio(count["female_offspring_born"], count["fertile_female_years"]),
                gene_copies_per_person_year=ratio(count["gene_copies_born"], count["person_years"]),
                sex_per_adult_year=ratio(count["sex_participations"], count["adult_years"]),
                care_child_per_adult_year=ratio(count["care_food_child"], count["adult_years"]),
                bound_sex_per_adult_year=ratio(count["bound_sex_A"], count["adult_years"]),
                mastery_per_adult_year=ratio(count["mastery_A"], count["adult_years"]))
        valid = [p for p in self.price if p["t"] > self.burn and p["delta"] is not None]
        price_totals = {key: sum(p[key] for p in valid)
                        for key in ("delta", "between", "within", "transmission")}
        price_totals["max_abs_residual"] = max((abs(p["residual"]) for p in self.price
                                               if p["residual"] is not None), default=0)
        return dict(
            schema="psyche-measurements-v1", burn=self.burn, observed_until=s.t,
            cohort_birth_window=[self.burn, last_complete_birth],
            exposure_convention="alive at start of year; adult/fertile by start age",
            injury_credit_convention="residual raw wound shares at injury death, with the same healing factor",
            price_convention="start-band grouping; survival + one selected genetic source per child; includes drift",
            summary=dict(rates=rates, lrs=lrs, price=price_totals),
            totals=self.totals, event_matrix=self.events, people=list(self.people.values()),
            yearly_price=self.price, band_panels=self.bands)
