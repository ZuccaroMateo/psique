"""Parameters of the minimal core (MODEL_BASIS.md, section 13, step 1).

Every mechanism has a weight; setting it to 0 switches the mechanism off and
gives the simpler model as a special case (MODEL_BASIS.md, section 12).
"""
from dataclasses import dataclass, field, fields, replace

GROUPS = (
    "Population", "Drives", "Fusion", "Ego and choice", "Superego", "Guilt",
    "Punishment", "Defenses", "Encounters", "Acts", "Inheritance",
    "Bands", "Culture", "Initial psyche", "Hawk-Dove test", "Run",
)


def P(default, group, help, lo=None, hi=None):
    return field(default=default, metadata={"group": group, "help": help, "lo": lo, "hi": hi})


@dataclass
class Params:
    # --- Population and demography -------------------------------------
    K: float = P(120.0, "Population", "food units that regrow each step in each band's territory; sets its carrying capacity", 1)
    init_pop: int = P(100, "Population", "founders per band", 4)
    maturity: int = P(15, "Population", "age at which a child becomes an adult (can act and pair)", 1)
    max_age: int = P(90, "Population", "hard upper age limit", 2)
    m_infant: float = P(0.12, "Population", "illness and accidents: extra death hazard at birth, falling with age (Siler curve)", 0)
    m_infant_fall: float = P(0.6, "Population", "how fast the infant hazard falls with age", 0)
    m_adult: float = P(0.004, "Population", "illness and accidents: constant death hazard at every age", 0)
    m_old: float = P(0.00015, "Population", "illness and age: senescent death hazard at age 0, rising exponentially", 0)
    m_old_rise: float = P(0.085, "Population", "how fast the senescent hazard rises with age", 0)
    fertile_from: int = P(18, "Population", "first age at which a woman can conceive (adolescent subfecundity)", 0)
    fertile_until: int = P(38, "Population", "last age at which a woman can conceive", 1)
    fert_hunger: float = P(0.6, "Population", "fertility lost per unit of unmet hunger (energetic stress)", 0)
    pair_rate: float = P(0.5, "Population", "chance per step that an unpaired adult pairs, if a partner is free", 0, 1)
    conceive: float = P(0.82, "Population", "chance that a pair's sex act produces a child", 0, 1)
    birth_gap: int = P(2, "Population", "steps after a birth before the pair can conceive again", 0)
    starve_k: float = P(0.06, "Population", "an adult's death hazard per unit of unmet hunger", 0)
    starve_child: float = P(0.2, "Population", "a child's death hazard per unit of unmet hunger", 0)
    injury_k: float = P(0.1, "Population", "death hazard per unit of lost health", 0)
    heal: float = P(0.4, "Population", "share of lost health recovered per step", 0, 1)
    child_dep: float = P(0.7, "Population", "child dependence: share of a newborn's food that must come from care (falls to 0 at maturity); 0 = children forage like adults", 0, 1)

    # --- Drives -----------------------------------------------------------
    libido_rate: float = P(0.6, "Drives", "libido build-up per step for a libido trait of 1", 0)
    aggression_rate: float = P(0.3, "Drives", "aggression build-up per step for an aggression trait of 1", 0)
    conservation: int = P(1, "Drives", "1 = blocked libido and aggression stay in the agent (Freud); 0 = they vanish (standard models)", 0, 1)
    break_A: float = P(1.2, "Drives", "aggression pressure at which it breaks through regardless of ego and superego (for ego strength 0.5)", 0)
    break_L: float = P(1.5, "Drives", "libido pressure at which it breaks through (for ego strength 0.5)", 0)
    ego_tie: float = P(1.0, "Drives", "how much ego strength raises the breakthrough threshold (tolerance of tension); 0 = same threshold for all", 0, 1)
    stress_cost: float = P(0.006, "Drives", "extra death hazard per unit of undischarged tension (libido + aggression + guilt)", 0)
    stress_fert: float = P(0.04, "Drives", "fertility lost per unit of undischarged tension", 0)

    # --- Drive fusion (extension 1; zero weight is exactly the core) ----------
    fusion: float = P(0.0, "Fusion", "weight of drive fusion and superego defusion; 0 selects the previous core", 0, 1)
    init_binding: float = P(1.0, "Fusion", "founders' inherited capacity: aggression bound per libido unit", 0)
    binding_mut_sd: float = P(0.04, "Fusion", "mutation of inherited binding capacity; 0 gives fixed capacity", 0)
    defusion: float = P(1.0, "Fusion", "share of destructive severity reserving pure aggression before binding", 0, 1)
    defusion_coupled: int = P(0, "Fusion", "1 reproduces the earlier min(1,fusion*binding)*strength reserve; 0 separates severity and binding", 0, 1)
    init_harshness: float = P(0.8, "Fusion", "founders' independent destructive severity, expressed by superego carriers", 0, 1)
    harshness_mut_sd: float = P(0.04, "Fusion", "mutation of midparent destructive severity; independent of veto strength", 0)
    pure_rebinding: float = P(0.0, "Fusion", "annual fraction of eligible pure reserve returned to binding using spare libido capacity; 0 keeps irreversibility", 0, 1)
    fusion_escape: float = P(1.0, "Fusion", "scale of pure-aggression escapes through choice noise; noise 0 means no escapes", 0)
    mastery_discharge: float = P(1.0, "Fusion", "maximum bound aggression discharged by a mastery act, paid with libido", 0)
    mastery_w: float = P(1.0, "Fusion", "ego's valuation of harmless mastery discharge", 0)

    # --- Ego and choice ---------------------------------------------------
    noise: float = P(0.3, "Ego and choice", "choice noise (logit temperature); stands for the unconscious; 0 = strict psychic determinism", 0)
    n_acts: int = P(2, "Ego and choice", "acts each adult takes per step", 1)
    danger_scale: float = P(0.6, "Ego and choice", "how much the ego fears retaliation for an attack (social anxiety)", 0)
    hunger_w: float = P(1.5, "Ego and choice", "value of a unit of food to a hungry agent", 0)

    # --- Superego -----------------------------------------------------------
    superego_effects: int = P(1, "Superego", "1 = the superego acts; 0 = the presence gene is a neutral marker (drift control)", 0, 1)
    veto: float = P(0.5, "Superego", "veto weight: share of the prohibition that blocks outright; the rest acts as anticipated guilt (1 = veto only, as in toy 1)", 0, 1)
    legit_time: int = P(5, "Superego", "steps a witnessed transgressor stays a legitimate target", 0)

    # --- Guilt ----------------------------------------------------------------
    guilt_deed: float = P(0.5, "Guilt", "guilt per unit of harm done to a protected target (scaled by superego strength)", 0)
    guilt_wish: float = P(0.3, "Guilt", "wish weight: guilt per unit of dammed aggression aimed at protected targets; 0 = deeds only", 0)
    guilt_fade: float = P(0.2, "Guilt", "share of guilt that fades each step; 0 = guilt for life", 0, 1)

    # --- Punishment -------------------------------------------------------------
    w_victim: float = P(1.0, "Punishment", "how strongly the victim responds to a transgression", 0)
    w_kin: float = P(0.6, "Punishment", "how strongly the victim's household responds; 0 = victim only", 0)
    w_band: float = P(0.3, "Punishment", "how strongly band witnesses respond; 0 = victim and kin only", 0)
    n_witness: int = P(3, "Punishment", "band-mates who witness or hear about each transgression", 0)

    # --- Defenses -----------------------------------------------------------------
    route1: float = P(0.7, "Defenses", "change of object: how readily aggression moves off its primary target; 0 = no displacement", 0, 1)

    # --- Encounters and relationships -------------------------------------------
    k_band: int = P(2, "Encounters", "band-mates met per step besides the household", 0)
    cath_pull: float = P(0.5, "Encounters", "chance that a band-mate slot goes to someone already cathected; 0 = random", 0, 1)
    friendship: float = P(0.0, "Encounters", "friendship weight: whether cathected band-mates count as significant others (0 in the core)", 0)
    cath_decay: float = P(0.05, "Encounters", "share of every cathexis that fades per step", 0, 1)
    pull_base: float = P(0.5, "Encounters", "base pull of any present target for aggression", 0)
    hostility_w: float = P(1.5, "Encounters", "pull of aggressive cathexis (grudges) for aggression", 0)
    displace_w: float = P(1.0, "Encounters", "pull of significant others on displaced aggression (after the primary target is blocked); the owner's position", 0)
    ambivalence_w: float = P(0.0, "Encounters", "pull of significant others on direct aggression (ambivalence); 0 = only displaced aggression seeks them", 0)
    care_w: float = P(2.0, "Encounters", "pull of a dependent child's hunger for love acts", 0)

    # --- Acts ------------------------------------------------------------------------
    dmg: float = P(0.05, "Acts", "health lost by the victim of an attack", 0)
    snatch: float = P(0.3, "Acts", "share of the victim's food in hand an attack carries off", 0, 1)
    food_weight: float = P(1.0, "Acts", "weight of food-harm in an attack's aggressive discharge; 0 = carrying off food discharges hunger only", 0)
    discharge: float = P(1.0, "Acts", "aggression discharged per unit of harm done", 0)
    love_discharge: float = P(0.5, "Acts", "libido discharged by a love act", 0)
    sex_discharge: float = P(1.0, "Acts", "libido discharged by a sex act", 0)
    gift: float = P(0.4, "Acts", "food a love act can pass to a hungry target", 0)
    love_w: float = P(1.0, "Acts", "value of libidinal discharge in a love act", 0)
    sex_w: float = P(1.5, "Acts", "value of libidinal discharge in a sex act", 0)

    # --- Inheritance ------------------------------------------------------------------
    mut_sd: float = P(0.04, "Inheritance", "spread added to the midparent value of each continuous trait", 0)
    flip: float = P(0.002, "Inheritance", "chance that the superego-presence gene flips at birth", 0, 1)

    # --- Bands (extension 9; with one band all of this is inert) ----------------------------
    n_bands: int = P(1, "Bands", "number of territories, each with its own band and food K; 1 = the core", 1)
    migration: float = P(0.02, "Bands", "chance per step that an unpaired adult without dependent children moves to another band", 0, 1)
    raids: float = P(0.2, "Bands", "chance that a band launches a raid in a step when enough members want one; 0 = no raids", 0, 1)
    raid_quorum: float = P(0.2, "Bands", "share of a band's adults who must want a raid before one is launched", 0, 1)
    raid_will: float = P(0.25, "Bands", "dammed aggression an adult must carry, net of the ego's fear, to want a raid", 0)
    raid_danger: float = P(0.5, "Bands", "risk of being struck back that the ego weighs against joining a raid", 0)
    raid_defense: float = P(0.5, "Bands", "chance that a raider is struck back by a defender", 0, 1)
    raid_lethality: float = P(1.0, "Bands", "how many times more injury an attack across bands does than a fight at home", 0)
    conflict_time: int = P(5, "Bands", "steps a band counts as in conflict after raiding or being raided", 0)
    conflict_rule: float = P(0.0, "Bands", "in-group/out-group rule: during conflict, aggression shifts outward and libido inward by this much (0 = must emerge)", 0, 1)
    fission: float = P(0.2, "Bands", "chance per step that an empty territory is resettled by a large band splitting; 0 = no splitting", 0, 1)
    band_min: int = P(8, "Bands", "a band smaller than this dies out; its households join other bands", 0)

    # --- Culture (extension 3; 0 = genes only, the core) ----------------------------------
    culture: float = P(0.0, "Culture", "cultural weight of superego strength and protection radius, copied at birth; 0 = genes only", 0, 1)
    parent_share: float = P(0.5, "Culture", "share of the cultural part copied from the parents' superego (vertical); the rest from the band (oblique)", 0, 1)
    love_copy: float = P(1.0, "Culture", "how much the band models are chosen by love (the household's libidinal cathexis); 0 = random carriers", 0, 1)
    copy_models: int = P(3, "Culture", "band adults with a superego that a child copies from", 1)
    copy_sd: float = P(0.04, "Culture", "copying error of the cultural part", 0)

    # --- Initial psyche ----------------------------------------------------------------
    init_superego: float = P(0.0, "Initial psyche", "share of the founders that carry the superego-presence gene", 0, 1)
    init_libido: float = P(1.0, "Initial psyche", "founders' libido trait", 0)
    init_hunger: float = P(1.0, "Initial psyche", "founders' hunger trait", 0)
    init_aggression: float = P(1.0, "Initial psyche", "founders' aggression trait", 0)
    init_ego: float = P(0.5, "Initial psyche", "founders' ego strength", 0, 1)
    init_strength: float = P(0.8, "Initial psyche", "founders' superego strength (expressed only with the presence gene)", 0, 1)
    init_radius: float = P(0.67, "Initial psyche", "founders' protection radius: 0.33 = household only, 0.67 = household and band", 0, 1)

    # --- Hawk-Dove test ------------------------------------------------------------------
    hd_V: float = P(2.0, "Hawk-Dove test", "value V of the contested food", 0)
    hd_C: float = P(5.0, "Hawk-Dove test", "injury cost C of losing a fight", 0)
    hd_fert: float = P(0.3, "Hawk-Dove test", "baseline chance per step that a pair conceives", 0, 1)

    # --- Run -------------------------------------------------------------------------------
    steps: int = P(1700, "Run", "steps to simulate (one step is about a year)", 1)
    record_every: int = P(25, "Run", "steps between recorded snapshots", 1)


SCENARIOS = {
    "core": ({}, "the minimal core with its defaults"),
    "bands": ({"n_bands": 6, "K": 60.0, "init_pop": 50, "migration": 0.04},
              "six bands of about 50; the peaceful world (Fry & Soderberg 2013): rare, rarely lethal raids"),
    "bands-war": ({"n_bands": 6, "K": 60.0, "init_pop": 50, "migration": 0.06, "raids": 0.5, "raid_will": 0.15,
                   "raid_lethality": 2.9, "band_min": 20},
                  "six bands of about 50; the warlike world (Bowles 2009; Soltis et al. 1995; Ember 1978)"),
    "toy": ({"veto": 1.0}, "veto weight 1, the setting that corresponds to toy 1"),
    "hawk-dove": ({"init_aggression": 0.5, "mut_sd": 0.08, "K": 800.0, "init_pop": 500,
                   "steps": 25000, "record_every": 250, "hd_V": 2.0, "hd_C": 5.0},
                  "contest mode for the Hawk-Dove reduction test"),
}

INT_FIELDS = {f.name for f in fields(Params) if f.type in (int, "int")}


def coerce(name, text):
    names = {f.name: f for f in fields(Params)}
    if name not in names:
        close = [n for n in names if name.lower() in n.lower() or n.lower() in name.lower()]
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"unknown parameter '{name}'.{hint} Use 'python3 -m psique params' to list them.")
    f = names[name]
    try:
        value = int(float(text)) if name in INT_FIELDS else float(text)
    except ValueError:
        raise ValueError(f"parameter '{name}' needs a number, got '{text}'") from None
    lo, hi = f.metadata["lo"], f.metadata["hi"]
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        rng = f"[{lo if lo is not None else '-inf'}, {hi if hi is not None else 'inf'}]"
        raise ValueError(f"parameter '{name}' must be in {rng}, got {value}")
    return value


def make_params(scenario="core", **overrides):
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}'. Choose from: {', '.join(SCENARIOS)}")
    base = dict(SCENARIOS[scenario][0])
    base.update(overrides)
    return replace(Params(), **base)


def describe():
    """(group, name, default, help) for every parameter, in group order."""
    rows = []
    for g in GROUPS:
        for f in fields(Params):
            if f.metadata["group"] == g:
                rows.append((g, f.name, f.default, f.metadata["help"]))
    return rows
