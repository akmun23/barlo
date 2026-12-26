"""Dormant accounting over trusted public replay and reader attestations.

No simulator, provenance authentication, terminal estimator or production gate.
One row describes the furthest *continuous* stage of one comparison. Contrasts
are unordered with respect to preference. Neither arm is required to win.
"""
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum, auto
from hashlib import blake2b, sha256
from math import isfinite
from types import MappingProxyType

PRODUCTION_ENABLED = False
# Set only from an independently qualified exact native/source fixture run.
QUALIFIED_FIXTURE_RECEIPT_SHA = None
QUALIFIED_FIXTURE_NATIVE_SHA = None
QUALIFIED_FIXTURE_SOURCE_SHA = None


class Stage(IntEnum):
    AVAILABLE = auto()
    REPRESENTED = auto()
    NOMINATED = auto()
    NATIVE_QUALIFIED = auto()
    TERMINAL_COMPLETE = auto()
    INFORMATIVE = auto()
    TRAINING_RETAINED = auto()
    EFFECTIVE_WEIGHT = auto()


@dataclass(frozen=True)
class Rule:
    phases: tuple[str, ...]
    contrast: tuple[str, str]
    items: frozenset[str]
    pack: tuple[int, int, int] | tuple[()] = ()


# Integrated sim/src/data_gen.rs keys, grouped by decision, not rarity pool.
# See joker/{scoring,card_scoring,lifecycle,calculate}, consumables/use_card,
# actions/check and balatro/legal. Roles are alternatives, not predicted effects.
def _registry():
    rules = {}

    def add(name, phases, contrast, keys, pack=()):
        if name in rules:
            raise ValueError(name)
        rules[name] = Rule(tuple(phases.split()), tuple(contrast.split()), frozenset(keys.split()), pack)

    def jokers(name, phases, contrast, names):
        add(name, phases, contrast, " ".join("j_" + k for k in names.split()))

    jokers("hand_activation", "hand", "trigger miss", """
        jolly zany mad crazy droll sly wily clever devious crafty half duo trio family order tribe""")
    jokers("flush_recognition", "hand", "trigger miss", "four_fingers shortcut")
    jokers("extra_scoring_cards", "hand", "trigger miss", "splash")
    jokers("held_suit_activation", "hand", "trigger miss", "blackboard")
    jokers("repeat_hand_activation", "hand", "trigger miss", "card_sharp")
    jokers("scoring_suit_activation", "hand", "trigger miss", "flower_pot seeing_double")
    jokers("card_activation", "hand", "score bypass", """
        greedy_joker lusty_joker wrathful_joker gluttenous_joker fibonacci scary_face hack
        pareidolia even_steven odd_todd scholar business midas_mask ancient walkie_talkie
        smiley ticket sock_and_buskin smeared rough_gem bloodstone arrowhead onyx_agate idol""")
    jokers("scaling", "hand", "grow preserve", """
        supernova ride_the_bus runner hiker green_joker square vampire obelisk lucky_cat
        trousers glass wee hit_the_road""")
    jokers("discard_event", "hand", "discard play", "trading burnt castle mail faceless green_joker")
    jokers("generation", "hand", "generate forgo", "8_ball dna sixth_sense superposition seance vagabond")
    jokers("hand_resources", "hand", "spend conserve", """
        banner mystic_summit loyalty_card dusk delayed_grat space ice_cream todo_list
        reserved_parking ramen selzer mr_bones acrobat matador""")
    jokers("played_order", "hand", "first later", "photograph hanging_chad")
    jokers("held_order", "hand", "held_first held_later", "raised_fist shoot_the_moon baron mime")
    jokers("adjacent_copy", "hand blind shop pack cashout", "copy_right other_right", "blueprint")
    jokers("leftmost_copy", "hand blind shop pack cashout", "copy_leftmost other_leftmost", "brainstorm")
    jokers("joker_order", "hand shop", "add_before_mult mult_before_add", """
        joker stencil misprint abstract gros_michel cavendish baseball popcorn swashbuckler stuntman""")
    for effect, names in {
        "joker_destruction": "ceremonial madness", "deck_addition": "marble certificate",
        "deck_composition": "steel_joker blue_joker stone drivers_license",
        "deck_size_scaling": "hologram erosion", "consumable_scaling": "constellation fortune_teller",
        "blind_hand_trade": "burglar", "hand_size": "turtle_bean juggler troubadour stuntman",
        "discard_capacity": "drunkard merry_andy", "joker_generation": "riff_raff", "duplicate_shop_access": "ring_master",
        "consumable_generation": "hallucination cartomancer", "chance_odds": "oops",
        "planet_economy": "astronomer",
    }.items():
        phases="blind shop pack hand" if effect in ("joker_destruction","deck_addition","deck_size_scaling","blind_hand_trade","joker_generation","consumable_generation") else "shop pack hand"
        jokers(effect, phases, "enable pass", names)
    jokers("income", "hand shop pack cashout", "hold liquidate", """
        egg cloud_9 rocket gift to_the_moon golden bull satellite bootstraps""")
    jokers("debt", "shop", "borrow stay_solvent", "credit_card")
    jokers("reroll", "shop", "reroll exit", "chaos flash")
    jokers("sale", "shop blind cashout", "sell keep", "campfire diet_cola luchador")
    jokers("pack_event", "pack", "skip pick", "red_card")
    jokers("skip_event", "blind", "skip select", "throwback")
    for seal, contrast in {
        "Red": "retrigger bypass", "Blue": "hold play",
        "Purple": "discard preserve", "Gold": "score bypass",
    }.items():
        add("payoff_" + seal.lower(), "hand", contrast, "Seal::" + seal)
    for role, names in {
        "enhance": "magician empress heirophant lovers chariot justice devil tower",
        "suit": "star moon sun world", "rank": "strength", "destroy": "hanged_man",
        "death": "death", "edition_target": "aura", "duplicate": "cryptid",
        "red_seal": "deja_vu", "blue_seal": "trance", "purple_seal": "medium", "gold_seal": "talisman",
    }.items():
        add(role, "hand pack", "source_to_target reverse" if role == "death" else "priority alternate",
            " ".join("c_" + n for n in names.split()))
    add("history", "hand shop blind cashout pack", "replay defer", "c_fool")
    add("liquidity", "hand shop blind cashout pack", "cash_now wait", "c_hermit c_temperance")
    add("generation_timing", "hand shop pack", "use reserve", "c_high_priestess c_emperor c_judgement c_wheel_of_fortune")
    add("spectral_risk", "hand pack", "transform decline", "c_familiar c_grim c_incantation c_immolate")
    add("concentration", "hand pack", "concentrate decline", "c_sigil c_ouija")
    add("joker_risk", "hand pack", "transform decline", "c_wraith c_ectoplasm c_ankh c_hex")
    add("specialize", "hand shop pack", "preferred fallback",
        "c_mercury c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_pluto")
    add("observatory", "hand", "hold_planet upgrade", "v_observatory")
    add("rollback", "shop", "rollback keep_ante", "v_hieroglyph v_petroglyph")
    add("boss_reroll", "blind", "reroll face", "v_directors_cut v_retcon")
    for effect, keys in {
        "voucher_consumable_slots": "v_crystal_ball", "voucher_hands": "v_grabber v_nacho_tong",
        "voucher_discards": "v_wasteful v_recyclomancy", "voucher_joker_slots": "v_blank v_antimatter",
        "voucher_hand_size": "v_paint_brush v_palette", "voucher_discount": "v_clearance_sale v_liquidation",
        "voucher_reroll": "v_reroll_surplus v_reroll_glut", "voucher_interest": "v_seed_money v_money_tree",
        "voucher_shop_slots": "v_overstock_norm v_overstock_plus", "voucher_editions": "v_hone v_glow_up",
        "voucher_spectral_access": "v_omen_globe", "voucher_planet_specialize": "v_telescope",
        "voucher_tarot_access": "v_tarot_merchant v_tarot_tycoon", "voucher_planet_access": "v_planet_merchant v_planet_tycoon",
        "voucher_playing_cards": "v_magic_trick v_illusion",
    }.items():
        add(effect, "shop", "redeem save", keys)
    add("tag_pack", "blind", "skip select", "tag_standard tag_charm tag_meteor tag_buffoon tag_ethereal")
    add("tag_stack", "blind", "stack select", "tag_double")
    for effect, keys in {
        "tag_shop_rarity": "tag_uncommon tag_rare", "tag_shop_edition": "tag_negative tag_foil tag_holo tag_polychrome",
        "tag_delayed_cash": "tag_investment", "tag_voucher_offer": "tag_voucher", "tag_boss_reroll": "tag_boss",
        "tag_history_cash": "tag_handy tag_garbage tag_skip tag_economy", "tag_free_shop": "tag_coupon",
        "tag_hand_size": "tag_juggle", "tag_free_reroll": "tag_d_six", "tag_joker_generation": "tag_top_up",
        "tag_hand_levels": "tag_orbital",
    }.items():
        add(effect, "blind", "skip select", keys)
    for effect, keys in {
        "boss_hand_level": "bl_arm", "boss_suit_debuff": "bl_club bl_goad bl_head bl_window",
        "boss_hand_history": "bl_eye bl_mouth", "boss_face_down": "bl_fish bl_house bl_mark bl_wheel",
        "boss_score_reduction": "bl_flint", "boss_forced_discard": "bl_hook", "boss_hand_size": "bl_manacle",
        "boss_hand_count": "bl_needle", "boss_money": "bl_ox bl_tooth", "boss_played_card_debuff": "bl_pillar",
        "boss_face_debuff": "bl_plant", "boss_min_play": "bl_psychic", "boss_draw_count": "bl_serpent",
        "boss_large_target": "bl_wall", "boss_discard_count": "bl_water",
    }.items():
        add(effect, "blind hand shop", "counter exposed", keys)
    for item in FINAL_BOSSES:
        add(item, "blind hand shop", "counter exposed", item)
    for deck in "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic".split():
        add("deck_" + deck, "hand blind shop pack cashout", "adapt baseline", "b_" + deck)
    for item in RARE:
        add(item, RARE[item], "exploit forgo", item)

    # Shared control choices, not distinct item-effect Cartesian quotas.
    consumables=" ".join({k for r in rules.values() for k in r.items if k.startswith("c_")})
    acquisitions=" ".join({k for r in rules.values() for k in r.items if k.startswith(("j_","c_"))})
    add("purchase_preserve", "shop pack", "acquire pass", acquisitions)
    add("consumable_use_timing", "hand blind cashout shop pack", "use reserve", consumables)
    add("consumable_sell_timing", "hand blind cashout shop pack", "sell keep", consumables)

    # Contextual roles require a public modifier on the actual decision.
    pool = " ".join({k for r in rules.values() for k in r.items if k.startswith("j_") and k not in RARE})
    for modifier in sorted(_MODIFIERS):
        add(modifier, "shop", "acquire pass", pool)
    for horizon, contrast in zip(HORIZONS, ("stabilize setup", "invest cash_in", "convert preserve", "spend save")):
        add(horizon, "shop", contrast, pool)
    for kind, base in dict(arcana=3, celestial=3, standard=3, buffoon=2, spectral=2).items():
        variants = 2 if base == 3 else 1
        for size, offers, choices, count in (
            ("normal", base, 1, variants * 2), ("jumbo", base + 2, 1, variants), ("mega", base + 2, 2, variants)
        ):
            pack = f"p_{kind}_{size}"
            keys = " ".join(f"{pack}_{i}" for i in range(1, count + 1))
            for remaining in range(1, choices + 1):
                add(f"{pack}:{remaining}", "pack", "pick skip", keys, (offers, choices, remaining))
    return MappingProxyType(rules)


# data_gen.rs PLANET_HANDS, in ALL_PLANETS order.
PLANET_HANDS = MappingProxyType(dict(zip(
    "c_mercury c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_pluto c_planet_x c_ceres c_eris".split(),
    "Pair ThreeOfAKind FullHouse FourOfAKind Flush Straight TwoPair StraightFlush HighCard FiveOfAKind FlushHouse FlushFive".split(),
    strict=True,
)))
HORIZONS = ("early", "investment", "conversion", "finish")
LEGALITY_ONLY = frozenset(("bl_small", "bl_big", "b_challenge"))
RARE = MappingProxyType({
    "j_invisible": "shop blind cashout", "j_caino": "hand", "j_triboulet": "hand",
    "j_yorick": "hand", "j_chicot": "blind shop", "j_perkeo": "shop",
    "c_soul": "pack hand", "c_black_hole": "pack hand", "c_planet_x": "pack hand shop",
    "c_ceres": "pack hand shop", "c_eris": "pack hand shop",
})
FINAL_BOSSES = frozenset("bl_final_" + k for k in "acorn bell heart leaf vessel".split())
_MODIFIERS = {"eternal", "perishable", "rental", "negative", "edition", "full_row", "interest"}
RULES = _registry()
ITEM_EFFECTS = MappingProxyType({item: tuple(sorted(name for name, rule in RULES.items() if item in rule.items and name not in _MODIFIERS and name not in HORIZONS))
                                 for item in sorted({item for rule in RULES.values() for item in rule.items} | LEGALITY_ONLY)})
# Distinct permanent/event effects need actual item evidence or one exact fixture,
# not another Cartesian requirement per deck/ante/slot. Equivalent simple Joker
# arithmetic families retain shared natural quotas.
MATERIAL_ITEMS = frozenset(item for item in ITEM_EFFECTS if item.startswith(("c_", "v_", "tag_", "bl_")) and item not in LEGALITY_ONLY) | frozenset(
    "j_" + key for key in "four_fingers shortcut splash blackboard card_sharp photograph hanging_chad raised_fist baron mime blueprint brainstorm trading burnt green_joker runner vampire hiker ceremonial madness marble certificate steel_joker blue_joker stone drivers_license ring_master burglar juggler drunkard troubadour turtle_bean stuntman merry_andy riff_raff hallucination cartomancer constellation fortune_teller oops astronomer campfire flash red_card throwback luchador diet_cola credit_card".split())
FIXTURE_REQUIRED = frozenset(RARE) | FINAL_BOSSES | frozenset(PLANET_HANDS)
SHARED_EFFECTS = frozenset(("purchase_preserve","consumable_use_timing","consumable_sell_timing"))
MATERIAL_EFFECTS = frozenset((item,effect) for item in MATERIAL_ITEMS for effect in ITEM_EFFECTS[item] if effect not in SHARED_EFFECTS)
FIXTURE_EFFECTS = frozenset((item,effect) for item in FIXTURE_REQUIRED for effect in ITEM_EFFECTS[item] if effect not in SHARED_EFFECTS)



def validate_inventory(data_gen: str) -> None:
    """Supply integrated sim/src/data_gen.rs text. Even same-key edits need review."""
    keys = re.findall(r'key: "([^"]+)"', data_gen)
    mapped = LEGALITY_ONLY.union(*(r.items for r in RULES.values())) - {
        "Seal::Red", "Seal::Blue", "Seal::Purple", "Seal::Gold"
    }
    if len(keys) != len(mapped) or set(keys) != mapped:
        raise ValueError(f"unreviewed or missing native keys: {set(keys) ^ mapped}")
    if sha256(data_gen.encode()).hexdigest() != "46ca76f2c7175690622fff931899db0aca782f47ece4a4e5607d30be6646eced":
        raise ValueError("native definitions changed")


@dataclass(frozen=True)
class Evidence:
    script: str  # canonical native root script, never a caller-assigned split
    ante: int
    phase: str
    mechanic: str
    item: str
    contrast: tuple[str, str]  # public roles in registry order
    stage: Stage
    weight: float = 0.0
    targets: tuple[tuple[int, ...], tuple[int, ...]] = ()  # stable public card/slot IDs
    pack: tuple[int, int, int] = ()  # initial offers/choices, remaining picks
    pack_origin: str = ""  # actual OPEN item or native auto-tag class/shape
    modifier: str = ""
    planet_hand: str = ""
    copy_slot: int | None = None  # stable ID of the copying Joker
    edge_id: str = ""  # derived exact semantic pair identity; empty only for diagnostic rows


def verified_fixture_effects(receipt: bytes | None) -> frozenset[tuple[str,str]]:
    """Only an independently pinned exact native/source test-result receipt."""
    if receipt is None:
        return frozenset()
    if (not isinstance(receipt,bytes) or QUALIFIED_FIXTURE_RECEIPT_SHA is None or QUALIFIED_FIXTURE_NATIVE_SHA is None or QUALIFIED_FIXTURE_SOURCE_SHA is None
            or sha256(receipt).hexdigest() != QUALIFIED_FIXTURE_RECEIPT_SHA):
        raise ValueError("unqualified fixture receipt")
    proof=json.loads(receipt)
    if (proof.get("schema") != "mechanic-fixture-proof-v1" or proof.get("native_sha") != QUALIFIED_FIXTURE_NATIVE_SHA
            or proof.get("source_sha") != QUALIFIED_FIXTURE_SOURCE_SHA):
        raise ValueError("fixture native/source identity differs")
    passed=set()
    for case in proof["cases"]:
        effect=(case.get("item"),case.get("mechanic"))
        if (effect not in FIXTURE_EFFECTS | MATERIAL_EFFECTS or case.get("status") != "passed"
                or any(not isinstance(case.get(k),str) or "::" not in case[k] for k in ("rule_assertion","candidate_assertion"))):
            raise ValueError("invalid fixture test receipt assertion")
        if effect in passed:
            raise ValueError("duplicate fixture effect proof")
        passed.add(effect)
    return frozenset(passed)


def source(script: str) -> tuple[str, str]:
    # own_unified_preferences.seed_group/split, without importing torch/native.
    words = next((s.split() for s in script.splitlines() if s.strip()), [])
    if len(words) < 2 or words[0] != "seed":
        raise ValueError("missing native seed")
    group = words[1]
    digest = blake2b(("own-preference-v1:" + group).encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") % 20
    return group, "train" if bucket < 14 else "val" if bucket < 17 else "test"


_ORDER = {"played_order", "held_order", "adjacent_copy", "leftmost_copy", "joker_order"}


def _targets(row):
    name = row.mechanic
    if name in {"adjacent_copy", "leftmost_copy"}:
        if type(row.copy_slot) is not int:
            raise ValueError("missing copy slot")
    elif row.copy_slot is not None:
        raise ValueError("unexpected copy slot")
    if name not in _ORDER and name != "death" and row.contrast != ("priority", "alternate"):
        if row.targets != ():
            raise ValueError("unexpected targets")
        return
    if (type(row.targets) is not tuple or len(row.targets) != 2 or
            any(type(t) is not tuple or not t or any(type(i) is not int or i < 0 for i in t)
                or len(set(t)) != len(t) for t in row.targets)):
        raise ValueError("invalid public targets")
    a, b = row.targets
    if len(a) != len(b) or a == b:
        raise ValueError("need distinct equal-arity comparisons")
    if name in _ORDER or name == "death":
        if (set(a) != set(b) or (name == "death" and len(a) != 2)
                or (name == "played_order" and len(a) > 5)
                or (name in {"played_order", "leftmost_copy"} and a[0] == b[0])):
            raise ValueError("invalid order or direction")
        if row.copy_slot is not None:
            slot = row.copy_slot
            if slot not in a:
                raise ValueError("copy slot absent")
            if name == "adjacent_copy":
                def right(order):
                    i = order.index(slot) + 1
                    return order[i:i + 1]
                if not right(a) or right(a) == right(b):
                    raise ValueError("no changed adjacent copy target")
            elif a[0] == slot:
                raise ValueError("self copy")
    else:
        limit = 3 if name == "suit" else 2 if row.item in {
            "c_magician", "c_empress", "c_heirophant", "c_strength", "c_hanged_man"
        } else 1
        if set(a) == set(b) or len(a) > limit:
            raise ValueError("invalid target contrast")


def admit(row: Evidence) -> tuple[str, str]:
    """Validate one attested comparison and return (seed group, split)."""
    group, split = source(row.script)
    rule = RULES.get(row.mechanic)
    if not rule or row.phase not in rule.phases or row.contrast != rule.contrast:
        raise ValueError("unreviewed mechanic, native item, phase or contrast")
    # Auto-tag packs may have no observable generated booster variant ID.
    # Match the actual class/shape, not an invented normal_1 item.
    auto_pack = bool(rule.pack and row.pack_origin == "auto-tag" and row.item == "auto:" + row.mechanic.split("_")[1])
    if row.item not in rule.items and not auto_pack:
        raise ValueError("unreviewed mechanic, native item, phase or contrast")
    if (rule.pack and not (auto_pack or row.pack_origin == "open" and row.item in rule.items)) or (not rule.pack and row.pack_origin):
        raise ValueError("wrong or missing public pack origin")
    if type(row.ante) is not int or not 0 <= row.ante <= 8:
        raise ValueError("invalid ante")
    horizon = next(name for name, end in zip(HORIZONS, (2, 4, 7, 8)) if row.ante <= end)
    if row.mechanic in HORIZONS and row.mechanic != horizon:
        raise ValueError("wrong horizon")
    if row.modifier != (row.mechanic if row.mechanic in _MODIFIERS else ""):
        raise ValueError("missing or unrelated public modifier")
    if row.planet_hand != PLANET_HANDS.get(row.item, ""):
        raise ValueError("wrong Planet hand")
    if row.pack != rule.pack or any(type(n) is not int for n in row.pack):
        raise ValueError("wrong pack shape or remaining choices")
    _targets(row)
    if not isinstance(row.edge_id,str) or row.edge_id and (len(row.edge_id)!=64 or set(row.edge_id)-set("0123456789abcdef")):
        raise ValueError("invalid exact mechanic edge identity")
    if (type(row.stage) is not Stage or type(row.weight) not in (float, int)
            or not isfinite(row.weight) or row.weight < 0
            or (row.weight > 0) != (row.stage == Stage.EFFECTIVE_WEIGHT)
            or (split != "train" and row.stage >= Stage.TRAINING_RETAINED)):
        raise ValueError("invalid stage, weight or held-out training claim")
    return group, split


@dataclass(frozen=True)
class Coverage:
    groups: dict[tuple[str, str, Stage], int]
    weights: dict[str, float]
    item_groups: dict[tuple[str,str,str,Stage],int]
    missing: frozenset[tuple[str, str]]
    unbound_edges: int = 0

    def require_complete(self) -> None:
        if self.missing:
            raise ValueError(f"missing mechanic evidence: {sorted(self.missing)}")

    def require_production_ready(self) -> None:
        # Structural rows and caller weights are not authenticated training.
        # A future verified reader bridge must qualify this gate explicitly.
        if self.unbound_edges or not PRODUCTION_ENABLED or None in (QUALIFIED_FIXTURE_RECEIPT_SHA, QUALIFIED_FIXTURE_NATIVE_SHA, QUALIFIED_FIXTURE_SOURCE_SHA):
            raise ValueError("mechanic production evidence not qualified")
        self.require_complete()


def check(rows, fixture_receipt=None, *, through=Stage.EFFECTIVE_WEIGHT) -> Coverage:
    """Structural stage gate; do not spend terminal compute on missing candidates.

    Common families: two train and one each validation/test independent groups.
    Distinct material items: at least one natural train group at this stage or
    an exact independently verified fixture; rare/final/Planet fixtures always
    required. No statistical sufficiency claim and no fake held training.
    """
    if type(through) is not Stage:
        raise ValueError("invalid requested coverage stage")
    groups, items = defaultdict(set),defaultdict(set)
    weights = dict.fromkeys(RULES, 0.0)
    seen = set()
    unbound=0
    for row in rows:
        group, split = admit(row)
        unbound+=int(not row.edge_id)
        key = ("verified-edge",row.edge_id) if row.edge_id else (row.script,row.mechanic,row.item,row.targets)
        if key in seen:
            raise ValueError("duplicate comparison")
        seen.add(key)
        for stage in Stage:
            if stage <= row.stage:
                groups[row.mechanic, split, stage].add(group)
                items[row.item,row.mechanic,split,stage].add(group)
        weights[row.mechanic] += row.weight
        if not isfinite(weights[row.mechanic]):
            raise ValueError("weight overflow")
    passed=verified_fixture_effects(fixture_receipt)
    counts = {(name, split, stage): len(groups[name, split, stage])
              for name in RULES for split in ("train", "val", "test") for stage in Stage}
    item_counts = {(item,effect,split,stage):len(items[item,effect,split,stage]) for item in ITEM_EFFECTS for effect in ITEM_EFFECTS[item] for split in ("train","val","test") for stage in Stage}
    missing = {(f"{item}/{effect}", "fixture") for item,effect in FIXTURE_EFFECTS - passed}
    missing.update((f"{item}/{effect}","natural-or-fixture") for item,effect in MATERIAL_EFFECTS-passed if not item_counts[item,effect,"train",through])
    for name in RULES.keys() - RARE.keys():
        for split in ("train", "val", "test"):
            train = split == "train"
            if counts[name, split, through if train else min(through,Stage.INFORMATIVE)] < (2 if train else 1):
                missing.add((name, split))
    return Coverage(counts, weights, item_counts, frozenset(missing),unbound)
