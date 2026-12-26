"""Local source audit only. No execution, qualification or receipt generation.

Named references link independently executed native rule assertions and actual
public candidate tests. Stage controlled legal preconditions or recorded roots,
resolve visible slots/locks, check ordered arms, then step native siblings.
Never select by hidden outcome. Template slot numbers below are not observed
root receipts: real candidate tests resolve actual slots and can use a smaller
contrast. Raw staged history-loss tests do not qualify as clean training roots,
terminal labels, or an activation receipt.
"""

from dataclasses import dataclass

Arm = tuple[str, tuple[int, ...]]


@dataclass(frozen=True)
class Fixture:
    rule: str
    arms: tuple[Arm, Arm]
    rule_assertion: str | None = None  # direct named native assertion
    related: str | None = None  # partial or preview only
    candidate_assertion: str | None = None

    def missing_arms(self, proposals):
        """Compare public (name, picks) tuples only. Presence cannot prove effects."""
        offered = set(proposals)
        return tuple(arm for arm in self.arms if arm not in offered)

    def missing(self):
        return tuple(side for side, ref in (
            ("rule", self.rule_assertion), ("candidate", self.candidate_assertion)
        ) if not ref)


# Independent of the registry. sim/src/data_gen.rs PLANET_HANDS and
# consumables/use_card.rs apply p.hand() even for the three secret hands.
PLANETS = {
    "c_mercury": "Pair", "c_venus": "ThreeOfAKind", "c_earth": "FullHouse",
    "c_mars": "FourOfAKind", "c_jupiter": "Flush", "c_saturn": "Straight",
    "c_uranus": "TwoPair", "c_neptune": "StraightFlush", "c_pluto": "HighCard",
    "c_planet_x": "FiveOfAKind", "c_ceres": "FlushHouse", "c_eris": "FlushFive",
}
PACK = (("PICK_0", ()), ("SKIP_PACK", ()))
SELL = (("SELL_JOKER_0", ()), ("PLAY", (0,)))
PLAN = {
    (item, item if item in ("c_planet_x", "c_ceres", "c_eris") else "specialize"):
        Fixture(f"Pick {item} in slot 0 to raise {hand} one level vs skip", PACK,
                "successor_planet_rules::each_planet_upgrades_only_its_matching_hand",
                candidate_assertion=(
                    "test_successor_planet_candidates::test_secret_planet_public_candidate_in_staged_ante2_meteor"
                    if item in ("c_planet_x", "c_ceres", "c_eris") else
                    "test_successor_planet_candidates::test_all_ordinary_planets_and_black_hole_natural_public_candidates"
                ))
    for item, hand in PLANETS.items()
}

# round/blind.rs, shop/store.rs and the showdown multipliers in data_gen.rs.
# Preview worlds exercise useful branches but don't establish live transitions.
UNIQUE = {
    "bl_final_bell": Fixture(
        "Locked 2 required. With Photograph/Chad, Glass 1 first outscores plain 2 first",
        (("PLAY", (1, 0, 2)), ("PLAY", (2, 0, 1))),
        "core_env::forced_ordered_play_and_death_reach_both_legal_directions",
        candidate_assertion="test_successor_final_boss_candidates::test_cerulean_bell_ordered_public_forced_candidates"),
    "bl_final_leaf": Fixture(
        "Sell Golden 0 to clear all card debuffs before the same play vs play debuffed",
        SELL, "successor_boss_rules::verdant_leaf_selling_golden_restores_ace_chips",
        related="obs::capacity::leaf_capacity_accounts_for_a_legal_joker_sale",
        candidate_assertion="test_successor_final_boss_candidates::test_verdant_leaf_actual_sale_or_play_candidates"),
    "bl_final_heart": Fixture(
        "One eligible Joker disabled per hand. Play for active vs disabled suit bonus, "
        "then verify the previous target is spared with two eligible Jokers",
        (("PLAY", (0,)), ("PLAY", (1,))),
        "successor_boss_rules::crimson_heart_alternates_and_reverses_the_scoring_suit",
        related="successor_boss_rules::crimson_heart_can_repeat_its_only_target",
        candidate_assertion="test_successor_final_boss_candidates::test_crimson_heart_actual_public_suit_play_choices"),
    "bl_final_acorn": Fixture(
        "Face-down Jokers retain public inventory across common worlds. Compare "
        "two legal full slot orders without revealing concealed slot identities",
        (("REORDER_JOKERS", (0, 1, 2)), ("REORDER_JOKERS", (2, 1, 0))),
        "joker_belief::acorn_memory_keeps_known_inventory_without_revealing_hidden_order",
        candidate_assertion="test_successor_final_boss_candidates::test_amber_acorn_public_inventory_and_unknown_order_candidates"),
    "bl_final_vessel": Fixture(
        "Target is 6x ante base. Pair clears it vs single misses despite clearing 2x",
        (("PLAY", (0, 1)), ("PLAY", (0,))),
        "successor_boss_rules::violet_vessel_pair_clears_but_single_only_beats_an_ordinary_boss",
        candidate_assertion="test_successor_final_boss_candidates::test_violet_vessel_single_vs_pair_actual_candidates"),
    # joker/{lifecycle,event,card_scoring,scoring}.rs and consumables/use_card.rs
    "j_invisible": Fixture(
        "Sell after two rounds to duplicate the sole other Joker vs play and retain",
        SELL, "successor_rare_rules::invisible_sale_duplicates_only_after_two_rounds",
        related="obs::capacity::every_forced_invisible_target_matches_normal_physical_sale",
        candidate_assertion="test_successor_rare_candidates::test_invisible_sale_or_retain_candidates"),
    "j_caino": Fixture(
        "Hanged Man destroys face 0 vs numbered 1. Only face adds 1 to Caino XMult",
        (("USE_CONS_0", (0,)), ("USE_CONS_0", (1,))),
        "successor_rare_rules::caino_gains_only_for_destroying_a_face",
        candidate_assertion="test_successor_rare_candidates::test_caino_face_destruction_candidate_contrast"),
    "j_triboulet": Fixture(
        "Scoring K or Q doubles Mult vs same-chip J with no trigger",
        (("PLAY", (0,)), ("PLAY", (1,))),
        "successor_rare_rules::triboulet_doubles_scoring_king_or_queen_but_not_jack",
        candidate_assertion="test_successor_rare_candidates::test_triboulet_royal_vs_jack_candidates"),
    "j_yorick": Fixture(
        "With two left to 23, discard two vs one. Only two adds 1 XMult and resets to 23",
        (("DISCARD", (0, 1)), ("DISCARD", (0,))),
        "successor_rare_rules::yorick_counts_cards_and_resets_on_the_twenty_third",
        candidate_assertion="test_successor_rare_candidates::test_yorick_threshold_discard_candidates"),
    "j_chicot": Fixture(
        "Select Wall with Chicot vs sell it first and select. Only retained disables and halves target",
        (("SELECT_BLIND", ()), ("SELL_JOKER_0", ())),
        "successor_boss_rules::chicot_must_be_kept_through_wall_selection",
        related="obs::capacity::previews_start_the_round_as_burglar_and_chicot_do",
        candidate_assertion="test_successor_final_boss_candidates::test_chicot_keep_or_sell_before_wall_actual_candidates"),
    "j_perkeo": Fixture(
        "End shop holding one Planet vs use it first. Only held creates a Negative copy on exit",
        (("END_SHOP", ()), ("USE_CONS_0", ())),
        "successor_rare_rules::perkeo_copies_only_a_planet_still_held_at_shop_exit",
        candidate_assertion="test_successor_rare_candidates::test_perkeo_hold_or_use_planet_candidates"),
    "c_soul": Fixture(
        "With room, pick Soul vs skip. Assert one new Joker of Legendary rarity",
        PACK, "successor_rare_rules::soul_pick_adds_one_legendary_while_skip_adds_none",
        related="steamodded::a_legendary_joker_takes_no_rarity_roll (count and RNG only)",
        candidate_assertion="test_successor_rare_candidates::test_soul_pick_or_skip_candidate"),
    "c_black_hole": Fixture(
        "Pick Black Hole vs skip. All twelve hands gain one level including hidden hands", PACK,
        "successor_planet_rules::black_hole_upgrades_all_twelve_hands_including_hidden_hands",
        candidate_assertion="test_successor_planet_candidates::test_all_ordinary_planets_and_black_hole_natural_public_candidates"),
}
PLAN.update({(item, item): fixture for item, fixture in UNIQUE.items()})
