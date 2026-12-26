"""Synthetic source-plan regressions only."""
import unittest
from dataclasses import replace

import mechanic_requirements as requirements
from mechanic_fixture_plan import PLAN, PLANETS


class FixturePlanTests(unittest.TestCase):
    def test_exact_effect_inventory(self):
        self.assertEqual(set(PLAN), requirements.FIXTURE_EFFECTS)
        self.assertEqual(PLANETS, requirements.PLANET_HANDS)
        self.assertEqual(len(set(PLANETS.values())), 12)
        for (item, _), case in PLAN.items():
            self.assertNotEqual(*case.arms)
            if item in PLANETS:
                self.assertIn(PLANETS[item], case.rule)

    def test_named_source_references_not_a_receipt(self):
        for (item, _), case in PLAN.items():
            self.assertEqual(case.missing(), (), item)
            self.assertIn("::", case.rule_assertion)
            self.assertIn("::test_", case.candidate_assertion)
            # Removing either side must remain a visible source gap.
            self.assertEqual(replace(case, rule_assertion=None).missing(), ("rule",))
            self.assertEqual(replace(case, candidate_assertion=None).missing(), ("candidate",))

    def test_partial_reference_and_one_side_do_not_suffice(self):
        soul = PLAN["c_soul", "c_soul"]
        self.assertIn("rarity_roll", soul.related)
        self.assertEqual(replace(soul, rule_assertion=None, candidate_assertion="synthetic::pair").missing(), ("rule",))

    def test_bell_comparison_preserves_order_and_lock(self):
        bell = PLAN["bl_final_bell", "bl_final_bell"]
        first, second = bell.arms
        self.assertEqual(first, ("PLAY", (1, 0, 2)))
        self.assertEqual(second, ("PLAY", (2, 0, 1)))
        self.assertEqual(bell.missing_arms([first, ("PLAY", (1, 0)), ("PLAY", (0, 2, 1))]), (second,))
        self.assertEqual(bell.missing_arms([second, first]), ())

    def test_wrong_pack_slot_and_presence_only(self):
        mercury = PLAN["c_mercury", "specialize"]
        self.assertEqual(mercury.missing_arms([("PICK_1", ()), ("SKIP_PACK", ())]),
                         (("PICK_0", ()),))
        self.assertEqual(mercury.missing_arms(mercury.arms), ())
        self.assertEqual(replace(mercury, rule_assertion=None, candidate_assertion=None).missing(), ("rule", "candidate"))
