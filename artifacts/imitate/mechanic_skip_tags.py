"""Own native skip-tag scenarios; test delayed and double-tag consequences."""
from __future__ import annotations

import json
from pathlib import Path

import antezero_sim as sim
from mechanic_observation_audit import CENTERS, clone_json


def raw(g):
    return json.loads(g.state_json())


def root(tag, jokers=()):
    g = sim.Game("TAGTEST", "b_anaglyph", 8)
    for name in jokers:
        g.inject(f"inject_joker {CENTERS[name]} 0 0")

    def setup(d):
        d["blind_tags"]["Small"] = f"tag_{tag}"
        d["orbital_choices"][0]["Small"] = "Pair"
        d["tag_info"] = [dict(key="tag_double", triggered=False, orbital=None)]
        d["dollars"] = 37
        d["hands_played"] = 7
        d["unused_discards"] = 4

    return clone_json(g, setup)


def skip(tag):
    g = root(tag)
    g.step("skip")
    return g


def multiple_effects():
    a = {}
    for tag, expected in (("economy", 114), ("skip", 47), ("handy", 51), ("garbage", 45)):
        g = skip(tag)
        assert raw(g)["dollars"] == expected
        a[tag] = expected

    g = skip("orbital")
    assert raw(g)["hands"]["Pair"]["level"] == 7
    a["orbital_pair_level"] = 7
    g = skip("juggle")
    g.step("select")
    assert raw(g)["temp_handsize"] == 6 and len(raw(g)["hand"]) == 14
    a["juggle_bonus_hand_size"] = 6
    g = skip("top_up")
    assert len(raw(g)["jokers"]) == 4
    a["top_up_jokers"] = 4
    g = skip("double")
    assert len(raw(g)["tag_info"]) == 2
    a["double_retained"] = 2
    g = skip("investment")
    assert len(raw(g)["tag_info"]) == 2 and raw(g)["dollars"] == 37

    def boss(d):
        d["blind_states"] = {"Small": "Skipped", "Big": "Defeated", "Boss": "Select"}
        d["blind_on_deck"] = "Boss"
        d["blind_choices"]["Boss"] = "bl_hook"
        d["round"] = 2

    def trivial_blind(d):
        d["blind"]["chips"] = 1

    def cashout_amount(q):
        q.step("select")
        q = clone_json(q, trivial_blind)
        q.step("play 1")
        assert q.phase == "round_eval"
        return raw(q)["round_dollars"]

    for do_boss in (False, True):
        q = clone_json(g, boss) if do_boss else g.clone()
        b = clone_json(q, lambda d: d.update(tag_info=[]))
        gain = cashout_amount(q) - cashout_amount(b)
        assert gain == (50 if do_boss else 0)
        a[f"investment_bonus_{'boss' if do_boss else 'big'}"] = gain

    # Skip advances progression but is not a won scoring round or a shop.
    g = root("economy", jokers=("j_throwback",))
    before = g.blinds_cleared
    g.step("skip")
    assert g.blinds_cleared == before + 1 and g.phase == "blind_select"
    assert raw(g)["blind_states"]["Small"] == "Skipped"
    a["native_blinds_cleared_also_counts_skips"] = True
    return a


if __name__ == "__main__":
    result = multiple_effects()
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(result)
