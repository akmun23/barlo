"""Mechanic-aware candidate labels beyond score: public state changes.

The fixtures show exact opposing future effects even when native scoring
and cash-delta features tie. Labels come from own native simulation only.
Outcomes are public after resolution (not privileged original RNG), and
should be averaged over independent futures for chance-sensitive actions.
"""
from __future__ import annotations

import json
from pathlib import Path

import antezero_sim as sim
import numpy as np
from mechanic_observation_audit import CENTERS, clone_json


def observed(game):
    o = game.encode(
        play_candidates=0, deck_tokens=True, build_previews=False,
        order_gain=False,
    )
    i, f = o["tok_i"], o["tok_f"]
    zones = {
        str(zone): {
            "i": i[i[:, 0] == zone, :].tolist(),
            "f": f[i[:, 0] == zone, :26].tolist(),
        }
        for zone in (2, 3, 10)
    }
    # Native token zones: visible jokers, consumables, hand type.
    # No invisible identity, original RNG or original seed inspected.
    return {
        "zones": zones,
        "public_cash": float(o["glob_f"][7]) * 25,
        "public_card_count": float(o["glob_f"][20]) * 52,
    }


def fixture(jokers=(), target=300):
    game = sim.Game("MECH001", "b_blue", 8)
    for name in jokers:
        game.inject(f"inject_joker {CENTERS[name]} 0 0")
    game.step("select")

    def setup(raw):
        raw["blind"]["chips"] = target
        a, b = raw["hand"][:2]
        for field in ("rank", "suit", "card", "suit_nominal_original"):
            b[field] = a[field]
        b["seal"] = "Blue"

    return clone_json(game, setup)


def native(game, commands, seed):
    clone = game.clone()
    clone.resample_hidden(seed)
    orig = observed(clone)
    for cmd in commands:
        clone.step(cmd)
    after = observed(clone)
    return clone, {"before": orig, "after": after}


def blue_seal():
    game = fixture(target=10)
    outputs = []
    for world in range(3):
        q, a = native(game, ["play 1"], f"SEALB{world}")
        r, b = native(game, ["play 2"], f"SEALB{world}")
        # Score, blind clear, money and loss all tie, but held blue seal
        # generates a useful planet that the model never sees in a score label.
        scores = game.exact_ordered_play_outcomes([[]], [([], 1), ([], 2)], False)[0]
        np.testing.assert_array_equal(scores[0], scores[1])
        assert len(a["after"]["zones"]["3"]["i"]) == 1
        assert len(b["after"]["zones"]["3"]["i"]) == 0
        assert json.loads(q.state_json())["consumables"][0]["key"] == "c_pluto"
        assert not json.loads(r.state_json())["consumables"]
        outputs.append({"native_score_cash": scores.tolist(), "branches": [a, b]})
    return outputs


def dna():
    game = fixture(jokers=("j_dna",))
    # Since both cards score the same amount, clone composition is the only
    # differentiator; a blue seal clone adds future passive Planet generation.
    outputs = []
    for world in range(3):
        q, a = native(game, ["play 1"], f"DNAB{world}")
        r, b = native(game, ["play 2"], f"DNAB{world}")
        scores = game.exact_ordered_play_outcomes([[]], [([], 1), ([], 2)], False)[0]
        np.testing.assert_array_equal(scores[0], scores[1])
        assert abs(a["after"]["public_card_count"] - 53) < 1e-4
        assert abs(b["after"]["public_card_count"] - 53) < 1e-4
        # Synthetic verification of actual deck composition, not a feature
        # that sees any unobserved sort order or future card position.
        def seals(v):
            d = json.loads(v.state_json())
            return sum(c["seal"] == "Blue" for zone in ("hand", "deck", "discard") for c in d[zone])
        assert seals(q) == 1 and seals(r) == 2
        outputs.append({"native_score_cash": scores.tolist(),
                        "blue_seals": [seals(q), seals(r)], "branches": [a, b]})
    return outputs


def green_joker():
    game = fixture(jokers=("j_green_joker",))
    def grow(raw):
        raw["jokers"][0]["ability"]["mult"] = 20
    game = clone_json(game, grow)
    # Both discards spend one discard/produce zero score; a play grows joker.
    # Directly derived state-change target teaches the resource cost.
    outs = []
    for world in range(3):
        q, a = native(game, ["discard 1"], f"GREENJ{world}")
        r, b = native(game, ["play 1"], f"GREENJ{world}")
        multis = [json.loads(v.state_json())["jokers"][0]["ability"]["mult"] for v in (q, r)]
        assert multis == [19, 21]
        outs.append({"mult": multis, "branches": [a, b]})
    return outs


if __name__ == "__main__":
    result = {"blue_seal": blue_seal(), "dna": dna(), "green_joker": green_joker()}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print("Three mechanic families, nine independent paired native transitions passed.")
