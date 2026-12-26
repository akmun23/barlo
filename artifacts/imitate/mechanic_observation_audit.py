"""Public observation collisions and native mechanic-specific regression fixtures.

No trained policy, hidden identity, or private seed used to choose moves.
Native synthetic fixtures prove whether the existing model inputs distinguish
publicly different states or predict mechanical card flags correctly.
"""
from __future__ import annotations

import json
from pathlib import Path

import antezero_sim as sim
import numpy as np

CENTERS = {name: index - 2 for name, index, _ in sim.centers()}


def flat(game):
    pool = sim.StartPool()
    sid = pool.add_state(game.state_json())
    env = sim.BalatroCoreEnv(obs_hide_face_down=True)
    env.set_start(pool, sid, False)
    obs = np.zeros(8282, np.float32)
    env.reset_into(
        None, "MECHTEST", obs, np.zeros(44, np.float32),
        np.zeros(152, np.uint8), np.zeros((32, 3), np.int32),
        np.zeros(32, np.int32),
    )
    return obs


def group(obs, name):
    specs, _ = sim.balatro_obs_layout()
    _, off, rows, cols = next(x for x in specs if x[0] == name)
    return obs[off:off + rows * cols].reshape(rows, cols)


def clone_json(base, transform):
    g = base.clone()
    raw = json.loads(g.state_json())
    transform(raw)
    g.load_state(json.dumps(raw))
    return g


def orbital_collision():
    g = sim.Game("MECH001", "b_blue", 8)

    def orbital(hand):
        def set_target(raw):
            raw["blind_tags"]["Small"] = "tag_orbital"
            raw["orbital_choices"][0]["Small"] = hand
        return clone_json(g, set_target)

    a, b = orbital("Pair"), orbital("Flush")
    assert np.array_equal(flat(a), flat(b)), "legacy already distinguishes Orbital"
    # The alternative, factored encoder correctly distinguishes the named hand.
    assert not np.array_equal(a.encode()["tok_i"], b.encode()["tok_i"])
    qa, qb = a.clone(), b.clone()
    qa.step("skip")
    qb.step("skip")
    aa, bb = [json.loads(x.state_json())["hands"] for x in (qa, qb)]
    assert aa["Pair"]["level"] == 4 and bb["Pair"]["level"] == 1
    assert aa["Flush"]["level"] == 1 and bb["Flush"]["level"] == 4
    return {"flat_equal": True, "factored_equal": False,
            "after_skip_levels": [[aa["Pair"]["level"], aa["Flush"]["level"]],
                                  [bb["Pair"]["level"], bb["Flush"]["level"]]]}


def debuffed_flags():
    base = sim.Game("MECH001", "b_blue", 8)
    for name in ("j_pareidolia", "j_smeared", "j_scary_face"):
        base.inject(f"inject_joker {CENTERS[name]} 0 0")
    base.step("select")

    def disable(raw):
        raw["jokers"][0]["debuff"] = True
        raw["jokers"][1]["debuff"] = True

    disabled = clone_json(base, disable)
    actual = json.loads(disabled.state_json())["jokers"]
    assert actual[0]["debuff"] and actual[1]["debuff"]
    orig = group(flat(base), "hand")
    deb = group(flat(disabled), "hand")
    # Same hand, visible non-face non-stone cards still reported as face, and
    # every plain-suit card still gets a two-suit mask with Smeared debuffed.
    p = deb[(deb[:, 0] == 1) & (deb[:, 2] < 11)]
    assert len(p) > 0
    assert all(p[:, 24] == 1)
    assert all(p[:, 25:29].sum(1) == 2)
    assert np.array_equal(orig[:, 24:29], deb[:, 24:29])
    # The native score must actually lose Scary Face synergy.
    masks = [(m, s) for m, s, _ in base.exact_play_outcomes() if m.bit_count() == 1]
    scores = dict((m, s) for m, s, _ in disabled.exact_play_outcomes())
    changed = sum(abs(scores[m] - s) > 1e-6 for m, s in masks)
    assert changed
    return {"nonface_wrong": len(p), "single_card_scores_changed": changed,
            "same_face_suit_flags": True, "active_scores": masks,
            "debuffed_scores": [[m, scores[m]] for m, _ in masks]}


def shortlist_audit(nseeds=8):
    # Strong play-type and held-card synergies, not only flat additive order.
    families = [
        ("j_half", "j_scholar", "j_blueprint"),
        ("j_fibonacci", "j_hack", "j_blueprint"),
        ("j_baron", "j_mime", "j_shoot_the_moon"),
        ("j_triboulet", "j_sock_and_buskin", "j_photograph", "j_hanging_chad"),
        ("j_blackboard", "j_raised_fist", "j_blueprint"),
        ("j_wee", "j_hack", "j_hanging_chad"),
        ("j_jolly", "j_duo", "j_blueprint", "j_brainstorm"),
        ("j_odd_todd", "j_onyx_agate", "j_raised_fist"),
        ("j_splash", "j_photograph", "j_hanging_chad"),
        ("j_stencil", "j_half", "j_cavendish"),
    ]
    rows = []
    for family in families:
        for i in range(nseeds):
            g = sim.Game(f"MECHAUD{len(rows):04d}", "b_painted", 8)
            for name in family:
                g.inject(f"inject_joker {CENTERS[name]} 0 0")
            g.step("select")
            obs = g.encode(play_candidates=sim.MAX_CANDIDATES, build_previews=False, order_gain=False)
            top = [int(x[4]) for x in obs["ops"][:obs["n_ops"]] if x[0] == sim.OP_PLAY_TOP]
            masks = [int(c.split()[1]) for c in g.legal_codes() if c.startswith("play ")]
            # Every tested alternative shares the same independently generated
            # public future. Score-only deterministic families, no score selection
            # derived from original real RNG.
            h = g.clone()
            h.resample_hidden(f"MECHH{len(rows):04d}")
            a = h.exact_ordered_play_outcomes([[]], [([], m) for m in masks], False)[0, :, 0]
            vals = dict(zip(masks, a, strict=True))
            best = max(vals.values())
            chosen = max(vals[m] for m in top)
            if chosen < best:
                # A second separately seeded world must verify the score gap.
                h = g.clone()
                h.resample_hidden(f"MECHI{len(rows):04d}")
                b = h.exact_ordered_play_outcomes([[]], [([], m) for m in masks], False)[0, :, 0]
                vals2 = dict(zip(masks, b, strict=True))
                exact = max(vals, key=vals.get)
                verify = bool(float(vals2[exact]) > max(vals2[m] for m in top))
            else:
                verify = False
            rows.append(dict(family=family, root=len(rows), masks=len(masks),
                             best=float(best), best_present=float(chosen), verified=verify))
    return rows


if __name__ == "__main__":
    result = {"orbital": orbital_collision(), "debuff": debuffed_flags()}
    result["shortlist"] = shortlist_audit()
    rows = result["shortlist"]
    result["summary"] = {
        "fixtures": len(rows),
        "legal_play_masks": sum(x["masks"] for x in rows),
        "omitted_best": sum(x["best_present"] < x["best"] for x in rows),
        "confirmed_omissions": sum(x["verified"] for x in rows),
        "max_ratio": max((x["best"] + 1)/(x["best_present"] + 1) for x in rows),
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "shortlist"}, flush=True)
