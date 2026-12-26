"""Training-only native archetype curriculum using own replayed StartPool states.

P1 adds rare, coherent Joker combinations to a bounded share of training
starts. P2 explores non-Pair play only when an unlocked declared hand is
currently native-legal, and only on Straight/Flush curriculum episodes.
Neither native inference, natural evaluation, or the actor schema is changed.
"""

from __future__ import annotations

import argparse
import collections
import json

import antezero_sim as sim
import numpy as np
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, StartPool
from experiment_multihorizon import options
from own_curriculum import OwnCurriculum

ARCHETYPES = {
    "chad_photo": ((114, "j_hanging_chad"), (77, "j_photograph")),
    "baron_mime": ((71, "j_baron"), (18, "j_mime")),
    "perkeo": ((149, "j_perkeo"),),
    "economy": ((41, "j_business"), (82, "j_mail")),
    "hack_fibonacci": ((35, "j_hack"), (30, "j_fibonacci")),
    "straight": ((68, "j_shortcut"), (48, "j_runner")),
    "flush": ((17, "j_four_fingers"),),
    "blueprint_photo": ((122, "j_blueprint"), (77, "j_photograph")),
}
SUIT_JOKERS = {
    "Diamonds": (1, "j_greedy_joker"),
    "Hearts": (2, "j_lusty_joker"),
    "Spades": (3, "j_wrathful_joker"),
    "Clubs": (4, "j_gluttenous_joker"),
}
PLANET_HANDS = (
    "Pair",
    "Three of a Kind",
    "Full House",
    "Four of a Kind",
    "Flush",
    "Straight",
    "Two Pair",
    "Straight Flush",
    "High Card",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
)
NONPAIR = tuple(i for i, a in enumerate(ACTIONS) if a.startswith("PLAY_") and a not in ("PLAY_PAIR", "PLAY_TWO_PAIR"))
PAIR = tuple(ACTIONS.index(a) for a in ("PLAY", "PLAY_PAIR", "PLAY_TWO_PAIR"))


def injection(raw, archetype):
    """Native injection codes; preserve naturally earned wealth and legal slots."""
    jokers = list(ARCHETYPES[archetype])
    existing = {j["key"] for j in raw["jokers"]}
    # All deck-card identities are public; neither deck order nor future seed
    # is used to choose a curriculum build.
    cards = [c for zone in ("deck", "hand", "discard") for c in raw[zone]]
    ranks = collections.Counter(c["rank"] for c in cards)
    suits = collections.Counter(c["suit"] for c in cards)
    faces = sum(ranks[i] for i in (11, 12, 13))
    if archetype in ("chad_photo", "blueprint_photo") and not faces and "j_pareidolia" not in existing:
        return None
    if archetype == "baron_mime" and ranks[13] < 2:
        return None
    if archetype == "economy" and not faces and "j_pareidolia" not in existing:
        jokers = [jokers[1]]  # Mail still has real value on Abandoned.
    if archetype == "hack_fibonacci" and sum(ranks[i] for i in (2, 3, 4, 5)) < 4:
        return None
    if archetype == "straight" and len(ranks) < 5:
        return None
    if archetype == "flush":
        if not suits:
            return None
        suit = max(sorted(suits), key=suits.get)
        if suits[suit] < 5:
            return None
        jokers.append(SUIT_JOKERS[suit])
    missing = [(idx, key) for idx, key in jokers if key not in existing]
    if len(raw["jokers"]) + len(missing) > raw["joker_limit"]:
        return None
    codes = [f"inject_joker {idx} 0 0" for idx, key in missing]
    if archetype == "perkeo" and not raw["consumables"] and raw["consumable_limit"] > 0:
        hands = raw["hands"]
        choices = [i for i, h in enumerate(PLANET_HANDS) if hands[h]["visible"]]
        planet = max(choices, key=lambda i: (hands[PLANET_HANDS[i]]["played"], hands[PLANET_HANDS[i]]["level"]))
        codes.append(f"inject_cons 1 {planet} 0")
    if not codes:
        return None  # Natural board already has these mechanics.
    return codes, {key for _, key in jokers}


def edited(pool, raw, archetype):
    option = injection(raw, archetype)
    if option is None:
        return None
    codes, wanted = option
    sid = pool._p.add_state(json.dumps(raw), codes)
    after = json.loads(pool._p.state_json(sid))
    assert wanted <= {j["key"] for j in after["jokers"]}, (archetype, wanted, after["jokers"])
    assert after["dollars"] == raw["dollars"] and after["ante"] == raw["ante"]
    assert after["back"] == raw["back"] and after["stake"] == raw["stake"] == 8
    assert after["state"] == raw["state"] == "BLIND_SELECT"
    assert len(after["jokers"]) <= after["joker_limit"]
    assert len(after["consumables"]) <= after["consumable_limit"]
    return sid, codes


def build_synergy(pool, natural, seed=2026122608, per_cell=2):
    """Inject only into verified own starts at ante 1–3; natural source remains immutable."""
    rng = np.random.default_rng(seed)
    buckets = collections.defaultdict(list)
    evidence = []
    for (d, a), ids in sorted(natural.items()):
        if a >= 3:
            continue
        # Reuse the already verified replay roots, not another simulation or
        # fabricated money/hand levels. Cache each visible build once per cell.
        ids = list(rng.permutation(ids))[:64]
        roots = [(int(sid), json.loads(pool._p.state_json(int(sid)))) for sid in ids]
        for name in ARCHETYPES:
            for src, raw in roots:
                item = edited(pool, raw, name)
                if item is None:
                    continue
                sid, codes = item
                buckets[name, d].append((int(sid), a + 1))
                evidence.append(
                    {"archetype": name, "deck": DECKS[d], "ante": a + 1, "source_sid": src, "sid": sid, "codes": codes}
                )
                if sum(x[1] == a + 1 for x in buckets[name, d]) >= per_cell:
                    break
    return buckets, evidence


def exposure(start_frac, update, updates):
    """Reserve at least 1-start_frac natural fresh games; anneal out all edited starts."""
    phase = max(0.0, update / max(1, updates))
    return min(0.20, 0.60 * start_frac) * max(0.0, min(1.0, (0.8 - phase) / 0.6))


def safe_nonpair_mask(native_mask, hands, selected):
    """P2 only where at least one currently playable non-Pair declaration exists.

    Do not mask if only generic/Pair/Two Pair is legal, even if discards remain.
    No impossible-action lock; native mask remains intact and PPO stores the
    exact sampling mask it uses. Return original array if no row changes.
    """
    choose = np.asarray(selected, dtype=bool) & (hands >= 3) & native_mask[:, NONPAIR].any(1)
    if not choose.any():
        return native_mask
    out = native_mask.copy()
    out[np.ix_(choose, PAIR)] = 0
    assert out[choose][:, NONPAIR].any(1).all()
    return out


class SynergyCurriculum(OwnCurriculum):
    updates = 20

    def __init__(self, seed, start_frac=0.35, focus_deck=None):
        self.round_update = -1
        self.synergy_ready = False
        super().__init__(seed, start_frac, focus_deck)
        self.synergy, self.evidence = build_synergy(self.pool, self.buckets, seed + 293)
        all_keys = list(self.synergy)
        self.keys = [k for k in all_keys if self.focus_deck is None or k[1] == self.focus_deck]
        self.archetypes = sorted({k[0] for k in self.keys})
        self.nonpair_lane = {}
        self.draws = collections.Counter()
        self.synergy_outcomes = collections.Counter()
        self.p2_rows = 0
        self.round_update = 0
        self.synergy_ready = True

    def refresh(self):
        super().refresh()
        if self.synergy_ready:
            self.round_update += 1
            print(
                json.dumps(
                    {
                        "synergy_update": self.round_update,
                        "edited_fraction": self.fraction(),
                        "draws": dict(self.draws),
                        "edited_terminal": dict(self.synergy_outcomes),
                        "p2_rows": self.p2_rows,
                    }
                ),
                flush=True,
            )

    def fraction(self):
        return exposure(self.start_frac, self.round_update, self.updates) if self.archetypes else 0.0

    def choose(self, env, lane):
        self.nonpair_lane[lane] = False
        u = self.rng.random()
        if u < self.fraction():
            # Uniform archetype, then eligible deck, then diverse actual bases;
            # high-frequency Pair builds cannot swamp the rare curricula.
            arch = str(self.rng.choice(self.archetypes))
            decks = [d for name, d in self.keys if name == arch]
            d = int(self.rng.choice(decks))
            sid, a = self.synergy[arch, d][int(self.rng.integers(len(self.synergy[arch, d])))]
            env.set_start(int(lane), self.pool, sid, True)
            self.nonpair_lane[lane] = arch in ("straight", "flush") and self.rng.random() < 0.5
            self.draws[arch] += 1
            return d, -a  # negative start_ante marks edited curriculum, never a fresh result
        if u < self.start_frac:
            k = int(self.rng.choice(120, p=self.start_p))
            d, a = divmod(k, 8)
            sid = int(self.rng.choice(self.buckets[d, a]))
            env.set_start(int(lane), self.pool, sid, True)
            self.draws["natural_replay"] += 1
            return d, a + 1
        d = int(self.rng.choice(15, p=self.fresh_p))
        env.set_start(int(lane), None, -1, False)
        env.set_deck(int(lane), DECKS[d], 8)
        self.draws["fresh"] += 1
        return d, 0

    def outcome(self, deck, start_ante, final_ante, won, terminated):
        super().outcome(deck, start_ante, final_ante, won, terminated)
        if start_ante < 0:
            self.synergy_outcomes["terminated" if terminated else "truncated"] += 1
            self.synergy_outcomes["won"] += int(won and terminated)

    def info(self):
        return {
            **super().info(),
            "synergy_fraction": self.fraction(),
            "synergy_roots": len(self.evidence),
            "synergy_by_arch": dict(collections.Counter(e["archetype"] for e in self.evidence)),
            "nonpair_train_only": True,
        }


def smoke():
    # Build small native Gold starts for every deck, exercise actual actor reset
    # and phase-advance legality, and compare untouched source state byte-wise.
    pool = StartPool()
    sources = {}
    natural = {}
    for d, deck in enumerate(DECKS):
        g = sim.Game(f"CURR-SMOKE-{d}", deck, 8)
        raw = g.state_json()
        sid = pool._p.add_state(raw, [])
        sources[sid] = pool._p.state_json(sid)
        natural[d, 0] = [sid]
    buckets, evidence = build_synergy(pool, natural, per_cell=1)
    assert len(evidence) >= 90 and all(pool._p.state_json(sid) == raw for sid, raw in sources.items())
    env = BalatroVecEnv(len(evidence), threads=2, **options())
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    active = np.ones(len(evidence), np.uint8)
    seeds = np.arange(82_800_000_000, 82_800_000_000 + len(evidence), dtype=np.uint64)
    try:
        for i, e in enumerate(evidence):
            env.set_start(i, pool, e["sid"], True)
        core.reset_active(seeds, active, *buf)
        assert np.all(buf[0][:, 10] == 1)
        select = ACTIONS.index("SELECT_BLIND")
        assert np.all(buf[2][:, select])
        act = np.full(len(evidence), select, np.int32)
        picks = np.full((len(evidence), 5), -1, np.int32)
        info = core.step_active(act, picks, active, *buf)
        assert not info["illegal"].any()
        assert buf[2].any(1).all()
        before = buf[2].copy()
        lock = safe_nonpair_mask(before, np.full(len(evidence), 3), np.ones(len(evidence), bool))
        assert np.array_equal(before, buf[2])
        assert lock.any(1).all() and np.all(lock <= before)
        print(
            json.dumps(
                {
                    "smoke_roots": len(evidence),
                    "by_arch": dict(collections.Counter(x["archetype"] for x in evidence)),
                    "actor_illegal": int(info["illegal"].sum()),
                    "locked_rows": int(np.any(lock != before, 1).sum()),
                    "sources_unchanged": len(sources),
                }
            ),
            flush=True,
        )
    finally:
        env.close()
    # Provable last resort: no declared alternative => no mask, independent of discard.
    case = np.zeros((3, len(ACTIONS)), np.uint8)
    case[:, PAIR] = 1
    case[1, NONPAIR[0]] = 1
    case[2, NONPAIR[0]] = 1
    after = safe_nonpair_mask(case, np.array([3, 3, 2]), np.ones(3, bool))
    assert np.array_equal(after[0], case[0]) and np.array_equal(after[2], case[2])
    assert after[1, NONPAIR[0]] and not after[1, list(PAIR)].any()
    assert exposure(0.35, 0, 20) <= 0.20 and exposure(0.35, 16, 20) == 0 and exposure(0.35, 20, 20) == 0


def smoke_actual():
    """Replay genuine own blind-select decisions; no fabricated state values."""
    from pathlib import Path
    from unittest.mock import patch

    path = Path(__file__).parent / "independent_prep/own_start_pool"
    rows = [json.loads(line) for line in (path / "index.jsonl").read_text().splitlines()]
    bank = collections.defaultdict(list)
    for r in rows:
        t = r["tags"]
        if t["state"] == "BLIND_SELECT" and t["ante"] <= 3:
            bank[DECKS.index(t["deck_name"]), t["ante"] - 1].append(r)
    pool = StartPool()
    natural = collections.defaultdict(list)
    before = {}
    counts = np.zeros((15, 8), int)
    for k, entries in sorted(bank.items()):
        for r in sorted(entries, key=lambda x: x["tags"]["n_jokers"])[:3]:
            sid = pool.add((path / "recordings" / r["rec"]).read_text(), [r["k"]])[0]
            if sid >= 0:
                natural[k].append(sid)
                counts[k] += 1
                before[sid] = pool._p.state_json(sid)
    _, evidence = build_synergy(pool, natural, per_cell=1)
    assert len(evidence) >= 300
    assert len({e["deck"] for e in evidence}) == 15
    assert all(pool._p.state_json(sid) == raw for sid, raw in before.items())
    checked = 0
    for start in range(0, len(evidence), 32):
        batch = evidence[start : start + 32]
        n = len(batch)
        env = BalatroVecEnv(n, threads=2, **options())
        core = env._core
        buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
        active = np.ones(n, np.uint8)
        seeds = np.arange(82_900_000_000 + start, 82_900_000_000 + start + n, dtype=np.uint64)
        try:
            for i, e in enumerate(batch):
                env.set_start(i, pool, e["sid"], True)
            core.reset_active(seeds, active, *buf)
            assert np.array_equal(buf[0][:, 10], [e["ante"] for e in batch])
            select = ACTIONS.index("SELECT_BLIND")
            ready = buf[2][:, select] > 0
            act = np.full(n, -1, np.int32)
            act[ready] = select
            picks = np.full((n, 5), -1, np.int32)
            info = core.step_active(act, picks, ready.astype(np.uint8), *buf)
            assert not info["illegal"].any()
            assert buf[2].any(1).all()
            checked += int(ready.sum())
        finally:
            env.close()

    # Real OwnCurriculum constructor and selection under a bounded replay bank;
    # selection is checked statistically without running model inference or GPU.
    with patch("own_curriculum.build_pool", return_value=(pool, natural, counts)):
        cur = SynergyCurriculum(41, 0.35)

    class Dummy:
        def set_start(self, *args):
            pass

        def set_deck(self, *args):
            pass

    dry = Dummy()
    starts = [cur.choose(dry, j % 64)[1] for j in range(20000)]
    fresh = sum(a == 0 for a in starts) / len(starts)
    synthetic = sum(a < 0 for a in starts) / len(starts)
    assert abs(fresh - 0.65) < 0.02 and abs(synthetic - 0.20) < 0.02
    assert cur.fresh_history.maxlen == 4000 and not cur.fresh_history
    cur.outcome(0, -2, 9, True, True)
    assert not cur.fresh_history
    cur.round_update = cur.updates
    assert cur.fraction() == 0
    cur.draws.clear()
    ends = [cur.choose(dry, j % 64)[1] for j in range(2000)]
    assert not any(a < 0 for a in ends)
    assert not any(cur.nonpair_lane.values())
    print(
        json.dumps(
            {
                "actual_sources": len(before),
                "edited_actual": len(evidence),
                "by_ante": dict(collections.Counter(e["ante"] for e in evidence)),
                "by_arch": dict(collections.Counter(e["archetype"] for e in evidence)),
                "actual_actor_steps": checked,
                "illegal": 0,
                "source_mutation": 0,
                "fresh_fraction": fresh,
                "synthetic_fraction": synthetic,
                "annealed_edited": 0,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--updates", type=int, default=5)
    args, _ = parser.parse_known_args()
    if args.smoke:
        smoke()
        smoke_actual()
        return
    # Isolated research entry point. The established trainer is used intact;
    # explicitly substitute the curriculum/arena only for this process.
    import selfplay_own as train

    SynergyCurriculum.updates = args.updates
    base_arena = train.Arena

    class SynergyArena(base_arena):
        def now(self):
            z = super().now()
            selected = np.array([self.curriculum.nonpair_lane.get(i, False) for i in range(self.n)])
            if self.curriculum.fraction() > 0 and selected.any():
                narrowed = safe_nonpair_mask(z[1], z[0][:, 10], selected)
                self.curriculum.p2_rows += int(np.any(narrowed != z[1], axis=1).sum())
                z[1] = narrowed
            return z

    train.OwnCurriculum = SynergyCurriculum
    train.Arena = SynergyArena
    train.main()


if __name__ == "__main__":
    main()
