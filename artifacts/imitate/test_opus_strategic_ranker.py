"""CPU only, no simulator games: `. artifacts/computed/env.sh`, then pytest this file from the repository root."""

import json
from types import SimpleNamespace

import numpy as np
import opus_strategic_ranker as sr
import pytest
import torch
from antezero_agent.env import ACTIONS, DECKS

A = {n: i for i, n in enumerate(ACTIONS)}
CENTER = {k: i + 1 for k, i in sr._centers.items()}
N_VERBS = 32


def synthetic(effect, seeds=100, worlds=(4, 12), rng_seed=0, width=6):
    """15 decks a seed, 4 arms a root, shared worlds; `effect` is the win probability per unit of column 0."""
    rng = np.random.default_rng(rng_seed)
    roots = seeds * len(DECKS)
    x = rng.normal(size=(roots, 4, width))
    p = np.clip(0.5 + effect * (x[..., 0] - x[:, :1, 0]), 0, 1)
    counts = np.zeros((roots, 4, 2, 4), int)
    for stage, n in enumerate(worlds):
        won = rng.random((roots, 1, n)) < p[..., None]  # one draw a world for all arms
        base = won[:, :1]
        counts[:, :, stage] = np.stack(
            [won.sum(-1), np.full((roots, 4), n), (won & ~base).sum(-1), (base & ~won).sum(-1)], -1
        )
    counts[:, 3, 1] = 0  # not graded again
    return dict(
        x=x.reshape(-1, width),
        names=np.array([f"c{i}" for i in range(width)]),
        root=np.repeat(np.arange(roots), 4),
        action=np.tile(np.arange(4), roots),
        counts=counts.reshape(-1, 2, 4),
        seed=np.repeat(np.arange(seeds) + 69_000_000_000, len(DECKS)),
        deck=np.tile(np.arange(len(DECKS)), seeds),
        shop=np.ones(roots, bool),
        ante=np.full(roots, 4),
        source=np.full(roots, "synthetic"),
    )


def test_all_decks_of_a_seed_share_a_part_and_every_part_is_used():
    d = synthetic(0.0)
    parts = np.array([sr.part(s) for s in d["seed"]]).reshape(-1, len(DECKS))
    assert (parts == parts[:, :1]).all() and set(parts[:, 0]) == set(range(-1, sr.FOLDS))


def test_moments_are_all_pairs_of_arms_in_common_worlds():
    d = synthetic(0.1, seeds=2)
    d["counts"][:, 1] = 0
    gram, cross = sr.moments(d, np.zeros(len(d["seed"]), int))
    g, c = 0, 0
    for arms in sr.arms_of(d):
        for i in arms:
            for j in arms:
                z, y = d["x"][i] - d["x"][j], d["counts"][i, 0, 0] - d["counts"][j, 0, 0]
                g, c = g + 4 * np.outer(z, z) / 8, c + z * y / 8  # 4 worlds; each pair twice, over 4 arms
    np.testing.assert_allclose(gram[0], g)
    np.testing.assert_allclose(cross[0], c, atol=1e-9)


def test_a_real_effect_is_found_and_confirmed_on_unseen_seeds():
    ranker, report = sr.fit(synthetic(0.08))
    assert report["enabled"] and report["slope"] > 0.7
    assert ranker["beta"][0] == pytest.approx(0.08, abs=0.02)
    assert (
        report["test"]["all_arms"]["lower"] > 0
        and report["test"]["graded_again"]["gains"] > report["test"]["graded_again"]["harms"]
    )


def test_no_effect_keeps_the_incumbent():
    enabled = [sr.fit(synthetic(0.0, rng_seed=s))[1]["enabled"] for s in range(20)]
    assert sum(enabled) <= 4


def test_no_differences_at_all_is_not_an_advantage():
    d = synthetic(0.0)
    d["counts"][..., 0], d["counts"][..., 2:] = 1, 0
    assert not sr.fit(d)[1]["enabled"]


def test_the_results_of_test_seeds_never_reach_the_ranker():
    d = synthetic(0.05)
    changed = {**d, "counts": d["counts"].copy()}
    held = np.array([sr.part(s) < 0 for s in d["seed"]])[d["root"]]
    changed["counts"][held] = changed["counts"][held][..., [0, 1, 3, 2]]
    changed["counts"][held, :, 0] = changed["counts"][held, :, 1] - changed["counts"][held, :, 0]
    (a, ra), (b, rb) = sr.fit(d), sr.fit(changed)
    assert torch.equal(a["beta"], b["beta"]) and torch.equal(a["inverse"], b["inverse"])
    assert all(a[k] == b[k] for k in ("slope", "scale", "caution", "enabled")) and ra["test"] != rb["test"]


def test_uncertain_and_equal_arms_keep_the_incumbent():
    assert sr.pick(np.array([0, 0.1]), np.array([0, 0.2]), 1.0) == 0
    assert sr.pick(np.array([0, 0.0]), np.array([0, 0.0]), 1.0) == 0
    assert sr.pick(np.array([0, 0.1, 0.12]), np.array([0, 0.01, 0.1]), 1.0) == 1


def test_cut_off_games_are_not_losses_and_graded_arms_are_matched_by_action():
    win, loss = [True, 9], [False, 5]
    t = sr.tables(
        dict(
            actions=[6, 7, 8],
            discovery=[[win, loss], [win, win], [win, None]],
            confirmation_actions=[6, 8],
            confirmation=[[loss, win], [win, loss]],
        )
    )
    assert t[1, 0].tolist() == [2, 2, 1, 0] and t[2, 0].tolist() == [0, 0, 0, 0]
    assert t[1, 1].tolist() == [0, 0, 0, 0] and t[2, 1].tolist() == [1, 2, 1, 1]


# --- Features and play ---------------------------------------------------------------------------------------------
def shop(cash=26):
    """A shop with one owned joker, a 6 dollar joker and a pack, and previews of both jokers."""
    obs, items, glob = np.zeros((1, 8282), np.float32), np.zeros((1, 78, 4), np.float32), np.zeros((1, 34), np.float32)
    obs[0, [sr.SHOP, sr.ANTE, sr.CASH, sr.JOKER_ROOM, sr.REROLL_COST, sr.INTEREST_CAP, sr.INTEREST, sr.N_JOKERS]] = (
        1,
        4,
        cash,
        5,
        5,
        25,
        1,
        1,
    )
    for row, key, price in ((24, "j_joker", 2), (54, "j_blueprint", 6), (66, "p_buffoon_normal_1", 4)):
        obs[0, sr.CARDS + sr.CARD_F * row + np.array([0, 1, 9, 10])] = 1, CENTER[key], price, price // 2
    glob[0, [7, sr.BOSS_LOG, sr.BOSS_RATIO, sr.BOSS_CLEAR]] = 1, -1, 0.4, 0.1
    items[0, 24], items[0, 54] = (-0.5, 0.2, 0, 1), (1.5, 1.6, 0.8, 1)
    return obs, items, glob


def look(*actions, deck="b_red", **kw):
    obs, items, glob = (np.repeat(z, len(actions), 0) for z in shop(**kw))
    f = sr.columns(
        obs,
        items,
        glob,
        np.zeros((len(actions), len(ACTIONS))),
        np.full(len(actions), DECKS.index(deck)),
        np.array([A[a] for a in actions]),
    )
    return {k: v.tolist() for k, v in f.items()}


def test_features_say_what_the_action_does():
    f = look("BUY_0", "SELL_JOKER_0", "END_SHOP", "OPEN_0")
    assert f["kind buy_joker"] == [1, 0, 0, 0] and f["kind sell_joker"] == [0, 1, 0, 0]
    assert f["card joker"] == [1, -1, 0, 0] and f["card buffoon"] == [0, 0, 0, 1]
    assert f["price"] == pytest.approx([0.6, -0.1, 0, 0.4])
    assert f["interest"] == pytest.approx([-0.2, 0, 0, -0.2])  # 26 -> 20 and 22 dollars: 4 instead of 5
    assert f["effect log"] == pytest.approx([0.75, -0.25, 0, 0])
    assert f["effect deficit"] == pytest.approx([0.5, -0.25, 0, 0])  # only up to what the boss needs
    assert f["effect clear"] == pytest.approx([0.7, -0.1, 0, 0], abs=1e-6)
    assert look("BUY_0", deck="b_green")["interest"] == [0]


def test_skip_features_name_the_tag_of_the_blind_on_offer():
    obs, items, glob = shop()
    obs[0, [sr.SHOP, sr.BLIND_SELECT, sr.ON_DECK]] = 0, 1, 2
    obs[0, sr.SKIP_TAGS : sr.SKIP_TAGS + 2], obs[0, sr.REWARDS : sr.REWARDS + 3] = (3, 8), (3, 4, 5)
    f = sr.columns(obs, items, glob, np.zeros((1, len(ACTIONS))), np.zeros(1, int), np.array([A["SKIP_BLIND"]]))
    assert [t for t in range(sr.N_TAGS) if f[f"tag {t}"][0]] == [7] and f["reward given up"][0] == pytest.approx(0.8)


class Inner:
    def act(self, model, dev, obs, *rest):
        self.picks = np.full((len(obs), 5), -1, np.int32)
        self.picks[obs[:, 1] == 1, 0] = 3
        return np.where(obs[:, 1] == 1, A["PLAY"], A["END_SHOP"]).astype(np.int32), self.picks


def ranker_file(tmp_path, weight, enabled=True, **kw):
    n = sr.names()
    beta = torch.zeros(len(n), dtype=torch.float64)
    beta[n.index("effect log")] = weight
    ck = dict(
        names=n,
        beta=beta,
        inverse=1e-6 * torch.eye(len(n), dtype=torch.float64),
        slope=1.0,
        scale=1.0,
        caution=2.0,
        enabled=enabled,
    )
    torch.save({**ck, **kw}, tmp_path / "r.pt")
    return tmp_path / "r.pt"


def play(ranker, monkeypatch, legal=("BUY_0", "SELL_JOKER_0", "END_SHOP", "OPEN_0")):
    """One round lane and one shop lane."""
    monkeypatch.setattr(sr, "policy_logp", lambda m, dev, obs, *z: np.zeros((len(obs), len(ACTIONS)), np.float32))
    obs, items, glob = (np.repeat(z, 2, 0) for z in shop())
    obs[0, sr.SHOP], obs[0, 1] = 0, 1
    mask = np.zeros((2, len(ACTIONS)), np.uint8)
    mask[1, [A[a] for a in legal]] = 1
    model = SimpleNamespace(sel_vmap=torch.full((len(ACTIONS),), -1))
    return ranker.act(
        model,
        torch.device("cpu"),
        obs,
        np.zeros((2, 44)),
        mask,
        np.zeros((2, N_VERBS, 3), int),
        np.zeros((2, 32), int),
        [glob, items, np.zeros((2, 64), int), np.zeros((2, 64, 2))],
        [0, 0],
    )


def test_only_the_shop_lane_changes_and_only_to_a_legal_better_action(tmp_path, monkeypatch):
    r = sr.StrategicRanker(ranker_file(tmp_path, 0.1), Inner())
    a, p = play(r, monkeypatch)
    assert (
        a.tolist() == [A["PLAY"], A["BUY_0"]]
        and p[0, 0] == 3
        and (p[1] == -1).all()
        and (r.changed, r.eligible) == (1, 1)
    )
    a, _ = play(r, monkeypatch, legal=("SELL_JOKER_0", "END_SHOP"))
    assert a.tolist() == [A["PLAY"], A["END_SHOP"]] and r.changed == 1


@pytest.mark.parametrize("kw", [dict(enabled=False), dict(scale=1e6)])
def test_switched_off_or_unsure_plays_exactly_as_the_inner_ranker(tmp_path, monkeypatch, kw):
    r = sr.StrategicRanker(ranker_file(tmp_path, 0.1, **kw), Inner())
    a, p = play(r, monkeypatch)
    assert a.tolist() == [A["PLAY"], A["END_SHOP"]] and p is r.inner.picks and r.changed == 0


def test_a_ranker_of_other_features_is_refused(tmp_path):
    with pytest.raises(ValueError, match="other features"):
        sr.StrategicRanker(ranker_file(tmp_path, 0.1, names=["price"]))


def test_a_trained_file_loads_and_plays(tmp_path, monkeypatch):
    n = sr.names()
    features, out = tmp_path / "f.npz", tmp_path / "r.pt"
    np.savez(features, **{**synthetic(0.05, seeds=30, width=len(n)), "names": np.array(n)})
    sr.train(SimpleNamespace(features=features, out=out, threads=1))
    assert json.loads(out.with_suffix(".json").read_text())["roots"]["test"] > 0
    play(sr.StrategicRanker(out, Inner()), monkeypatch)


def test_adaptive_world_blocks_preserve_extra_comparisons_and_independent_confirmation():
    win, loss = [True, 9], [False, 5]
    t = sr.tables(
        dict(
            actions=[6, 7, 8],
            discovery={"6": [loss] * 64, "7": [win] * 16, "8": [loss] * 8},
            confirmation_actions=[6, 8],
            confirmation=[[win] * 24, [loss] * 24],
        )
    )
    assert t.shape == (3, 5, 4)
    assert t[1, 0].tolist() == [8, 8, 8, 0]
    assert t[1, 2].tolist() == [8, 8, 8, 0]
    assert not t[1, 3:].any() and not t[2, 2:].any()
    assert t[2, 1].tolist() == [0, 24, 0, 24]
    d = dict(x=np.array([[0.0], [1.0], [-1.0]]), root=np.array([0, 0, 0]), counts=t, seed=np.array([1]))
    _, cross = sr.moments(d, np.array([0]))
    assert cross[0, 0] > 0
    with pytest.raises(ValueError):
        sr.tables(dict(actions=[6, 7], discovery={"6": [loss] * 8, "7": [win] * 5}))
