"""The puzzle labels: what is compared, and how a label turns into a training target."""

import pytest

antezero_sim = pytest.importorskip("antezero_sim")

import json  # noqa: E402
from itertools import combinations, permutations  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import puzzle_lab as pl  # noqa: E402
import puzzle_train as pt  # noqa: E402
import torch  # noqa: E402
from antezero_agent.env import ACTIONS, BalatroVecEnv  # noqa: E402
from antezero_agent.models.policy import Policy  # noqa: E402
from puzzle_order_compute import better_order, hand_plan, play_orders  # noqa: E402
from puzzle_views import first_views  # noqa: E402


def chad_state():
    """A hand with 8 8 in slots 1, 2 and 7 7 in slots 3, 4, and a joker that repeats the first scoring card."""
    pool = pl.StartPool()
    key = [c[0] for c in antezero_sim.centers()].index("j_hanging_chad")
    state = pool._p.state_json(pool._p.add_state(hand_state(), [f"inject_joker {key} 0 0"]))
    d = json.loads(state)
    assert [j["key"] for j in d["jokers"]] == ["j_hanging_chad"]
    assert [d["hand"][i]["rank"] for i in (1, 2, 3, 4)] == [8, 8, 7, 7]
    return state


def small_lab(state):
    """A Lab at one position, with a small untrained policy on the CPU."""
    lab = object.__new__(pl.Lab)
    lab.opts, lab.pool, lab.points, lab.view = pl.mh.options(), pl.StartPool(), [], []
    lab.add_points([lab.pool._p.add_state(state, [])])
    groups, _ = first_views(["b_red"])
    torch.manual_seed(5)
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    with torch.no_grad():
        model.sel_q[2].weight.normal_(std=.1)
    lab.net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    return lab


def shop_state():
    """A first shop with a joker for sale."""
    for i in range(40):
        g = antezero_sim.Game(f"SHOP{i}", "b_red", 8, False)
        g.step("select")
        d = json.loads(g.state_json())
        d["chips"] = 10**6
        g.load_state(json.dumps(d))
        g.step("play 1")
        g.step("cash_out")
        if json.loads(g.state_json())["shop_jokers"][0]["key"].startswith("j_"):
            return g.state_json()
    raise AssertionError("no shop with a joker")


def hand_state():
    g = antezero_sim.Game("PUZZLE", "b_red", 8, False)
    g.step("select")
    return g.state_json()


def test_exact_plays_cover_every_card_set_and_leave_the_state_alone():
    state = hand_state()
    n = len(json.loads(state)["hand"])
    plays = pl.exact_plays([pl.native(state)])
    assert len(plays) == sum(len(list(combinations(range(n), k))) for k in range(1, 6))
    assert all(p >= 0 and 0 <= c <= 1 for p, c in plays.values())


def test_a_won_blind_counts_as_one_and_a_lost_game_as_zero():
    res = {"won": np.array([0, 0, 1]), "cleared": np.array([1, 0, 0]), "value": np.array([[.4], [np.nan], [np.nan]]),
           "cash": np.array([[7.], [np.nan], [np.nan]]), "power": np.array([[.2], [np.nan], [np.nan]])}
    value, clear, cash, _ = pl.outcome(res, 3, 0)
    assert value.tolist() == [.4, 0, 1]
    assert clear.tolist() == [1, 0, 1]
    assert cash[0] == 7 and np.isnan(cash[1])


def test_an_edit_swaps_in_exactly_one_card_and_a_boss():
    state = pl.edited(hand_state(), {"sell": [], "inject": [], "boss": "bl_hook"})
    assert json.loads(state)["blind_choices"]["Boss"] == "bl_hook"
    pool = pl.StartPool()
    d = json.loads(pool._p.state_json(pool._p.add_state(state, ["inject_joker 0 0 0", "inject_cons 1 0 0"])))
    assert [j["key"] for j in d["jokers"]] == ["j_joker"]
    assert [c["key"] for c in d["consumables"]] == ["c_mercury"]


def test_targets_follow_sure_gains_and_ignore_noise():
    act = torch.tensor([[1, 2, 3, -1]])
    lp0 = torch.log(torch.tensor([[.6, .2, .1, 1.]]))
    flat = pt.target(lp0, act, torch.zeros(1, 4), torch.ones(1, 4), .005)
    assert torch.allclose(flat, torch.tensor([[.6, .2, .1, 0, .1]]), atol=1e-5)
    sure = pt.target(lp0, act, torch.tensor([[0, .03, 0, 0]]), torch.full((1, 4), .001), .005)
    noisy = pt.target(lp0, act, torch.tensor([[0, .03, 0, 0]]), torch.full((1, 4), .2), .005)
    assert sure[0, 1] > .95 and noisy[0, 1] < .25


def test_candidate_targets_never_reward_a_blunder():
    act = torch.tensor([[1, 2]])
    lp0 = torch.log(torch.tensor([[.5, .5]]))
    t = pt.target(lp0, act, torch.tensor([[0, -.2]]), torch.full((1, 2), .005), .005)
    assert t[0, 1] < .001


def test_a_world_that_refuses_the_action_is_reported_not_played():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    lab = pl.Lab(pl.mh.ROOT / "artifacts/multihorizon/critic.pt")
    root = lab.add([{"script": "seed PUZZLE deck b_red stake 8\nselect\n"}])[0]
    sell, play = pl.ACTIONS.index("SELL_JOKER_4"), pl.PLAY
    res = lab.run([(root, sell, (), 1), (root, play, (0, 1), 1)], 1)
    assert res["illegal"].tolist() == [True, False]
    assert res["cleared"][0] == 0


def test_an_offered_joker_costs_what_the_shop_asks_and_can_be_bought():
    names = {k for build, _ in pl.BUILDS for k in build.split()}
    assert all(pl.joker_card(f"j_{k}")["key"] == f"j_{k}" for k in names)  # every build names real jokers
    d = json.loads(shop_state())
    for key in ("j_baron", "j_blueprint", "j_juggler"):
        for off in (0, 25):
            old = json.dumps({**d, "discount_percent": off, "dollars": 30})
            new = pl.edited(old, {"sell": [], "boss": None, "offer": key})
            a, b = json.loads(old), json.loads(new)
            card = b["shop_jokers"][0]
            assert card["key"] == key and card["cost"] == int((card["base_cost"] + .5) * (100 - off) / 100)
            assert {k for k in a if a[k] != b[k]} == {"shop_jokers"}  # nothing else moves, such as the hand limit
            g = pl.native(new)
            g.step("buy 0")
            after = json.loads(g.state_json())
            assert after["jokers"][-1]["key"] == key and after["dollars"] == 30 - card["cost"]
            assert after["hand_limit"] == a["hand_limit"] + (key == "j_juggler")


def test_the_game_scores_cards_in_the_order_they_are_picked():
    state = chad_state()
    worlds = [pl.native(state, f"W{k}") for k in range(2)]
    got = play_orders(worlds, [(1, 2, 3, 4), (3, 4, 1, 2), (2, 1, 4, 3)])[:, :, 0]
    assert (got[:, 0] > got[:, 1]).all() and (got[:, 0] == got[:, 2]).all()
    lab = small_lab(state)
    env = BalatroVecEnv(1, threads=1, record=True, **lab.opts)
    env.set_start(0, lab.pool, lab.points[0], reseed=True)
    env.reset(np.zeros(1, np.uint64))
    env.step(np.array([pl.PLAY], np.int32), np.array([[3, 4, 1, 2, -1]], np.int32))
    done = [x for x in env._core.recorded_scripts([0])[0].splitlines() if x.startswith(("move_hand", "play"))]
    env.close()
    a, b = pl.native(state, "W0"), pl.native(state, "W0")
    moves, mask = hand_plan((3, 4, 1, 2))
    assert done[-1].startswith("play")
    for x in done:
        a.step(f"play {pl.mask_of(int(c) for c in x.split()[1:])}" if x.startswith("play") else x)
    for x in [f"move_hand {f} {t}" for f, t in moves] + [f"play {mask}"]:
        b.step(x)
    assert a.chips == b.chips > 0


def test_a_better_card_order_is_offered_only_where_it_scores_more_in_every_world():
    state = chad_state()
    worlds = [pl.native(state, f"W{k}") for k in range(3)]
    assert better_order(worlds, (3, 4, 1, 2), 1e9)[0] in (1, 2)
    assert better_order(worlds, (2, 1, 4, 3), 1e9) == (2, 1, 4, 3)
    assert better_order(worlds, (3, 4, 1, 2), 1) == (3, 4, 1, 2)  # both win the blind
    lab = small_lab(state)
    rows = pl.hand_candidates({"greedy": pl.PLAY, "picks": [3, 4, 1, 2]}, state, lab.view[0][2])
    assert rows[0] == (pl.PLAY, (3, 4, 1, 2), "policy")
    assert [c[0] in (1, 2) for a, c, why in rows if why == "better card order"] == [True]
    sets = [(a == pl.DISCARD, tuple(sorted(c))) for a, c, why in rows if why != "better card order"]
    assert len(sets) == len(set(sets))


def test_preparation_keeps_every_graded_order_through_masks_and_probabilities():
    lab = small_lab(chad_state())
    orders = [list(c) for c in permutations((1, 2, 3, 4))]
    jobs = [(0, pl.PLAY, c) for c in orders] + [(0, pl.DISCARD, [5, 0]), (0, pl.DISCARD, [0, 5]), (0, pl.PLAY, [6, 6])]
    lab_jobs = list(jobs)
    enc = pt.encode_pick_views(lab.net, lab.view)
    picks, sp, pm, lp = pt.graded_picks(lab, lab_jobs, enc)
    worlds = [pl.native(lab.pool._p.state_json(lab.points[0]), f"T{k}") for k in range(2)]
    mine = [[c for c in p.tolist() if c >= 0] for p in picks]
    assert mine[:24] == orders  # even equal immediate scores do not prove interchangeable futures
    score = {tuple(b): float(play_orders(worlds, [a])[0, 0, 0]) for a, b in zip(orders, mine, strict=False)}
    for a, b in zip(orders, mine, strict=False):  # one prepared action never stands for two scores
        assert score[tuple(b)] == play_orders(worlds, [a])[0, 0, 0]
    assert len(set(score.values())) == 2
    assert mine[24] == mine[25] and sorted(mine[24]) == [0, 5]  # a discard is a set
    assert lp[26] < pt.ILLEGAL and (lp[:26] > pt.ILLEGAL).all()
    # Every step's mask allows the choice made and exactly the cards still in the hand.
    n = len(json.loads(lab.pool._p.state_json(lab.points[0]))["hand"])
    for p, m in zip(mine[:24], pm[:24].tolist(), strict=True):
        for k in range(5):
            left = {i for i in range(n) if i not in p[:k]} if k < 5 else set()
            assert {i for i in range(24) if m[k] >> i & 1} == left
            assert bool(m[k] >> 24 & 1) == (k >= 1)


def test_the_loss_teaches_the_better_of_two_orders():
    lab = small_lab(chad_state())
    for q in lab.net.model.parameters():
        q.requires_grad_(True)
    good, bad = [1, 2, 3, 4], [3, 4, 1, 2]
    jobs = [(0, pl.PLAY, bad), (0, pl.PLAY, good)]
    enc = pt.encode_pick_views(lab.net, lab.view)
    picks, sp, pm, lp = pt.order_picks(lab.net, lab.view, jobs, enc, [False, False])
    assert picks[:, :4].tolist() == [bad, good] and lp[0] != lp[1]
    d = {"x": torch.from_numpy(np.concatenate(lab.view[0][:2]))[None], "mask": torch.from_numpy(lab.view[0][2].astype(bool))[None],
         "act": torch.full((1, 2), pl.PLAY), "picks": picks[None], "sp": sp[None], "pm": pm[None].long()}
    model, row = lab.net.model, torch.tensor([0])
    source = pt.BatchSource(d, model)

    def run():
        return pt.joint(model, source.batch(row), source.route(row), source.lens[row])[0]

    aim = pt.target(run().detach(), d["act"], torch.tensor([[0., .05]]), torch.zeros(1, 2), .005)
    before = (run()[0, 1] - run()[0, 0]).item()
    opt = torch.optim.Adam([q for n, q in model.named_parameters() if n.startswith("sel_")], lr=1e-2)
    for _ in range(20):
        opt.zero_grad()
        (aim * (aim.clamp(min=1e-9).log() - pt.with_rest(run(), d["act"]))).sum(1).mean().backward()
        opt.step()
    after = (run()[0, 1] - run()[0, 0]).item()
    assert after > before + 1


def test_joker_and_target_order_is_kept_exactly():
    pool, centers = pl.StartPool(), [c[0] for c in antezero_sim.centers()]
    death = "inject_cons 0 13 0"
    code = [f"inject_joker {centers.index(k)} 0 0" for k in ("j_joker", "j_cavendish", "j_blueprint")]
    lab = small_lab(pool._p.state_json(pool._p.add_state(hand_state(), [*code, death])))
    assert json.loads(lab.pool._p.state_json(lab.points[0]))["consumables"][0]["key"] == "c_death"
    reorder = ACTIONS.index("REORDER_JOKERS")
    use = [i for i, a in enumerate(ACTIONS) if a.startswith("USE") and lab.view[0][2][i]]
    jobs = [(0, reorder, list(c)) for c in permutations(range(3))] + [(0, use[0], [4, 1]), (0, use[0], [1, 4])]
    want = [c for _, _, c in jobs]
    picks, _, _, lp = pt.graded_picks(lab, jobs, pt.encode_pick_views(lab.net, lab.view))
    assert [[c for c in p.tolist() if c >= 0] for p in picks] == want
    assert (lp > pt.ILLEGAL).all() and len(set(lp.tolist())) == len(want)


def test_a_forced_card_is_played_first_and_never_listed():
    d = json.loads(chad_state())
    d["hand"][3]["highlighted"], d["hand"][3]["ability"]["forced_selection"] = 1, True
    state = json.dumps(d)
    lab = small_lab(state)
    assert pt.forced_cards(lab.view[0]) == (3,)
    rows = pl.hand_candidates({"greedy": pl.PLAY, "picks": [1, 2]}, state, lab.view[0][2])
    assert len(rows) > 3 and all(3 not in c and len(c) <= 4 for _, c, _ in rows)
    assert lab.legal([(0, a, c) for a, c, _ in rows]).all()
    jobs = [(0, pl.PLAY, [1, 2, 4]), (0, pl.PLAY, [4, 2, 1])]
    picks, _, _, lp = pt.graded_picks(lab, jobs, pt.encode_pick_views(lab.net, lab.view))
    assert (lp > pt.ILLEGAL).all()
    assert picks[:, :3].tolist() == [[1, 2, 4], [4, 2, 1]]  # the forced card is still first

def test_redealing_face_down_jokers_preserves_observed_legal_actions():
    pool = pl.StartPool()
    d = json.loads(pool._p.state_json(pool._p.add_state(hand_state(), ["inject_joker 0 0 0", "inject_joker 1 0 0",
                                                                         "inject_joker 2 0 0"])))
    for j in d["jokers"]:
        j["facing"] = "back"
    d["jokers"][0]["ability"]["eternal"] = True
    state = json.dumps(d)
    ids = pool._p.add_state(state, [])
    env = BalatroVecEnv(33, threads=2, **pl.mh.options())
    try:
        for i in range(33):
            env.set_start(i, pool, ids, reseed=i > 0)
        env.reset(np.arange(33, dtype=np.uint64) + pl.LAB_WORLDS)
        for buf in (env._obs, env._sel, env._masks, env._specs, env._hctx):
            assert (buf == buf[:1]).all()
        assert not env._masks[0, ACTIONS.index("SELL_JOKER_0")]
        assert env._masks[0, ACTIONS.index("SELL_JOKER_1")]
    finally:
        env.close()
    orders = set()
    for i in range(32):
        j = json.loads(pl.native(state, f"COND{i}").state_json())["jokers"]
        assert bool(j[0]["ability"]["eternal"])
        assert not any(c["ability"]["eternal"] for c in j[1:])
        orders.add(tuple(c["key"] for c in j))
    assert len(orders) > 1

def test_identity_reorder_gate_survives_snapshot_without_mutating_original():
    pool = pl.StartPool()
    centers = [c[0] for c in antezero_sim.centers()]
    ids = pool._p.add_state(hand_state(), [f"inject_joker {centers.index(k)} 0 0"
                                          for k in ("j_joker", "j_cavendish")])
    reorder = ACTIONS.index("REORDER_JOKERS")
    env = BalatroVecEnv(1, threads=1, **pl.mh.options())
    restored = BalatroVecEnv(2, threads=1, **pl.mh.options())
    try:
        env.set_start(0, pool, ids, reseed=False)
        env.reset(np.array([1], np.uint64))
        assert env._masks[0, reorder]
        result = env.step(np.array([reorder], np.int32), np.array([[0, 1, -1, -1, -1]], np.int32))[-1]
        assert not result["illegal"][0] and not env._masks[0, reorder]
        locked = pool._p.with_reorder_lock(ids, True)
        assert locked != ids and pool._p.with_reorder_lock(locked, True) == locked
        restored.set_start(0, pool, locked, reseed=False)
        restored.set_start(1, pool, ids, reseed=False)
        restored.reset(np.array([1, 1], np.uint64))
        assert restored._masks[:, reorder].tolist() == [0, 1]
        for a, b in zip((env._obs, env._sel, env._masks, env._specs, env._hctx),
                        (restored._obs, restored._sel, restored._masks, restored._specs, restored._hctx), strict=True):
            np.testing.assert_array_equal(a[0], b[0])
    finally:
        env.close()
        restored.close()

def test_preview_features_follow_root_identity_and_actual_forced_mask(tmp_path):
    from puzzle_extras import FEATURE_VERSION, Seen
    from puzzle_snapshots import root_keys

    rows = [{"script": "seed A deck b_red stake 8", "seed": 1},
            {"script": "seed B deck b_red stake 8", "seed": 2}]
    keys = torch.from_numpy(root_keys(rows))
    file = tmp_path / "seen.pt"
    # All cards happen to occur in the only legal set, but none is forced.
    torch.save({"feature_version": FEATURE_VERSION, "root_id": keys, "facts": torch.tensor([[10.], [20.]]), "fool": torch.tensor([1, 2]),
                "forced": torch.tensor([0, 4], dtype=torch.int32), "start": torch.tensor([0, 1, 2]),
                "plays": torch.tensor([31, 7], dtype=torch.int32), "share": torch.tensor([.1, .2]),
                "clear": torch.tensor([0., 0.])}, file)
    seen = Seen([file], "cpu", keys.flip(0))
    batch = seen.batch(torch.tensor([0, 1]))
    assert batch["facts"].flatten().tolist() == [20., 10.]
    assert batch["plays"].flatten().tolist() == [7, 31]
    assert batch["forced"].tolist() == [4, 0]
    with pytest.raises(ValueError, match="exact prepared root"):
        Seen([file], "cpu", torch.zeros_like(keys))

def test_draw_facts_respect_stone_wild_smeared_and_shortcut():
    from puzzle_extras import draw_features

    def card(rank, suit, key="c_base"):
        return {"rank": rank, "suit": suit, "key": key, "facing": "front", "debuff": False}

    def joker(key):
        return {"key": key, "facing": "front", "debuff": False}

    d = {"hand": [card(2, "Hearts"), card(3, "Diamonds"), card(4, "Clubs", "m_wild")],
         "deck": [card(5, "Hearts", "m_stone"), card(5, "Clubs", "m_wild"),
                  card(14, "Hearts"), card(6, "Spades")],
         "jokers": [joker("j_smeared"), joker("j_four_fingers"), joker("j_shortcut")]}
    flush, flush_outs, straight_outs, ready = draw_features(d)
    assert (flush, flush_outs, straight_outs, ready) == (.6, .5, .75, 0.)  # Ace-low is an additional out
    d["jokers"] = []
    assert draw_features(d) == (.4, .5, 0., 0.)
