"""`BalatroCoreVecEnv.computed` through a built wheel, stepped as artifacts/imitate/fresh_eval.py does.

    python test_hidden_invariance.py SITE

What a player cannot see must not change it: which joker a Hex left face down, which cards were discarded unseen. And
what the player's own actions showed of the face-down jokers must.
"""

import copy
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import antezero_sim as sim  # noqa: E402

N = 24
HEX = "inject_cons 2 12 0"
ACT_PLAY, ACT_SELL_JOKER, ACT_USE_CONS = 0, 41, 71


def before_boss(seed, boss, jokers=()):
    """A game about to select `boss` in ante 8, whose blind no hand here beats."""
    keys = [c[0] for c in sim.centers()]
    g = sim.Game(seed, "b_red", 1)
    d = json.loads(g.state_json())
    d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 8, "Boss", boss
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(d))
    for key, eternal in jokers:
        g.inject(f"inject_joker {keys.index(key)} 0 {int(eternal)}")
    return g


class Envs:
    """`n` slots that start from `states`, redealt by their seeds with `reseed`."""

    def __init__(self, states, reseed):
        self.n = n = len(states)
        self.core, self.pool = sim.BalatroCoreVecEnv(n, 2, obs_hide_face_down=True), sim.StartPool()
        for i, state in enumerate(states):
            self.core.set_start(i, self.pool, self.pool.add_state(state, allow_history_loss=True), reseed)
        self.live = np.ones(n, np.uint8)
        self.out = [
            np.zeros((n, 8282), np.float32),
            np.zeros((n, 44), np.float32),
            np.zeros((n, 153), np.uint8),
            np.zeros((n, 33, 3), np.int32),
            np.zeros((n, 32), np.int32),
        ]
        self.core.reset_active(np.arange(n, dtype=np.uint64), self.live, *self.out)

    def step(self, action, picks=()):
        cards = np.full((self.n, max(sim.balatro_selection_limits())), -1, np.int32)
        cards[:, : len(picks)] = picks
        info = self.core.step_active(np.full(self.n, action, np.int32), cards, self.live, *self.out)
        assert not (info["illegal"] | info["terminated"] | info["truncated"]).any()

    def looks(self):
        return self.core.policy_fingerprints(np.arange(self.n, dtype=np.int64), *self.out)

    def computed(self):
        n = self.n
        comp = [
            np.zeros((n, 34), np.float32),
            np.zeros((n, 78, 4), np.float32),
            np.zeros((n, 64), np.int32),
            np.zeros((n, 64, 2), np.float32),
        ]
        self.core.computed(self.live, *comp)
        assert (comp[0][:, 0] == 1).all(), "no play was previewed"
        return comp

    def assert_alike(self, what):
        assert len(set(self.looks())) == 1, f"{what}: the worlds look different"
        for i, a in enumerate(self.computed()):
            assert (a == a[:1]).all(), f"{what}: computed array {i} tells hidden worlds apart"


def hex_survivor():
    """Worlds with the jokers in other orders, and then with another joker left. The eternal one always stays."""
    jokers = [("j_joker", False), ("j_cavendish", False), ("j_half", False), ("j_triboulet", True)]
    for eternal in (0, 1):
        g = before_boss("HEXED", "bl_final_acorn", jokers[: 3 + eternal])
        g.step("select")
        g.inject(HEX)
        env = Envs([g.state_json()] * N, True)
        env.assert_alike("before the Hex")
        sells = env.out[2][:, ACT_SELL_JOKER : ACT_SELL_JOKER + 3 + eternal]
        assert (sells.sum(1) == 3).all(), "each joker but the eternal one can be sold"
        env.step(ACT_USE_CONS)
        if eternal:
            # The slots tell which side of the eternal joker the other one lies on, or that none is left.
            looks = env.looks()
            comp = env.computed()
            for look in set(looks):
                rows = [i for i in range(N) if looks[i] == look]
                assert all((a[rows] == a[rows[:1]]).all() for a in comp), "a Hex's survivor shows"
        else:
            env.assert_alike("after the Hex")


def unseen_discards():
    """The House deals the hand face down: the cards discarded from it stay unseen."""
    g = before_boss("HOUSE", "bl_house")
    g.step("select")
    g.step("discard 31")
    Envs([g.state_json()] * N, True).assert_alike("after an unseen discard")


def evidence_is_used():
    """The same state twice, but one env took the play that led there itself: only it knows what the play showed."""
    jokers = [(k, False) for k in ("j_joker", "j_cavendish", "j_half", "j_abstract")]
    for t in range(10):
        g = before_boss(f"SEEN{t}", "bl_final_acorn", jokers)
        followed = Envs([g.state_json()], False)
        g.step("select")
        g.step("play 3")
        loaded = Envs([g.state_json()], False)
        followed.step(ACT_PLAY, (0, 1))
        # Legacy dump loading explicitly initializes the last-hand score,
        # chips and mult to zero (dump/read.rs). Compare every other visible
        # field, and require a change specifically in scoring candidate values,
        # not in the computed last-hand metadata.
        off = next(g[1] for g in sim.balatro_obs_layout()[0] if g[0] == "round_ctx")
        a, b = followed.out[0].copy(), loaded.out[0].copy()
        a[:, off : off + 4] = b[:, off : off + 4] = 0
        assert np.array_equal(a, b), "the env played another game"
        assert all(np.array_equal(a, b) for a, b in zip(followed.out[1:], loaded.out[1:], strict=True))
        if not np.array_equal(followed.computed()[3], loaded.computed()[3]):
            return
    raise AssertionError("no play told the policy anything of the face-down jokers")


def stone_pips():
    """All actor arrays and token previews depend on visible Stone facts only."""
    def pair(d, zone, idx=0):
        worlds = []
        for rank, suit, card in ((2, "Spades", "S_2"), (14, "Diamonds", "D_A")):
            state = copy.deepcopy(d)
            state[zone][idx].update(
                key="m_stone", rank=rank, suit=suit, card=card,
                suit_nominal_original=0.004 if suit == "Spades" else 0.001,
            )
            g = sim.Game("STONEPY", "b_red", 1)
            g.load_state(json.dumps(state))
            worlds.append(g)
        return worlds

    def arrays(worlds):
        env = Envs([g.state_json() for g in worlds], False)
        n = len(worlds)
        comp = [
            np.zeros((n, 34), np.float32), np.zeros((n, 78, 4), np.float32),
            np.zeros((n, 64), np.int32), np.zeros((n, 64, 2), np.float32),
            np.zeros((n, 373), np.float32),
        ]
        env.core.computed(env.live, *comp)
        return env.out + comp

    def alike(worlds, where):
        for i, a in enumerate(arrays(worlds)):
            assert np.array_equal(a[0], a[1]), f"{where}: actor buffer {i} reveals Stone pips"
        a, b = [g.encode(play_candidates=8, deck_tokens=True, build_previews=True, order_gain=True) for g in worlds]
        assert all(np.array_equal(a[k], b[k]) for k in a), f"{where}: token preview reveals Stone pips"

    for vampire in (False, True):
        base = sim.Game("STONEPY", "b_red", 1)
        if vampire:
            base.inject("inject_joker 67 0 0")
        base.step("select")
        d = json.loads(base.state_json())
        d["blind"]["chips"] = 100000
        for zone in ("hand", "deck"):
            worlds = pair(d, zone)
            alike(worlds, f"{zone} / Vampire={vampire}")
        # A non-Stone pips change is truly visible and must not be masked.
        worlds = pair(d, "hand")
        for g in worlds:
            state = json.loads(g.state_json())
            state["hand"][0]["key"] = "c_base"
            g.load_state(json.dumps(state))
        visible = arrays(worlds)
        assert not np.array_equal(visible[0][0], visible[0][1]), "visible non-Stone pips disappeared"

        worlds = pair(d, "hand")
        varied = set()
        for i in range(8):
            x, y = [g.clone() for g in worlds]
            for g in (x, y):
                g.resample_hidden(f"STONE-PUBLIC-{i}")
            a, b = [json.loads(g.state_json())["hand"][0] for g in (x, y)]
            assert (a["rank"], a["suit"]) == (b["rank"], b["suit"])
            varied.add((a["rank"], a["suit"]))
            alike([x, y], "common public Stone reseed")
        assert len(varied) > 1

        # A bought Stone can be offered with its concealed original pips.
        d["blind"]["chips"] = 1
        base.load_state(json.dumps(d))
        base.step("play 1")
        base.step("cash_out")
        shop = json.loads(base.state_json())
        assert shop["shop_open"] and shop["shop_jokers"]
        card = copy.deepcopy(d["hand"][0])
        card["sort_id"] = shop["shop_jokers"][0]["sort_id"]
        shop["shop_jokers"][0] = card
        alike(pair(shop, "shop_jokers"), f"offered Stone / Vampire={vampire}")


def public_history_context():
    """The dormant sidecar distinguishes remembered facts without changing actor shapes."""
    base = json.loads(sim.Game("HISTORYPY", "b_red", 8).state_json())

    def pair(a, b):
        env = Envs([json.dumps(a), json.dumps(b)], False)
        n = len(env.live)
        comp = [
            np.zeros((n, 34), np.float32),
            np.zeros((n, 78, 4), np.float32),
            np.zeros((n, 64), np.int32),
            np.zeros((n, 64, 2), np.float32),
            np.zeros((n, 373), np.float32),
        ]
        env.core.computed(env.live, *comp)
        return env, env.out + comp

    # These are genuine flat/computed aliases in both V19 and V20.
    pairs = []
    a = copy.deepcopy(base)
    a["blind_tags"]["Small"] = "tag_orbital"
    a["orbital_choices"] = [{"ante": 1, "Small": "Pair", "Big": None, "Boss": None}]
    b = copy.deepcopy(a)
    b["orbital_choices"][0]["Small"] = "Flush"
    pairs.append(("orbital", a, b, 0, 2))
    for key, value in (("unused_discards", 15), ("ecto_minus", 3)):
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        b[key] = value
        pairs.append((key, a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a["planets_used"], b["planets_used"] = ["c_mercury"], ["c_venus"]
    pairs.append(("planet identities", a, b, 2, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    b["bosses_used"]["bl_hook"] += 1
    pairs.append(("announced bosses", a, b, 1, 0))
    for key, value in (("temp_handsize", 3), ("gros_michel_extinct", True)):
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        b[key] = value
        pairs.append((key, a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    b["consumeable_usage_total"]["tarot"] = 5
    pairs.append(("tarot usage", a, b, 1, 0))
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    a["used_vouchers"] = b["used_vouchers"] = ["v_directors_cut"]
    a["dollars"] = b["dollars"] = 0
    b["boss_rerolled"] = True
    pairs.append(("unaffordable reroll", a, b, 1, 0))
    for name, a, b, history_count, tag_count in pairs:
        env, arrays = pair(a, b)
        assert all(np.array_equal(z[0], z[1]) for z in arrays), name
        history = env.core.public_history_contexts_v1([0, 1])
        tags = env.core.tag_contexts([0, 1])
        assert len(history[0]) == 48
        assert np.count_nonzero(np.asarray(history[0]) != history[1]) == history_count, name
        assert np.count_nonzero(np.asarray(tags[0]) != tags[1]) == tag_count, name

    g = sim.Game("MOREALIASES", "b_red", 8, True)
    g.step("select")
    g.step("discard 1")
    a = json.loads(g.state_json())
    b = copy.deepcopy(a)
    b["discard"][0].update(card="C_2", rank=2, suit="Clubs", suit_nominal_original=0.002)
    env, _ = pair(a, b)
    discard = env.core.public_discard_contexts_v1([0, 1])
    assert len(discard[0]) == 53 and sum(discard[0]) == sum(discard[1]) == 1
    assert np.count_nonzero(np.asarray(discard[0]) != discard[1]) == 2
    for d in (a, b):
        d["discard"][0]["ability"]["wheel_flipped"] = True
    env, _ = pair(a, b)
    assert not np.asarray(env.core.public_discard_contexts_v1([0, 1])).any()

    # Same remembered count: swapping the played marker of two identical
    # hidden deck copies must not reveal their latent physical identity.
    a = copy.deepcopy(base)
    a["blind_choices"]["Boss"] = "bl_pillar"
    a["deck"][1] = copy.deepcopy(a["deck"][0])
    a["deck"][0]["ability"]["played_this_ante"] = True
    b = copy.deepcopy(a)
    b["deck"][0]["ability"]["played_this_ante"] = False
    b["deck"][1]["ability"]["played_this_ante"] = True
    for i in range(8):
        states = []
        for state in (a, b):
            g = sim.Game("HISTORYPY", "b_red", 8)
            g.load_state(json.dumps(state))
            g.resample_hidden(f"PUBLIC-PILLAR-{i}")
            states.append(json.loads(g.state_json()))
        env, arrays = pair(*states)
        assert all(np.array_equal(z[0], z[1]) for z in arrays)
        assert np.array_equal(*env.core.public_history_contexts_v1([0, 1]))


def preview_cache_reset_isolation():
    """Cold reset paths must agree with an independent fresh lane/token encoder."""
    # The successor adds the held-order action and widens its ordered picks.
    # This fixture supports both exact pre-successor and successor native ABIs;
    # it is not an actor compatibility adapter.
    successor = hasattr(sim, "balatro_selection_limits")
    width = max(sim.balatro_selection_limits()) if successor else 5
    actions, verbs = (153, 33) if successor else (152, 32)
    live = np.ones(1, np.uint8)
    seed = np.array([85550114], np.uint64)

    def core():
        env = sim.BalatroCoreVecEnv(1, 1, max_steps=1, obs_hide_face_down=True)
        out = [np.zeros((1, sim.balatro_obs_layout()[1]), np.float32), np.zeros((1, 44), np.float32),
               np.zeros((1, actions), np.uint8), np.zeros((1, verbs, 3), np.int32), np.zeros((1, 32), np.int32)]
        return env, out

    def observe(env, out):
        c = [np.zeros((1, 34), np.float32), np.zeros((1, 78, 4), np.float32),
             np.zeros((1, 64), np.int32), np.zeros((1, 64, 2), np.float32), np.zeros((1, 373), np.float32)]
        env.computed(live, *c)
        return [v.copy() for v in out] + c

    fresh, fo = core()
    fresh.set_deck(0, "b_plasma", 8)
    fresh.reset_active(seed, live, *fo)
    expected = observe(fresh, fo)
    for mode in ("active", "all", "automatic"):
        warm, wo = core()
        warm.set_deck(0, "b_yellow", 8)
        warm.reset_active(seed, live, *wo)
        prior = observe(warm, wo)
        assert not np.array_equal(prior[5], expected[5]), "fixture has no meaningful capacity difference"
        warm.set_deck(0, "b_plasma", 8)
        if mode == "active":
            warm.reset_active(seed, live, *wo)
        elif mode == "all":
            warm.reset_all(seed, *wo)
        else:
            info = warm.step_all(np.array([2], np.int32), np.full((1, width), -1, np.int32), seed, *wo)
            assert info["truncated"][0] and not info["illegal"][0]
        actual = observe(warm, wo)
        assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True)), f"stale preview on {mode} reset"

    for raw in ("CACHE0", "CACHE1", "CACHE2"):
        yellow, plasma = sim.Game(raw, "b_yellow", 8), sim.Game(raw, "b_plasma", 8)
        yellow.encode()
        yellow.load_state(plasma.state_json())
        a, b = yellow.encode(), plasma.encode()
        assert all(np.array_equal(a[k], b[k]) for k in a), "stale token preview after load_state"



if __name__ == "__main__":
    hex_survivor()
    unseen_discards()
    evidence_is_used()
    stone_pips()
    public_history_context()
    preview_cache_reset_isolation()
    print("ok")
