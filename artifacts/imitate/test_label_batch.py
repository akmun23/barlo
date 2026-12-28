"""Labels must agree with positions whose answer is known beforehand."""
import hashlib
from types import SimpleNamespace

import antezero_sim as native
import label_batch as lb
import numpy as np
import pytest
import successor_actor as exact
import torch
from antezero_agent.env import BalatroVecEnv, StartPool
from antezero_agent.models import _make
from antezero_agent.models.policy import Policy
from successor_mechanic_candidates import VMAP, successor_candidate_arms

from barlo.eval import research_options

CONFIG = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])
PLAY = lb.NAMES.index("PLAY")


def decided(packet, row):
    """A play that surely clears the blind and one that surely does not."""
    sure = [m for m, (_, clear) in zip(packet.plays[row], packet.values[row], strict=True) if m > 0 and clear == 1]
    miss = [m for m, (share, clear) in zip(packet.plays[row], packet.values[row], strict=True) if m > 0 and clear == 0 and share < .9]
    return (sure[0], miss[-1]) if sure and miss else None


def last_hand(obs, packet, row):
    return obs[13] == 1 and decided(packet, row) is not None


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(5)
    env = BalatroVecEnv(1, threads=1, **research_options())
    model = exact.initialize_model(_make(CONFIG, env.groups)).float().eval()
    env.close()
    path = tmp_path_factory.mktemp("model") / "tiny.pt"
    path.write_bytes(b"unused: the labeller is handed the model itself")
    import antezero_sim as native
    receipt = exact.native_receipt_fields(exact.native_binary_sha(native))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lb, "HARVEST_THREADS", 2)
        yield model, receipt, path


def test_last_hand_labels_match_the_known_answer(setup):
    model, receipt, path = setup
    roots = [r for r in lb.harvest(model, "cpu", 400, 93_000_000_000, (1, 2), last_hand) if r["kind"] == "play"][:6]
    assert len(roots) >= 3
    native = lb.Labeller(roots, 32, receipt=receipt, model_path=path, threads=2)
    try:
        tasks, sure = [], {}
        for i in range(len(roots)):
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            arms = [(PLAY, tuple(k for k in range(exact.WIDTH) if int(m) >> k & 1)) for m in decided(packet, 0)]
            sure[i] = arms[0]
            tasks += [(i, arm, 1000 + w) for w in range(8) for arm in arms]
        done = native.play_out(model, "cpu", tasks)
        assert set(done) == set(tasks)
        for (i, arm, _), result in done.items():
            if result is None:
                continue
            assert (result[2] >= 1) == (arm == sure[i]), (roots[i]["deck"], roots[i]["seed"], arm, result)
        assert native.play_out(model, "cpu", tasks[::-3]) == {t: done[t] for t in tasks[::-3]}
    finally:
        native.close()


def test_short_puzzles_end_at_public_milestone(setup):
    model, receipt, path = setup
    roots = [dict(r, world_group=i) for i, r in enumerate(lb.harvest(model, "cpu", 60, 93_300_000_000, (1, 2)))]
    native = lb.Labeller(roots, 32, receipt=receipt, model_path=path, threads=2, world_base=93_900_000_000, stride=2)
    try:
        assert not any(v == "the next blinds are already safe" for v in native.arms(model, "cpu", 2).values())
        tasks = [(i, (r["action"], tuple(r["picks"])), 1000 + w) for i, r in enumerate(roots) for w in range(8)]
        whole = native.play_out(model, "cpu", tasks)
        native.short = True
        short = native.play_out(model, "cpu", tasks)
        known = [t for t in tasks if whole[t] is not None and short[t] is not None]
        assert known
        for t in known:
            root, result = roots[t[0]], short[t]
            assert not result[0] or whole[t][0]
            if root["kind"] == "play":
                if result[9] is not None:
                    assert result[9][0] == bool(whole[t][2] >= 1 or whole[t][0])
                if result[8] is not None:
                    assert result[8][0] == 3 and result[4] and result[5] is not None
                else:
                    assert result[5] is None
            elif result[8] is not None:
                assert result[4] and result[8][:3] == [0, root["ante"] + 1, 1]
    finally:
        native.close()


def test_native_cashout_shop_identity_small_big_boss():
    """Six natural checkpoints from native build-preview's NS00003 replay."""
    from short_contract import target_identity

    codes = ["select", "play 204", "play 173", "cash_out", "buy 0", "buy 0", "end_shop",
             "select", "use 0 0", "play 192", "play 214", "cash_out", "buy 0", "end_shop",
             "select", "play 61", "play 229", "cash_out"]
    codes = ["play " + " ".join(str(i) for i in range(24) if int(c[5:]) & (1 << i)) if c.startswith("play ") else c
             for c in codes]
    script = "seed NS00003 deck b_checkered stake 1\n" + "\n".join(codes) + "\n"
    pool = native.StartPool()
    ids = pool.add(script, [1, 4, 8, 12, 15, 18])
    core = native.BalatroCoreVecEnv(1, 1, record=True, **exact.exact_options({}))
    groups, width = native.balatro_obs_layout()
    round_ctx = next(at for name, at, _, _ in groups if name == "round_ctx")
    data = (np.zeros((1, width), np.float32), np.zeros((1, 44), np.float32), np.zeros((1, 153), np.uint8),
            np.zeros((1, 33, 3), np.int32), np.zeros((1, 32), np.int32))
    live = np.ones(1, np.uint8)
    settled = []
    for j, sid in enumerate(ids):
        core.set_start(0, pool, sid, False)
        core.reset_active(np.array([1], np.uint64), live, *data)
        obs = data[0][0]
        if j % 2 == 0:
            assert obs[:10].argmax() == 1
            root = int(obs[10]), int(obs[11]), int(obs[26])
            cash = float(obs[12])
        else:
            identity = target_identity(obs, int(obs[10]), round_ctx, play_root=root)
            assert identity is not None
            settled.append((identity[1], identity[2], float(obs[12]) - cash))
    assert settled == [(1, 2, 5.), (1, 3, 8.), (2, 1, 8.)]


def test_moves_are_reused_only_with_every_card_face_up(setup):
    """What the player knows of a face-down card moves the scores but is in no key."""
    model, receipt, path = setup
    def face_down(obs, *_):
        return (obs[108:1044].reshape(24, 39)[:, 7] == 1).any()

    roots = lb.harvest(model, "cpu", 16, 93_300_000_000, (1, 8)) + lb.harvest(model, "cpu", 256, 93_300_001_000, (1, 8), face_down)
    native = lb.Labeller(roots, len(roots), receipt=receipt, model_path=path, threads=2)
    try:
        lanes = native.reset([(i, 0) for i in range(len(roots))], False)
        shown = np.array([face_down(obs) for obs in native.buf[0]])
        hidden = native.concealed(np.arange(len(roots)))
        assert hidden[shown].all() and shown.any() and not hidden.all()
        first = native.decide(model, "cpu", lanes)
        assert not any(isinstance(key, int) for key in native.moves)
        assert set(native.moves) == {k for k, h in zip(native.keys(first[0]), hidden, strict=True) if not h}
        again = native.decide(model, "cpu", lanes)
        assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    finally:
        native.close()


def test_same_plan_in_another_order_is_dropped(setup):
    model, receipt, path = setup
    roots = [dict(r, world_group=i) for i, r in enumerate(lb.harvest(model, "cpu", 24, 93_100_000_000, (1, 1)))]
    native = lb.Labeller(roots, 24, receipt=receipt, model_path=path, threads=2, world_base=93_900_001_000, stride=2)
    try:
        found = 0
        for i, root in enumerate(roots):
            own = root["action"], tuple(root["picks"])
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            # The model's own move against itself is the plainest same plan. It can
            # only go unseen when that move ends the game and no decision follows.
            found += native.rejoining(model, "cpu", i, [own, own], steps=3) == {own}
        assert found >= len(roots) / 2
        chosen = native.arms(model, "cpu", 4)
        lists = [v for v in chosen.values() if isinstance(v, list)]
        assert lists and all(v[0] == (roots[i]["action"], tuple(roots[i]["picks"])) for i, v in chosen.items() if isinstance(v, list))
        assert all(len(set(v)) == len(v) for v in lists)
    finally:
        native.close()


def test_a_new_world_hides_nothing_new_and_refusals_are_withheld(setup, monkeypatch):
    model, receipt, path = setup
    roots = lb.harvest(model, "cpu", 24, 93_200_000_000, (1, 2))
    native = lb.Labeller(roots, 8, receipt=receipt, model_path=path, threads=2)
    try:
        for i in range(len(roots)):
            _, _, packet = native.input_rows(native.reset([(i, 0)], False))
            native.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            assert not native.redraw([(i, 700 + w) for w in range(8)], range(8))
            # Raises if any model input tells the worlds apart.
            native.verify_packet(np.ones(8, np.uint8), [i] * 8)
        own = roots[0]["action"], tuple(roots[0]["picks"])
        tasks = [(0, own, 1000 + w) for w in range(12)]
        whole, reset = native.play_out(model, "cpu", tasks), native.reset

        def picky(requests, fresh_world, **more):
            if fresh_world and any(w % 3 == 0 for _, w in requests):
                raise ValueError("public hidden sort tie")
            return reset(requests, fresh_world, **more)

        monkeypatch.setattr(native, "reset", picky)
        assert native.play_out(model, "cpu", tasks) == {t: None if t[2] % 3 == 0 else whole[t] for t in tasks}
        monkeypatch.setattr(native, "reset", lambda *a, **k: (_ for _ in ()).throw(ValueError("something else")))
        with pytest.raises(ValueError, match="something else"):
            native.redraw(tasks[:1], [0])
    finally:
        native.close()


def test_compare_leaves_withheld_worlds_out():
    x, y = [[1, 9, 24, 0], None, [0, 3, 6, 0]], [[0, 5, 12, 0], [1, 9, 24, 0], [0, 4, 9, 0]]
    row = lb.compare(x, y)
    assert row["worlds"] == 2 and (row["win"]["better"], row["win"]["worse"]) == (0, 1)
    assert (row["blinds"]["better"], row["blinds"]["worse"]) == (1, 1)
    assert lb.one_sided(6, 0) == 1 / 64 and lb.one_sided(0, 0) == 1 and lb.one_sided(0, 6) == 1


def test_every_legal_action_is_tested():
    shop = [(lb.NAMES.index(n), ()) for n in ("BUY_0", "BUY_1", "REROLL", "END_SHOP", "SELL_JOKER_0", "OPEN_1")]
    target = lb.NAMES.index("USE_CONS_0")
    every = [*shop, *((target, (k,)) for k in range(8)), (exact.JOKER_ACTION, (1, 0))]
    packet = SimpleNamespace(plays=np.zeros((1, 4), int), values=np.zeros((1, 4, 2)), order_valid=np.array([[False]]),
                             order_selector=np.array([[-1]]), order_features=np.zeros((1, 1, 6)), order_picks=np.full((1, 1, 24), -1))
    out = lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))
    assert {a for a, _ in out} == {a for a, _ in [*shop, (target, ())]} - {shop[3][0]} | {exact.JOKER_ACTION}
    assert sum(a == target for a, _ in out) == 3
    # Neutral and unscored order alternatives remain candidates for screening.
    packet.order_valid[:], packet.order_selector[:], packet.order_picks[0, 0, :2] = True, exact.JOKER_SELECTOR, (1, 0)
    assert (exact.JOKER_ACTION, (1, 0)) in lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))
    packet.order_features[0, 0, 0] = .5
    assert (exact.JOKER_ACTION, (1, 0)) in lb.spread(shop[3], every, packet, 3, np.random.default_rng(0))


def test_race_finds_the_best_move_and_skips_dead_ones():
    rng = np.random.default_rng(1)
    strength = {"own": .3, "weak": .1, "best": .8, "poor": .2, "bad": 0.}

    def play(tasks):
        return {t: [0, 1, 0, 0] if t[0] == 1 else [int(rng.random() < strength[t[1]]), 5, 10, 0] for t in tasks}

    left, seen, dull = lb.race({0: list(strength), 1: ["a", "b"]}, (8, 16, 32), play)
    assert left[0] == ["own", "best"] and dull == {1}
    assert len(seen[0, "own"]) == len(seen[0, "best"]) == 56 and len(seen[1, "a"]) == 8


def test_labeller_rejects_incompatible_actor(setup):
    _, receipt, path = setup
    with pytest.raises(ValueError, match="contract"):
        lb.Labeller([], 1, receipt=dict(receipt, picks=5), model_path=path)


def test_native_actor_physical_reorder():
    torch.manual_seed(8)
    groups, width = native.balatro_obs_layout()
    model = exact.initialize_model(Policy(groups, d=8, layers=1, heads=2)).eval()
    pool = native.StartPool()
    sid = pool.add("seed CANARY1 deck b_red stake 8\nselect\n", [1])[0]
    core = native.BalatroCoreVecEnv(1, 1, record=True, **exact.exact_options({}))
    core.set_start(0, pool, sid, False)
    live = np.ones(1, np.uint8)
    data = (
        np.zeros((1, width), np.float32),
        np.zeros((1, 44), np.float32),
        np.zeros((1, 153), np.uint8),
        np.zeros((1, 33, 3), np.int32),
        np.zeros((1, 32), np.int32),
    )
    core.reset_active(np.array([1], np.uint64), live, *data)
    buf = exact.Buffers(core, 1)
    packet = buf.rows(live, [0])
    resource = exact.context_view(packet.history, "resource_context")[0].copy()
    assert packet.history.shape == (1, 673) and tuple(resource[:5]) == (4.0, 3.0, 52.0, 1.0, 0.0)
    assert core.hypothetical_rng_order_approximations([0]) == [False]
    obs, sel, mask, spec, hctx = data
    size = int(packet.zone_counts[0, 0])
    assert size > 5 and mask[0, exact.HAND_ACTION] == 1
    np.testing.assert_array_equal(spec[0, exact.HAND_SELECTOR], [size, size, (1 << size) - 1])

    def run(*, forced=None, sample=False):
        with torch.no_grad():
            return exact.actor(model, "cpu", *data, packet, forced=forced, sample=sample)

    for sample in (False, True):
        a, p, lp, _, _ = run(sample=sample)
        af, pf, lf, _, _ = run(forced=(a, p))
        assert torch.equal(a, af) and torch.equal(p, pf) and torch.equal(lp, lf)
        exact.decision_disposition(
            mask, spec, hctx, packet.zone_counts, a.numpy().astype(np.int32), p.numpy().astype(np.int32)
        )
    forced_a = np.array([exact.HAND_ACTION], np.int32)
    forced_p = exact.pad_macro(exact.HAND_ACTION, reversed(range(size)))[None]
    a, p, lp, _, _ = run(forced=(torch.from_numpy(forced_a).long(), torch.from_numpy(forced_p).long()))
    assert torch.isfinite(lp).all() and np.array_equal(p.numpy(), forced_p)
    assert exact.decision_disposition(mask, spec, hctx, packet.zone_counts, forced_a, forced_p) == ["action-choice"]
    off, rows, cols = model.g["hand"]
    before = obs[:, off : off + rows * cols].reshape(rows, cols)[:size, 1:8].copy()
    flags = np.zeros((1, 6), np.uint8)
    exact.step_active(core, forced_a, forced_p, live, data, flags)
    assert not flags.any()
    after = obs[:, off : off + rows * cols].reshape(rows, cols)[:size, 1:8]
    np.testing.assert_array_equal(after, before[::-1])
    packet = buf.rows(live, [0])
    assert not mask[0, exact.HAND_ACTION] and mask[0, 0]
    a2 = torch.tensor([0])
    p2 = torch.from_numpy(exact.pad_macro(0, [0])[None]).long()
    _, _, lp2, _, _ = run(forced=(a2, p2))
    assert torch.isfinite(lp2).all()
    exact.step_active(core, a2.numpy().astype(np.int32), p2.numpy().astype(np.int32), live, data, flags)
    assert not flags.any()
    assert core.hypothetical_rng_order_approximations([0]) == [False]


# Fixed Red/Gold episode. Check all decisions, retaining the first and last
# play of each blind plus each non-play decision as replay starts.
TRACE = (
    ("SELECT_BLIND", ()),
    ("REORDER_HAND", tuple(reversed(range(8)))),
    ("PLAY", (7,)),
    ("PLAY", (3, 4, 5, 6, 7)),
    ("PLAY", (0, 1, 3, 4, 5)),
    ("OPEN_0", ()),
    ("SKIP_PACK", ()),
    ("SELECT_BLIND", ()),
    *(("PLAY", (0,)) for _ in range(4)),
)


def _packet_digest(packet):
    return hashlib.sha256(b"".join(z.tobytes() for z in packet.arrays())).digest()


def _episode(env, trace):
    core = env._core
    buf = env._obs, env._sel, env._masks, env._specs, env._hctx
    active = np.ones(1, np.uint8)
    env.set_deck(0, "b_red", 8)
    core.reset_active(np.array([85550102], np.uint64), active, *buf)
    seen = exact.Buffers(core, 1)
    roots = {}
    for i, (name, picks) in enumerate(trace):
        a = exact.CANONICAL_ACTIONS.index(name)
        packet = seen.rows(active, [0])
        if name != "PLAY" or trace[i - 1][0] != "PLAY" or i + 1 == len(trace) or trace[i + 1][0] != "PLAY":
            roots[i] = dict(
                script=core.recorded_scripts([0])[0],
                action=a,
                picks=picks,
                fingerprint=list(core.policy_fingerprints(np.array([0], np.int64), *buf)[0]),
                ante=int(buf[0][0, 10]),
                hctx=buf[4][0].tolist(),
                zone_counts=packet.zone_counts[0].tolist(),
                packet=_packet_digest(packet),
            )
        info = _step(core, buf, packet, (a, picks), active)
        if int(info["steps"][0]) != i + 1 or bool(info["terminated"][0]) != (i == len(trace) - 1):
            raise ValueError("unexpected native step count or termination")
    if info["won"][0] or len(roots) != 9 or core.recorded_scripts([0])[0].split()[1] != "HSPZBH22":
        raise ValueError("fixed diagnostic episode differs")
    return roots, core.recorded_scripts([0])[0], int(info["ante"][0])


def _step(core, buf, packet, arm, active):
    act = np.array([arm[0]], np.int32)
    picks = exact.pad_macro(*arm)[None]
    exact.decision_disposition(*buf[2:], packet.zone_counts, act, picks)
    info = core.step_active(act, picks, active, *buf)
    exact.successor_terminal_status(info, active)
    if info["dead_end"][0]:
        raise ValueError("dead end in diagnostic")
    return info


def _reset(env, root, world=None):
    pool = StartPool()
    script = root["script"]
    (point,) = pool.add(script, [len(script.splitlines()) - 1])
    env.set_start(0, pool, point, world is not None)
    core = env._core
    buf = env._obs, env._sel, env._masks, env._specs, env._hctx
    active = np.ones(1, np.uint8)
    core.reset_active(np.array([world or 0], np.uint64), active, *buf)
    packet = exact.Buffers(core, 1).rows(active, [0])
    if (
        list(core.policy_fingerprints(np.array([0], np.int64), *buf)[0]) != root["fingerprint"]
        or _packet_digest(packet) != root["packet"]
    ):
        raise ValueError("diagnostic public replay differs")
    return buf, packet, active


@pytest.fixture(scope="module")
def recorded_episode():
    env = BalatroVecEnv(1, threads=1, **exact.exact_options({**research_options(), "record": True}))
    try:
        episode = _episode(env, TRACE)
        roots = episode[0]

        def verify(trace, expected):
            if _episode(env, trace) != expected:
                raise ValueError("omitted root or changed trajectory")

        verify(TRACE, episode)
        missing = ({i: r for i, r in roots.items() if i != 6}, *episode[1:])
        for trace, expected in ((TRACE, missing), (TRACE[:-1], episode), ((*TRACE[:-1], ("PLAY", (0, -1))), episode)):
            try:
                verify(trace, expected)
            except ValueError:
                continue
            raise AssertionError("malformed actual trace accepted")
        return roots
    finally:
        env.close()


def test_recorded_candidate_preflight(recorded_episode):
    env = BalatroVecEnv(1, threads=1, **exact.exact_options(research_options()))
    roots = recorded_episode
    try:
        results = {}
        for key, i in (("order", 1), ("pack", 6)):
            root = roots[i]
            b, packet, active = _reset(env, root)
            arms = successor_candidate_arms(
                root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], VMAP, packet
            )
            results[key] = dict(arms=len(arms), preflight=0, max_picks=max(len(p) for _, p in arms))
            assert len(arms) <= 192 and sum(r["preflight"] for r in results.values()) + len(arms) <= 224
            for arm in arms:
                b, packet, active = _reset(env, root)
                _step(env._core, b, packet, arm, active)
            results[key]["preflight"] = len(arms)
    finally:
        env.close()


def test_recorded_terminal_continuations(recorded_episode):
    """Replay two ordered plays in independent 8- and 24-world panels."""
    root = recorded_episode[11]
    env = BalatroVecEnv(1, threads=1, **exact.exact_options(research_options()))
    try:
        b, packet, active = _reset(env, root)
        if int(b[0][0, 13]) != 1 or int(b[0][0, 14]) < 0:
            raise ValueError("fixed diagnostic final root must have one remaining hand")
        # Both selected first actions are PLAY and consume that last hand;
        # choose only a publicly non-clearing candidate mask, no future RNG.
        a = (int(root["action"]), tuple(root["picks"]))
        if a[0] != 0:
            raise ValueError("fixed diagnostic incumbent must PLAY the last hand")
        candidates = set(
            successor_candidate_arms(root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], VMAP, packet)
        )
        choices = []
        for k, m in enumerate(packet.plays[0]):
            mask = int(m)
            if mask <= 0 or packet.values[0, k, 1] != 0 or packet.values[0, k, 0] >= 1:
                continue
            p = tuple(i for i in range(exact.WIDTH) if mask >> i & 1)
            if len(p) >= 2 and (0, p) in candidates and (0, p[::-1]) in candidates:
                choices.append((float(packet.values[0, k, 0]), p[::-1]))
        if not choices:
            raise ValueError("fixed diagnostic has no two legal public low-capacity ordered PLAY macros")
        _, p = min(choices)
        z = (0, p)
        assert a != z and a in candidates
        # Tiny deterministic own architecture, no loaded/saved checkpoint.
        torch.manual_seed(8)
        model = exact.initialize_model(Policy(env.groups, d=8, layers=1, heads=2)).eval()

        frozen = {key: t.clone() for key, t in model.state_dict().items()}
        seen = exact.Buffers(env._core, 1)
        steps = []
        for arm in (a, z):
            b, packet, active = _reset(env, root)
            forced = (torch.tensor([arm[0]]), torch.from_numpy(exact.pad_macro(*arm)[None]).long())
            lp = exact.actor(model, "cpu", *b, packet, forced=forced)[2]
            assert torch.isfinite(lp).all()
            _step(env._core, b, packet, arm, active)
            for stage, count in ((8598, 8), (8599, 24)):
                for world in range(count):
                    b, packet, active = _reset(env, root, 72_000_000_000 + stage * 100_000_000 + world)
                    assert torch.equal(lp, exact.actor(model, "cpu", *b, packet, forced=forced)[2])
                    move = arm
                    for n in range(1, 9):
                        info = _step(env._core, b, packet, move, active)
                        if info["terminated"][0]:
                            steps.append(n)
                            break
                        packet = seen.rows(active, [0])
                        action, picks, *_ = exact.actor(model, "cpu", *b, packet)
                        move = int(action[0]), exact.unpack_macro(int(action[0]), picks[0].numpy())
                    else:
                        raise ValueError("diagnostic continuation bound exceeded")
        assert len(steps) == 64 and all(torch.equal(frozen[k], v) for k, v in model.state_dict().items())
    finally:
        env.close()



def test_fresh_quota_filters_skip_and_resume_after_stable_shard():
    roots = [dict(script=f"seed L{i} deck b_red stake 8\n", lineage=f"L{i}", fingerprint=[i, 1]) for i in range(10)]
    # The first selected root is already skipped: a fresh quota still picks
    # two new roots in this same original shard, not zero or a shifted shard.
    done = {lb.attempt_key(roots[0])}
    first = list(lb.fresh_quota(iter(roots), done, (0, 2), 2, 0))
    assert [r["lineage"] for r in first] == ["L2", "L4"]
    resumed = list(lb.fresh_quota(iter(roots), done, (0, 2), 4, 2))
    assert [r["lineage"] for r in resumed] == ["L6", "L8"]
    assert list(lb.fresh_quota(iter(roots), done, (0, 2), 4, 4)) == []
    assert list(lb.fresh_quota(iter(roots), done, (1, 2), 0, 0)) == []
    assert len(done) == 5
    assert list(lb.fresh_quota(iter([roots[1], roots[1]]), done, (0, 1), 2, 0)) == [roots[1]]


def test_prior_attempts_match_receipt_source_and_world_without_counting_abstain():
    from short_contract import confirmation_receipt, estimate

    header = {k: "same" for k in lb.ATTEMPT_RECEIPT_FIELDS}
    header.update(native="native", short=False, confirm=8, rejoin=2, rounds=[1], sources=[dict(path="p", sha="s", header={})],
                  world=dict(base=100, stride=11, groups=["L0", "L1"], end=122, owner="label-diagnostic:prior"))
    source = dict(path="p", sha="s", header={}, groups={"3": "L0", "4": "L1"}, selected={"L0", "L1"})
    ledger = dict(runs={"100": dict(owner="label-diagnostic:prior", seed_range=[100, 122], bank_seeds=[])})
    lb.check_attempt_header(header, header)
    with pytest.raises(ValueError):
        lb.check_attempt_header(dict(header, native="old"), header)
    with pytest.raises(ValueError):
        lb.check_attempt_header({k: v for k, v in header.items() if k != "scout_schema"}, header)
    groups = lb.check_attempt_world(header, ledger, "label-diagnostic:prior")
    with pytest.raises(ValueError):
        lb.check_attempt_world(header, ledger, "label-diagnostic:wrong")
    root = dict(script="seed L0 deck b_red stake 8\n", lineage="L0", seed=3, deck="b_red", source_sha="s", world_group=0,
                fingerprint=[1, 2], replayed_packet="p", mechanic_audit={}, source_action=0, source_picks=[])
    a = [[0, 2, 1, 1]] * 8  # approximate: attempted but never qualified
    b = [[1, 8, 2, 1]] * 8
    row = dict(root=root, native="native", result={}, race_nomination={}, outcomes=dict(own=a, rival=b),
               confirmation=confirmation_receipt(a, b, 8, 3, False), confirmed=dict(terminal=estimate(a, b, "terminal", 8)))
    attempts, counts = lb.prior_attempts([row], header, {"p": source}, groups)
    assert attempts == {("L0", (1, 2)): "abstained"} and counts["abstained"] == 1 and not counts["qualified"]
    assert lb.prior_attempts([dict(row, root=dict(root, source_sha="other"))], header, {"p": source}, groups)[0] == {}
    with pytest.raises(ValueError):
        lb.prior_attempts([dict(row, root=dict(root, world_group=1))], header, {"p": source}, groups)
    with pytest.raises(ValueError):
        lb.prior_attempts([row, row], header, {"p": source}, groups)
    with pytest.raises(ValueError):
        lb.prior_attempts([row], dict(header, sources=[dict(path="p", sha="s", header={"wrong": 1})]), {"p": source}, groups)



def test_sampling_scope_includes_ante_zero_before_shard_and_quota(monkeypatch):
    import puzzle_bank as pb

    scope = lb.sampling_scope(["b_black", "b_plasma"], [0, 3])
    roots = [dict(deck=d, ante=a, kind="play", script=f"seed L{i} deck {d} stake 8\n", lineage=f"L{i}", fingerprint=[i, 1])
             for i, (d, a) in enumerate([("b_red", 1), ("b_black", 0), ("b_black", 7), ("b_plasma", 1), ("b_plasma", 3)])]
    seen = []
    def ordered(rows):
        seen.extend(rows)
        return iter(seen)
    monkeypatch.setattr(pb, "decisions", lambda *_: iter(roots))
    monkeypatch.setattr(pb, "ordered", ordered)
    scoped = pb.in_turns([], {}, ["play"], predicate=lambda q: lb.scope_matches(q, scope))
    assert [r["lineage"] for r in lb.fresh_quota(scoped, set(), (0, 2), 2, 0)] == ["L1", "L4"]
    assert [r["lineage"] for r in seen] == ["L1", "L3", "L4"]
    assert lb.scope_matches(roots[1], lb.sampling_scope())
    with pytest.raises(ValueError):
        lb.sampling_scope(["b_black", "b_black"], [1, 3])
    with pytest.raises(ValueError):
        lb.sampling_scope(["b_black"], [3, 0])


def test_sampling_scope_resume_and_overlapping_prior_receipts():
    default = lb.sampling_scope()
    target = lb.sampling_scope(["b_black"], [0, 3])
    # Missing scope in an already running legacy file means default only.
    lb.check_resume_header({"model": "m"}, {"model": "m", "sampling_scope": default})
    with pytest.raises(ValueError):
        lb.check_resume_header({"model": "m"}, {"model": "m", "sampling_scope": target})
    lb.check_resume_header({"model": "m", "sampling_scope": target}, {"model": "m", "sampling_scope": target})
    head = {k: "same" for k in lb.ATTEMPT_RECEIPT_FIELDS}
    lb.check_attempt_header(dict(head, sampling_scope=default), dict(head, sampling_scope=target))
    source = dict(path="p", sha="s", header={}, groups={"3": "L0", "4": "L1"}, selected={"L0", "L1"})
    previous = dict(head, native="n", sampling_scope=default, sources=[dict(path="p", sha="s", header={})])
    def root(seed, deck, ante, i):
        return dict(script=f"seed L{i} deck {deck} stake 8\n", lineage=f"L{i}", seed=seed, deck=deck, ante=ante,
                    source_sha="s", world_group=i, fingerprint=[i, 1], replayed_packet="p", mechanic_audit={}, source_action=0, source_picks=[])
    rows = [dict(root=root(3, "b_black", 0, 0), native="n", skipped="unsupported"),
            dict(root=root(4, "b_red", 1, 1), native="n", skipped="unsupported")]
    attempts, counts = lb.prior_attempts(rows, previous, {"p": source}, {"L0": 0, "L1": 1}, target)
    assert attempts == {("L0", (0, 1)): "skipped"} and counts["ignored_outside_scope"] == 1
    with pytest.raises(ValueError):
        lb.prior_attempts(rows, dict(previous, sampling_scope=target), {"p": source}, {"L0": 0, "L1": 1}, default)



def test_source_macro_is_actor_validated_and_protected_without_preference(monkeypatch):
    root = dict(source_action=lb.NAMES.index("DISCARD"), source_picks=[2, 1])
    own = lb.NAMES.index("PLAY"), (0,)
    inputs = [None] * 5
    seen = []
    def disposition(mask, spec, hctx, counts, actions, picks):
        seen.append((int(actions[0]), tuple(picks[0][picks[0] >= 0])))
    monkeypatch.setattr(lb.exact, "decision_disposition", disposition)
    packet = SimpleNamespace(zone_counts=None)
    assert lb.protect_source_macro(root, own, inputs, packet) == ((root["source_action"], (2, 1)), "protected_contender")
    assert seen == [(root["source_action"], (2, 1))]
    assert lb.protect_source_macro(root, seen[0], inputs, packet) == (None, "same_incumbent")
    def illegal(*_):
        raise ValueError("masked source")
    monkeypatch.setattr(lb.exact, "decision_disposition", illegal)
    assert lb.protect_source_macro(root, own, inputs, packet) == (None, "actor_illegal")


def test_shop_plan_public_prefix_guard(monkeypatch):
    from night.review_plans import Plans, key

    buy = (next(i for i, name in enumerate(lb.NAMES) if name.startswith("BUY_")), (0,))
    sell = (next(i for i, name in enumerate(lb.NAMES) if name.startswith("SELL_")), (0,))
    plan = (buy, sell)
    assert key(plan) != key((sell, buy))
    a = object.__new__(Plans)
    monkeypatch.setattr(a, "keys", lambda on: [b"same", b"changed", b"same"])
    monkeypatch.setattr(a, "concealed", lambda on: [False, False, True])
    tasks = [(0, plan, w) for w in range(3)]
    live = np.ones(3, np.uint8)
    act = np.full(3, -1, np.int32)
    picks = np.full((3, exact.WIDTH), -1, np.int32)
    res = {}
    a.planned_moves(tasks, np.ones(3, int), live, {(0, plan): (b"root", b"same")}, res, act, picks)
    assert live.tolist() == [1, 0, 0]
    assert act.tolist() == [sell[0], -1, -1]
    assert res == {tasks[1]: None, tasks[2]: None}
    res[tasks[0]] = 1.0
    assert all(v is None for v in a.complete_plans(res).values())


def test_arena_reader_rejects_mismatched_execution_or_partial_panel(tmp_path, capsys):
    import json
    from night.arena_read import compare

    def write(path, execution="cpu", count=15, flipped=False):
        rows = [[0, d, int(flipped and d == 0), 1 if not (flipped and d == 0) else 8, 10, 0] for d in range(count)]
        path.write_text("\n".join(json.dumps(x) for x in [dict(native="n", base=10, execution=execution), *rows]))

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write(a)
    write(b, count=14)
    with pytest.raises(ValueError, match="complete"):
        compare(a, b)
    write(b, execution="gpu")
    with pytest.raises(ValueError, match="execution"):
        compare(a, b)
    write(b, flipped=True)
    compare(a, b)
    assert "gained 1, lost 0" in capsys.readouterr().out
