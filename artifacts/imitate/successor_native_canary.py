"""Check the requested engine build and enforce the actor receipt for labelling.

The diagnostics never change the qualification pin or save training labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import antezero_sim as native
import computed
import experiment_multihorizon as mh
import numpy as np
import successor_actor as s
import torch
from antezero_agent.env import BalatroVecEnv, StartPool
from antezero_agent.models.policy import Policy
from successor_mechanic_candidates import VMAP, group, public_build_item, successor_candidate_arms
from torch import nn

# Keep qualification outside the files hashed by actor_code_sha. A change to
# those files requires a new independent qualification and new checkpoints.
ACTOR_QUALIFICATION = (
    "8ed608f5836dbc42426038014baa62994e77700686e56cfc119d797e7056a5cb",
    "30ac925e357b1f4708624ea5831a0fcb74841bf6e134366acad358099e4a30cd",
)


def _binary_sha():
    (binary,) = Path(native.__file__).parent.glob("*.so")
    return computed.sha(binary)


def require_actor_contract(receipt):
    sha = _binary_sha()
    expected = s.native_receipt_fields(sha)
    digest = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (sha, digest) != ACTOR_QUALIFICATION:
        raise ValueError("independently qualified actor/native receipt differs")
    s.validate_native(native, s.CANONICAL_ACTIONS, s.CANONICAL_SELECTORS, receipt, sha)


def successor_terminal_status(info, active):
    """An exact complete batch or an explicit failure, never a fake loss."""
    if active.ndim != 1 or active.dtype != np.uint8 or not np.isin(active, (0, 1)).all():
        raise ValueError("successor terminal active lanes malformed")
    live = np.flatnonzero(active)

    def column(name):
        if name not in info or np.asarray(info[name]).shape != active.shape:
            raise ValueError(f"successor terminal status missing/malformed: {name}")
        return np.asarray(info[name])[live]

    for name in ("illegal", "capacity_overflow", "unsupported_public_evidence", "truncated"):
        v = column(name)
        if not np.isin(v, (0, 1)).all() or v.any():
            raise ValueError(f"successor terminal batch invalid: {name}")
    terminated, won = column("terminated"), column("won")
    ante = column("ante")
    if (
        not np.isin(terminated, (0, 1)).all()
        or not np.isin(won, (0, 1)).all()
        or (won.astype(bool) & ~terminated.astype(bool)).any()
    ):
        raise ValueError("successor terminal status contradictory")
    done = terminated.astype(bool)
    if not np.issubdtype(ante.dtype, np.integer) or not np.isin(ante[done], np.arange(0, 10)).all():
        raise ValueError("successor invalid terminal ante")
    return [(int(lane), [bool(w), int(a)]) for lane, w, a in zip(live[done], won[done], ante[done], strict=True)]


def actor_canary(expected_sha):
    sha = _binary_sha()
    if sha != expected_sha:
        raise ValueError("not requested isolated native binary")
    torch.manual_seed(8)
    groups, width = native.balatro_obs_layout()
    model = Policy(groups, d=8, layers=1, heads=2).eval()
    model.computed = computed.Computed(model.d)
    model.computed.history = nn.Linear(s.CONTEXT_SIZE, model.d, bias=False)
    nn.init.zeros_(model.computed.history.weight)
    model.computed.successor_order = s.OrderAdapter()
    receipt = s.native_receipt_fields(sha)
    s.validate_native(native, model.actions, model.sel_verbs, receipt, sha)
    s.validate_model_mapping(model)
    model = s.initialize_model(model).eval()
    pool = native.StartPool()
    sid = pool.add("seed CANARY1 deck b_red stake 8\nselect\n", [1])[0]
    core = native.BalatroCoreVecEnv(1, 1, record=True, **s.exact_options({}))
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
    buf = s.Buffers(core, 1)
    packet = buf.rows(live, [0])
    resource = s.context_view(packet.history, "resource_context")[0].copy()
    assert packet.history.shape == (1, 673) and tuple(resource[:5]) == (4.0, 3.0, 52.0, 1.0, 0.0)
    assert core.hypothetical_rng_order_approximations([0]) == [False]
    obs, sel, mask, spec, hctx = data
    size = int(packet.zone_counts[0, 0])
    assert size > 5 and mask[0, s.HAND_ACTION] == 1
    np.testing.assert_array_equal(spec[0, s.HAND_SELECTOR], [size, size, (1 << size) - 1])

    def run(*, forced=None, sample=False):
        with torch.no_grad():
            return s.actor(model, "cpu", *data, packet, forced=forced, sample=sample)

    for sample in (False, True):
        a, p, lp, _, _ = run(sample=sample)
        af, pf, lf, _, _ = run(forced=(a, p))
        assert torch.equal(a, af) and torch.equal(p, pf) and torch.equal(lp, lf)
        s.decision_disposition(
            mask, spec, hctx, packet.zone_counts, a.numpy().astype(np.int32), p.numpy().astype(np.int32)
        )
    forced_a = np.array([s.HAND_ACTION], np.int32)
    forced_p = s.pad_macro(s.HAND_ACTION, reversed(range(size)))[None]
    a, p, lp, _, _ = run(forced=(torch.from_numpy(forced_a).long(), torch.from_numpy(forced_p).long()))
    assert torch.isfinite(lp).all() and np.array_equal(p.numpy(), forced_p)
    assert s.decision_disposition(mask, spec, hctx, packet.zone_counts, forced_a, forced_p) == ["action-choice"]
    off, rows, cols = model.g["hand"]
    before = obs[:, off : off + rows * cols].reshape(rows, cols)[:size, 1:8].copy()
    flags = np.zeros((1, 6), np.uint8)
    s.step_active(core, forced_a, forced_p, live, data, flags)
    assert not flags.any()
    after = obs[:, off : off + rows * cols].reshape(rows, cols)[:size, 1:8]
    np.testing.assert_array_equal(after, before[::-1])
    packet = buf.rows(live, [0])
    assert not mask[0, s.HAND_ACTION] and mask[0, 0]
    a2 = torch.tensor([0])
    p2 = torch.from_numpy(s.pad_macro(0, [0])[None]).long()
    _, _, lp2, _, _ = run(forced=(a2, p2))
    assert torch.isfinite(lp2).all()
    s.step_active(core, a2.numpy().astype(np.int32), p2.numpy().astype(np.int32), live, data, flags)
    assert not flags.any()
    assert core.hypothetical_rng_order_approximations([0]) == [False]
    return dict(
        status="PRELIMINARY-NOT-QUALIFIED",
        native=sha,
        full_held_order=size,
        exact_sample_greedy_forced=True,
        physical_order=True,
        play=True,
        context_columns=packet.history.shape[1],
        resource_context=resource.tolist(),
        fool_center_map=len(s.fool_center_map()),
        approximate_rng_order=False,
        actor_receipt_sha=hashlib.sha256(
            json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )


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
    seen = s.Buffers(core, 1)
    roots = {}
    for i, (name, picks) in enumerate(trace):
        a = s.CANONICAL_ACTIONS.index(name)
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
    picks = s.pad_macro(*arm)[None]
    s.decision_disposition(*buf[2:], packet.zone_counts, act, picks)
    info = core.step_active(act, picks, active, *buf)
    successor_terminal_status(info, active)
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
    packet = s.Buffers(core, 1).rows(active, [0])
    if (
        list(core.policy_fingerprints(np.array([0], np.int64), *buf)[0]) != root["fingerprint"]
        or _packet_digest(packet) != root["packet"]
    ):
        raise ValueError("diagnostic public replay differs")
    return buf, packet, active


def capture_canary(expected_sha, *, episode_only=False):
    sha = _binary_sha()
    if sha != expected_sha:
        raise ValueError("not requested diagnostic binary")
    if (
        tuple(native.balatro_action_names()) != s.CANONICAL_ACTIONS
        or tuple(map(tuple, native.balatro_action_selection_map())) != s.NATIVE_SELECTOR_MAP
    ):
        raise ValueError("diagnostic action ABI differs")
    env = BalatroVecEnv(1, threads=1, **s.exact_options({**mh.options(), "record": True}))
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
        if episode_only:
            return roots[11]
        results = {}
        for key, i in (("order", 1), ("pack", 6)):
            root = roots[i]
            b, packet, active = _reset(env, root)
            arms = successor_candidate_arms(
                root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], VMAP, packet
            )
            results[key] = dict(arms=len(arms), preflight=0, max_picks=max(len(p) for _, p in arms))
            if len(arms) > 192 or sum(r["preflight"] for r in results.values()) + len(arms) > 224:
                continue
            for arm in arms:
                b, packet, active = _reset(env, root)
                _step(env._core, b, packet, arm, active)
            results[key]["preflight"] = len(arms)
        return dict(
            status="DIAGNOSTIC-ONLY-UNQUALIFIED",
            native=sha,
            steps=len(TRACE),
            roots=len(roots),
            replay_exact=True,
            malformed_rejected=3,
            candidates=results,
            terminal_labels=0,
        )
    finally:
        env.close()


def death_canary(expected_sha):
    """One pre-nominated TRAIN script only; fresh native evidence for both directions."""
    import collections
    import sqlite3
    import zlib

    sha = _binary_sha()
    if sha != expected_sha:
        raise ValueError("not requested diagnostic binary")
    # Exact pre-nominated public script, not a corpus scan; ignore every old
    # observation, fingerprint, action, score, label and outcome.
    source = Path("artifacts/imitate/clean_coverage_599cae91cb04e958_79900000000.sqlite3")
    seed, deck = 79900000464, "b_erratic"
    expected_script = "0a700333c47fa6b101127b9129d06e0dcf514e25230b556940724f88742e865a"
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as db:
        (payload,) = db.execute("SELECT payload FROM games WHERE seed=? AND deck=?", (seed, deck)).fetchone()
    scripts = {r["script"] for r in json.loads(zlib.decompress(payload))["roots"]}
    (script,) = [q for q in scripts if hashlib.sha256(q.encode()).hexdigest() == expected_script]
    group_name = script.splitlines()[0].split()[1]
    split = hashlib.blake2b(("own-preference-v1:" + group_name).encode(), digest_size=8).digest()
    if int.from_bytes(split, "little") % 20 >= 14:
        raise ValueError("Death diagnostic source not TRAIN")
    pool = native.StartPool()
    sid = pool.add(script, [len(script.splitlines()) - 1])[0]
    core = native.BalatroCoreVecEnv(1, 1, record=True, **s.exact_options({}))
    core.set_start(0, pool, sid, False)
    width = native.balatro_obs_layout()[1]
    data = (
        np.zeros((1, width), np.float32),
        np.zeros((1, 44), np.float32),
        np.zeros((1, 153), np.uint8),
        np.zeros((1, 33, 3), np.int32),
        np.zeros((1, 32), np.int32),
    )
    live = np.ones(1, np.uint8)
    buf = s.Buffers(core, 1)

    def reset():
        core.reset_active(np.array([1], np.uint64), live, *data)
        return buf.rows(live, [0])

    packet = reset()
    obs, _, mask, spec, hctx = data
    actions = []
    for a in map(int, np.flatnonzero(mask[0])):
        if VMAP[a] >= 0 and public_build_item(obs[0], a)[0] == "c_death":
            lo, hi, bits = map(int, spec[0, VMAP[a]])
            if lo == hi == 2:
                actions.append((a, lo, hi, bits))
    if not actions:
        raise ValueError("fresh replay has no visible legal targeted Death")
    a, lo, hi, bits = actions[0]
    hand = group(obs[0], "hand")

    # Copy identity in shown rank/suit/enhancement/edition/seal; ignore any
    # hidden rows, latent identity, sell/score metadata or unobserved values.
    def key(row):
        return tuple(map(int, row[1:6]))

    def counts():
        return collections.Counter(key(row) for row in group(obs[0], "hand") if row[0] and not row[7])

    targets = [i for i in range(s.WIDTH) if bits >> i & 1 and hand[i, 0] and not hand[i, 7]]
    pair = None
    for i in targets:
        for j in targets:
            if i >= j or key(hand[i]) == key(hand[j]):
                continue
            try:
                for order in ((i, j), (j, i)):
                    s.decision_disposition(
                        mask, spec, hctx, packet.zone_counts, np.array([a], np.int32), s.pad_macro(a, order)[None]
                    )
            except ValueError:
                continue
            pair = (i, j)
            break
        if pair is not None:
            break
    if pair is None:
        raise ValueError("fresh Death lacks distinct public legal source/target pair")
    before = counts()
    source_keys = [key(hand[i]) for i in pair]
    exact = [v.copy() for v in (*data, *packet.arrays())]
    for order, ks in ((pair, source_keys), (pair[::-1], source_keys[::-1])):
        p = reset()
        for now, ref in zip((*data, *p.arrays()), exact, strict=True):
            np.testing.assert_array_equal(now, ref)
        pk = s.pad_macro(a, order)[None]
        s.decision_disposition(mask, spec, hctx, p.zone_counts, np.array([a], np.int32), pk)
        info = core.step_active(np.array([a], np.int32), pk, live, *data)
        assert successor_terminal_status(info, live) == []
        expected = before.copy()
        expected[ks[0]] += 1
        expected[ks[1]] -= 1
        np.testing.assert_equal(counts(), +expected)
    return dict(
        status="DIAGNOSTIC-ONLY-UNQUALIFIED",
        native=sha,
        source_script=expected_script,
        source_split="train",
        action=s.CANONICAL_ACTIONS[a],
        ordered_arms=[list(pair), list(pair[::-1])],
        preflight=2,
        physical_copy_both=True,
        terminal_labels=0,
    )


@torch.no_grad()
def continuation_canary(expected_sha):
    """Replay two ordered plays in independent 8- and 24-world panels."""
    root = capture_canary(expected_sha, episode_only=True)
    env = BalatroVecEnv(1, threads=1, **s.exact_options(mh.options()))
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
            p = tuple(i for i in range(s.WIDTH) if mask >> i & 1)
            if len(p) >= 2 and (0, p) in candidates and (0, p[::-1]) in candidates:
                choices.append((float(packet.values[0, k, 0]), p[::-1]))
        if not choices:
            raise ValueError("fixed diagnostic has no two legal public low-capacity ordered PLAY macros")
        _, p = min(choices)
        z = (0, p)
        assert a != z and a in candidates
        # Tiny deterministic own architecture, no loaded/saved checkpoint.
        torch.manual_seed(8)
        model = Policy(env.groups, d=8, layers=1, heads=2).eval()
        model.computed = computed.Computed(model.d)
        model.computed.history = nn.Linear(s.CONTEXT_SIZE, model.d, bias=False)
        nn.init.zeros_(model.computed.history.weight)
        model.computed.successor_order = s.OrderAdapter()
        receipt = s.native_receipt_fields(expected_sha)
        s.validate_native(native, model.actions, model.sel_verbs, receipt, expected_sha)
        s.validate_model_mapping(model)
        model = s.initialize_model(model).eval()

        frozen = {key: t.clone() for key, t in model.state_dict().items()}
        seen = s.Buffers(env._core, 1)
        steps = []
        for arm in (a, z):
            b, packet, active = _reset(env, root)
            forced = (torch.tensor([arm[0]]), torch.from_numpy(s.pad_macro(*arm)[None]).long())
            lp = s.actor(model, "cpu", *b, packet, forced=forced)[2]
            assert torch.isfinite(lp).all()
            _step(env._core, b, packet, arm, active)
            for stage, count in ((8598, 8), (8599, 24)):
                for world in range(count):
                    b, packet, active = _reset(env, root, 72_000_000_000 + stage * 100_000_000 + world)
                    assert torch.equal(lp, s.actor(model, "cpu", *b, packet, forced=forced)[2])
                    move = arm
                    for n in range(1, 9):
                        info = _step(env._core, b, packet, move, active)
                        if info["terminated"][0]:
                            steps.append(n)
                            break
                        packet = seen.rows(active, [0])
                        action, picks, *_ = s.actor(model, "cpu", *b, packet)
                        move = int(action[0]), s.unpack_macro(int(action[0]), picks[0].numpy())
                    else:
                        raise ValueError("diagnostic continuation bound exceeded")
        assert len(steps) == 64 and all(torch.equal(frozen[k], v) for k, v in model.state_dict().items())
        return dict(
            status="DIAGNOSTIC-ONLY-UNQUALIFIED",
            native=expected_sha,
            source_group="HSPZBH22",
            script_sha=hashlib.sha256(root["script"].encode()).hexdigest(),
            original_picks=list(a[1]),
            ordered_arms=[list(a[1]), list(z[1])],
            worlds=32,
            continuations=len(steps),
            forced_replay_lp_exact=True,
            max_steps=max(steps),
            continuation_actor_steps=sum(steps) - len(steps),
            model_unchanged=True,
            diagnostic_terminal_outcomes=len(steps),
            terminal_labels=0,
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-sha", required=True)
    parser.add_argument("--capture", action="store_true", help="bounded no-model native capture/replay diagnostic")
    parser.add_argument("--death", action="store_true", help="exact pre-nominated TRAIN Death root replay")
    parser.add_argument("--continuation", action="store_true", help="bounded no-update continuation diagnostic")
    args = parser.parse_args()
    if sum((args.capture, args.death, args.continuation)) > 1:
        parser.error("choose one diagnostic")
    fn = (
        continuation_canary
        if args.continuation
        else death_canary
        if args.death
        else capture_canary
        if args.capture
        else actor_canary
    )
    print(json.dumps(fn(args.native_sha), sort_keys=True))
