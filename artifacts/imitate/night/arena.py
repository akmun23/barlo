"""Whole new Gold games with one model, always its likeliest move: who wins, how far it gets, and how many moves did nothing at all.
CHECKPOINT may be a plain network or a whole player in one file (judged.py), which needs none of the following.
environment JUDGE=FILE:MARGIN lets the judge (judge_fit.py) replace a move by a scored hand where it expects more than MARGIN.
usage: arena.py CHECKPOINT OUT FIRST SEEDS [THREADS]   (SEEDS x 15 decks; the same seeds for every model, so results are compared in pairs)"""

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import judged
import search_base as L

lb, exact = L.lb, L.exact
path, out, first, count = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
dev = os.environ.get("BARLO_ARENA_DEVICE", "cuda")
if dev not in ("cpu", "cuda"):
    raise ValueError("unsupported arena device")
n = int(os.environ.get("BARLO_ARENA_SLOTS", "384" if dev == "cuda" else "64"))
encoder = lb.HalfPrecision if dev == "cuda" else None
if dev == "cpu":
    torch.set_num_threads(int(os.environ.get("BARLO_CPU_THREADS", "4")))
BASE = int(os.environ.get("BARLO_ARENA_BASE", "355000080000"))
assert 0 <= first and count > 0 and first + count <= 20_000
if BASE != 355_000_080_000:
    import seed_ledger

    reserved = seed_ledger.load()["runs"].get(str(BASE))
    if not reserved or not BASE <= BASE + first < BASE + first + count <= reserved["seed_range"][1]:
        raise ValueError("new arena panel must have a matching seed-ledger reservation")
rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))

ONE = (
    judged.Judged(path, L.sim.balatro_obs_layout()[0], L.sim, rec, dev).eval() if judged.is_judged(path) else None
)  # a whole player in one file: nothing to be set
model = None if ONE else exact.load_successor(path, L.sim.balatro_obs_layout()[0], L.sim, rec, dev)[0].eval()
cpu_encoder = os.environ.get("BARLO_ARENA_CPU_ENCODER", "torch")
if cpu_encoder != "torch":
    if dev != "cpu" or cpu_encoder not in ("ov-f32", "ov-bf16"):
        raise ValueError("unsupported CPU arena encoder")
    if os.environ.get("COMMITTEE"):
        raise ValueError("accelerated CPU encoder is not supported with a committee")
    from cpu_encoder import encoder as accelerated_encoder

    encoder = accelerated_encoder(ONE.network if ONE else model, cpu_encoder[3:], torch.get_num_threads())
    if ONE:
        ONE.encoder_type = encoder
head = dict(model=L.sha(path), native=rec["native"], base=BASE)
tape_path = os.environ.get("BARLO_ARENA_TAPES")
training_decks = os.environ.get("BARLO_ARENA_TRAIN_DECKS")
training_indices = os.environ.get("BARLO_ARENA_TRAIN_INDICES")
if (training_decks or training_indices) and not tape_path:
    raise ValueError("a deck subset is only permitted for reserved training tapes")
if tape_path:
    if BASE == 355_000_080_000 or ONE is None:
        raise ValueError("training tapes require a dedicated reserved panel and the combined player")
    if not reserved["owner"].startswith("barlo-training-"):
        raise ValueError("training tapes cannot use a held evaluation reservation")
    tape_path = pathlib.Path(tape_path)
    head["training_tapes"] = {"first": first, "count": count}
    if training_decks:
        names = training_decks.split(",")
        if len(set(names)) != len(names) or any(x not in L.DECKS for x in names):
            raise ValueError("invalid or duplicate training deck name")
        training_decks = {L.DECKS.index(x) for x in names}
        if not any((BASE + s) % 15 in training_decks for s in range(first, first + count)):
            raise ValueError("seed reservation contains no requested training deck")
        head["training_tapes"]["decks"] = sorted(names)
    if training_indices:
        indices = [int(x) for x in training_indices.split(",")]
        if len(set(indices)) != len(indices) or any(not first <= i < first + count for i in indices):
            raise ValueError("invalid or duplicate training seed index")
        training_indices = set(indices)
        if not any(not training_decks or (BASE + i) % 15 in training_decks for i in training_indices):
            raise ValueError("training seed indices and deck subset do not intersect")
        head["training_tapes"]["indices"] = sorted(indices)
if dev != "cuda" or n != 384:
    head["execution"] = {"device": dev, "slots": n, "precision": "fp32" if dev == "cpu" else "fp16"}
    if cpu_encoder != "torch":
        head["execution"].update(encoder=cpu_encoder, precision=cpu_encoder[3:])
JUDGE = None
if os.environ.get("USEFUL"):
    head["useful"] = 1  # no move that lays things in the order they are in
if os.environ.get("JUDGE") or os.environ.get("USEFUL"):
    import judge
if os.environ.get("JUDGE"):
    JUDGE = judge.Judge(*os.environ["JUDGE"].split(":"))
    head["judge"] = JUDGE.name
AHEAD = None
if os.environ.get("BARLO_COPY_ORDER_REVIEW") and ONE is None:
    raise ValueError("copy order review requires the combined player")
if ONE:
    assert not any(os.environ.get(k) for k in ("JUDGE", "USEFUL", "COMMITTEE", "AHEAD"))
    head["one"] = ONE.head
    if os.environ.get("BARLO_COPY_ORDER_REVIEW"):
        ONE.judge.copy_review = True
        head["copy_order_review"] = "public-compatible-repair-proposals-v1"
if ONE or os.environ.get("AHEAD"):
    import whatif

    AHEAD = whatif.S.Scout(128, rec)
    head.update(
        {} if ONE else dict(ahead=1)
    )  # sales and orders are weighed too, by what the table would say after them

ORDERED = None
if os.environ.get("ORDERED_CLEAR_HEAD"):
    if ONE is None:
        raise ValueError("ordered research head requires the combined player")
    from ordered_clear import RuntimeOrderedClear

    lo, hi = map(int, os.environ["ORDERED_CLEAR_BANK"].split(":"))
    ORDERED = RuntimeOrderedClear(os.environ["ORDERED_CLEAR_HEAD"], path, rec, lo, hi)
    head["ordered_clear"] = ORDERED.provenance


COPY_EFFECT = None
if os.environ.get("BARLO_COPY_EFFECT_REVIEW"):
    if ONE is None or ONE.judge.copy_review:
        raise ValueError("copy effect review requires the combined player without the separate copy judge option")
    from copy_order_review import CopyEffectReview

    lo, hi = map(int, os.environ["BARLO_COPY_EFFECT_BANK"].split(":"))
    mode = os.environ["BARLO_COPY_EFFECT_REVIEW"]
    if mode not in ("1", "wide", "ranked"):
        raise ValueError("unsupported copy effect review mode")
    ranker = None
    if mode == "ranked":
        if tape_path:
            raise ValueError("ranked order evaluation is not a factual training tape")
        from strategic_fact_ranker import FactRanker

        ranker = FactRanker(os.environ["BARLO_ORDER_FACT_RANKER"], head["model"], rec["native"])
    COPY_EFFECT = CopyEffectReview(
        rec, lo, hi, wide=(mode == "wide"), trace=out.with_suffix(".copy.jsonl") if tape_path else None, ranker=ranker
    )
    head["copy_effect_review"] = COPY_EFFECT.provenance
    if tape_path:
        head["copy_effect_trace"] = "public-effect-v1-unqualified-until-replay"

OTHERS = [
    exact.load_successor(pathlib.Path(x), L.sim.balatro_obs_layout()[0], L.sim, rec, dev)[0].eval()
    for x in os.environ.get("COMMITTEE", "").split(",")
    if x
]
if OTHERS:
    head["committee"] = os.environ["COMMITTEE"]


def together(b, packet):
    """Each model names its likeliest move; the one that all together find likeliest is played."""
    c = packet.device(dev, b[4])
    legal, spec = torch.from_numpy(b[2]).to(dev).bool(), torch.from_numpy(b[3]).to(dev).long()
    x = torch.from_numpy(np.concatenate(b[:2], 1)).to(dev)
    every = [model, *OTHERS]
    o = [exact.successor_forward(m, x, b[0], c, encoder_type=encoder, amp=dev == "cuda") for m in every]
    said = [exact.macros(m, q, c, legal, spec, b[4])[:2] for m, q in zip(every, o)]
    score = torch.stack(
        [
            sum(exact.macros(m, q, c, legal, spec, b[4], forced=(a.long(), p.long()))[2] for m, q in zip(every, o))
            for a, p in said
        ]
    )
    k = score.argmax(0)
    r = torch.arange(len(k), device=dev)
    return (
        torch.stack([a for a, _ in said])[k, r].cpu().numpy().astype(np.int32),
        torch.stack([p for _, p in said])[k, r].cpu().numpy().astype(np.int32),
        int((k > 0).sum()),
    )


def act(b, packet, on):
    """The model's likeliest moves, and where the judge expects more of a scored hand, that hand."""

    def what(rows, moves):
        if not rows:
            return []
        rows = [int(j) for j in rows]
        k = {j: n for n, j in enumerate(dict.fromkeys(rows))}
        scripts = core.recorded_scripts([int(on[j]) for j in k])
        roots = [dict(script=x, at=L._count(x), deck=L.DECKS[job[int(on[j])][1]]) for j, x in zip(k, scripts)]
        AHEAD.take(roots)
        if ONE and ONE.judge.copy_review:
            # New early copy reviews replay more roots. Only compare previews
            # whose complete public packet agrees with the actual decision.
            valid = set()
            for i, j in enumerate(k):
                try:
                    _, rb, rp = AHEAD.input_rows(AHEAD.reset([(i, 0)], False))
                    if all(
                        np.array_equal(x[j : j + 1], y)
                        for x, y in zip((*b, *packet.arrays()), (*rb, *rp.arrays()), strict=True)
                    ):
                        valid.add(i)
                except (ValueError, RuntimeError, exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
                    continue
            chosen = [n for n, j in enumerate(rows) if k[j] in valid]
            out = [None] * len(rows)
            if chosen:
                for n, value in zip(
                    chosen, whatif.best_after(AHEAD, roots, [(k[rows[n]], moves[n]) for n in chosen]), strict=True
                ):
                    out[n] = value
            return out
        return whatif.best_after(AHEAD, roots, [(k[j], m) for j, m in zip(rows, moves)])

    if ONE:
        a, p, s = ONE.act(b, packet, what)
        if ORDERED:
            s += ORDERED.apply(b, packet, a, p, on, core, buf, [L.DECKS[job[int(i)][1]] for i in on])
        if COPY_EFFECT:
            s += COPY_EFFECT.apply(
                b,
                packet,
                a,
                p,
                on,
                core,
                buf,
                [L.DECKS[job[int(i)][1]] for i in on],
                source_steps=moves[on],
                source_seeds=[BASE + job[int(i)][0] for i in on],
                source_actor=head["model"],
            )
        return a, p, s
    if OTHERS:
        return together(b, packet)
    if JUDGE is None and "useful" not in head:
        return (
            *lb.numpy_moves(exact._actor_from_valid_packet(model, dev, *b, packet, encoder_type=encoder)),
            0,
        )
    c = packet.device(dev, b[4])
    legal, spec = torch.from_numpy(b[2]).to(dev).bool(), torch.from_numpy(b[3]).to(dev).long()
    o = exact.successor_forward(
        model, torch.from_numpy(np.concatenate(b[:2], 1)).to(dev), b[0], c, encoder_type=encoder, amp=dev == "cuda"
    )
    a, p, *_ = exact.macros(model, o, c, legal, spec, b[4])
    a, p = a.cpu().numpy().copy(), p.cpu().numpy().astype(np.int32).copy()
    if "useful" in head:
        for j, x in judge.useful(model, b, packet, c, o, legal, spec, a, p).items():
            a[j], p[j] = x[1], x[2]
    swap = JUDGE(model, b, packet, c, o, legal, spec, a, p, what if AHEAD else None) if JUDGE else {}
    for j, x in swap.items():
        a[j], p[j] = x[1], x[2]
    return a, p, len(swap)


env = L.BalatroVecEnv(
    n,
    threads=int(sys.argv[5]) if len(sys.argv) > 5 else 5,
    **exact.exact_options({**L.research_options(), "record": bool(AHEAD)}),
)
core = env._core
buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
see = exact.Buffers(core, n)
if out.exists():
    lines = out.read_text().splitlines()
    assert json.loads(lines[0]) == head
    have = {tuple(json.loads(x)[:2]) for x in lines[1:]}
else:
    out.write_text(json.dumps(head) + "\n")
    have = set()
todo = iter(
    [
        (s, d)
        for s in range(first, first + count)
        for d in ([(BASE + s) % 15] if tape_path else range(15))
        if (s, d) not in have
        and (not training_decks or d in training_decks)
        and (not training_indices or s in training_indices)
    ]
)
live, job, empty, moves = np.zeros(n, np.uint8), [None] * n, np.zeros(n, int), np.zeros(n, int)
tapes = [[] for _ in range(n)] if tape_path else None
failure_path = out.with_suffix(".failures.jsonl")


def failure(lane, reason):
    row = {
        "game": job[lane],
        "seed": BASE + job[lane][0],
        "deck": L.DECKS[job[lane][1]],
        "ante": int(buf[0][lane, 10]),
        "moves": int(moves[lane]),
        "reason": reason,
        "native": rec["native"],
        "model": head["model"],
    }
    if AHEAD:
        try:
            row["script"] = core.recorded_scripts([int(lane)])[0]
        except (ValueError, RuntimeError) as e:
            row["script_error"] = str(e)
    with failure_path.open("a") as f:
        f.write(json.dumps(row) + "\n")


done, won, swapped, begin = 0, 0, 0, time.time()
with torch.inference_mode(), out.open("a", buffering=1) as f:
    while True:
        fresh, seeds = np.zeros(n, np.uint8), np.zeros(n, np.uint64)
        for i, t in zip(np.flatnonzero(live == 0), todo):
            job[i] = t
            fresh[i] = 1
            seeds[i] = BASE + t[0]
            empty[i] = moves[i] = 0
            if tapes is not None:
                tapes[i].clear()
            env.set_deck(int(i), L.DECKS[t[1]], 8)
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)
            live |= fresh
        if not live.any():
            break
        on = np.flatnonzero(live)
        try:
            packet = see.rows(live, on)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
            for i in {int(x[0]) for x in e.details}:
                failure(i, {"exception": type(e).__name__, "details": [str(x) for x in e.details if int(x[0]) == i]})
                live[i] = 0
                f.write(
                    json.dumps(
                        [*job[i], None, int(buf[0][i, 10]), int(moves[i]), int(empty[i])]
                        + ([None] if tapes is not None else [])
                    )
                    + "\n"
                )
            continue
        a, p, s = act([x[on] for x in buf], packet, on)
        swapped += s
        for j, i in enumerate(on):
            if a[j] in L.ORDER:
                q = p[j][p[j] >= 0]
                empty[i] += bool((np.diff(q) > 0).all())
        moves[on] += 1
        if tapes is not None:
            for i, action, picks_row in zip(on, a, p, strict=True):
                tapes[i].append([int(action), *map(int, picks_row)])
        acts, picks = np.full(n, -1, np.int32), np.full((n, exact.WIDTH), -1, np.int32)
        acts[on], picks[on] = a, p
        info = core.step_active(acts, picks, live, *buf)
        illegal = on[info["illegal"][on].astype(bool)]
        if len(illegal):
            for i in illegal:
                failure(i, {"native_flags": ["illegal"], "action": int(acts[i]), "picks": picks[i].tolist()})
            raise ValueError("illegal arena action; see failure receipt")
        end = {i: None for i in on if any(info[k][i] for k in L.BAD)}
        for i in end:
            failure(i, {"native_flags": [k for k in L.BAD if info[k][i]]})
            live[i] = 0
        end.update({i: w for i, (w, _) in exact.successor_terminal_status(info, live)})
        for i, w in end.items():
            f.write(
                json.dumps(
                    [*job[i], None if w is None else int(w), int(buf[0][i, 10]), int(moves[i]), int(empty[i])]
                    + ([None if w is None else tapes[i]] if tapes is not None else [])
                )
                + "\n"
            )
            live[i] = 0
            done += 1
            won += bool(w)
            if done % 500 == 0:
                print(
                    done,
                    round(won / done, 3),
                    "replaced a game",
                    round(swapped / done, 2),
                    round(time.time() - begin),
                    "s",
                    flush=True,
                )

if ORDERED:
    print("ordered-clear", dict(ORDERED.counts), "preview seconds", round(ORDERED.preview_seconds, 2), flush=True)
if COPY_EFFECT:
    print("copy-effect", dict(COPY_EFFECT.counts), "preview seconds", round(COPY_EFFECT.preview_seconds, 2), flush=True)

if tape_path:
    # The JSONL journal is the resume checkpoint. The existing replay tools
    # consume a compact atomic NPZ of completed, supported terminal games.
    rows = [r for r in map(json.loads, out.read_text().splitlines()[1:]) if r[2] is not None]
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("training journal is empty or contains duplicate seeds")
    rows.sort(key=lambda r: r[0])
    target = tape_path.with_suffix(".part.npz")
    np.savez_compressed(
        target,
        head=json.dumps(dict(head, first=BASE, games=count, stake=8)),
        index=np.array([r[0] for r in rows]),
        n=np.array([len(r[6]) for r in rows]),
        won=np.array([r[2] for r in rows], np.uint8),
        moves=np.concatenate([np.asarray(r[6], np.int16) for r in rows]),
    )
    from review import replay

    with np.load(target) as saved:
        replay({k: saved[k] for k in saved.files}, json.loads(str(saved["head"])), range(len(rows)), lambda *_: None)
    target.replace(tape_path)
    print("recorded and replay-verified", len(rows), "terminal tapes", flush=True)
