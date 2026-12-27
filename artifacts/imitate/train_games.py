"""Learn from whole recorded games: the moves of stronger players, and from every game how likely it is to be won.

RESEARCH ONLY. The games are played again by our own engine while training, so the inputs are exactly those of play.
Every 20th round of the 15 decks is held out, so each deck is tested alike. Ordered native moves retain their exact
witness; two/three-card DISCARD selections use the exact marginal of their native unordered bitset.
Of our own games only the won ones and independently confirmed local actions teach moves; every game, won or lost,
teaches the chance of winning. Within each source every deck teaches moves equally much: a deck that is seldom won would
otherwise teach least, though it has most to learn. The saved model is the running average of the weights. Goes on where it was stopped.
Runs on one graphics card, or under torch.distributed.run on many processors, each with its own games and a share of the batch.
"""

import argparse
import contextlib
import copy
import datetime
import gzip
import hashlib
import json
import os
import queue
import threading
import time
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
import torch
import torch.distributed as dist
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, StartPool
from label_batch import PHASES, packet_prints
from practice import HalfPrecision
from selfplay_own import atomic, qualified_receipt

from barlo.eval import research_options

IS_PLAY = np.array([a.startswith("PLAY") for a in ACTIONS])
DISCARD = ACTIONS.index("DISCARD")
SELECTOR_MAP = np.array([v for _, v in exact.NATIVE_SELECTOR_MAP], dtype=np.int64)
HELD_OUT = 20
SUPERVISION_SCHEMA = "ordered-witness-small-discard-v1"


def corpus_identity(games):
    """Digest the actual loaded training/replay corpus and split, in file order.

    Hash contiguous array views without another file pass or a full byte copy.
    Starting scripts/seed tuples bind the moves to their exact replay roots.
    """
    h = hashlib.sha256()
    h.update(json.dumps(games.start, separators=(",", ":")).encode())
    for key in ("moves", "won", "held", "at", "source", "good", "deck", "teach"):
        a = np.ascontiguousarray(getattr(games, key))
        h.update(json.dumps((key, a.dtype.str, a.shape), separators=(",", ":")).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def supervision_receipt(games, actor_receipt, start_sha, only_value, value_weight):
    clean = getattr(games, "clean_manifest_hashes", ())
    receipt = dict(schema=SUPERVISION_SCHEMA, corpus=corpus_identity(games), actor=actor_receipt,
                   start_sha=start_sha, only_value=bool(only_value), value_weight=float(value_weight))
    if clean:
        receipt.update(schema=SUPERVISION_SCHEMA + ("+canonical-clean-tape-v3" if getattr(games, "shop_tapes", False) else "+canonical-clean-view-v2"), clean_manifests=list(clean))
    if getattr(games, "policy", {}):
        receipt["schema"] += "+counterfactual-policy-credit-v1"
    return receipt


def require_resume_receipt(state, expected):
    """Never continue old optimizer/EMA/schedule under a different loss."""
    if state.get("supervision") != expected:
        raise ValueError("different or missing ordered-supervision resume receipt; use a fresh --out with the chosen --start checkpoint")


def held_out(index):
    """The decks take turns from game to game, so whole rounds of them are held out: every 20th game would always be one of the same three."""
    return index // len(DECKS) % HELD_OUT == 0


class Games:
    """Recorded games of any source: how each starts, its moves and whether it was won."""

    def __init__(self, paths, clean_manifests=()):
        self.start, won, n, self.source, moves, held, good_ = [], [], [], [], [], [], []
        clean = None
        if clean_manifests:
            from clean_own_replay import CleanViews

            clean = CleanViews(clean_manifests, native=exact.native_binary_sha(antezero_sim))
        self.clean_manifest_hashes = clean.hashes if clean is not None else []
        self.shop_tapes = bool(clean is not None and clean.shop_records)
        self.clean_labels, self.clean_fingerprints, self.policy = {}, {}, {}
        offset = 0
        for path in paths:
            z = np.load(path)
            if "good" in z:  # published games start from their script's first line
                source, part = path.stem.rsplit("_", 1)
                with gzip.open(f"artifacts/upstream/{source}/games.jsonl.gz", "rt") as f:
                    heads = [json.loads(x)["script"].split("\n", 1)[0] + "\n" for k, x in enumerate(f) if int(part) <= k < int(part) + len(z["n"])]
                index, good = z["k"], z["good"]
            else:
                source, first = "own", json.loads(str(z["head"]))["first"]
                heads = [(DECKS[(first + int(i)) % len(DECKS)], first + int(i)) for i in z["index"]]
                index, good = z["index"], np.ones(len(z["index"]), bool)
            self.start += heads
            self.source += [source] * len(heads)
            split = held_out(index)
            won.append(z["won"]), held.append(split), good_.append(good)
            lengths = z["n"]
            original = (z["acts"] if "acts" in z else z["moves"]).astype(np.int16)
            if clean is not None:
                labels, fingerprints = clean.for_source(path, z, split)
                policy = clean.policy_source(path, z, split, original, labels, fingerprints)
                original, lengths, labels, fingerprints = clean.shorten(path, z, split, original, labels, fingerprints, policy)
                self.policy.update({offset+t: target for t, target in clean.remap_policy(path, policy).items()})
                self.clean_labels.update({offset + t: target for t, target in labels.items()})
                self.clean_fingerprints.update({offset + t: fp for t, fp in fingerprints.items()})
            moves.append(original)
            n.append(lengths)
            offset += len(original)
            z.close()
        if clean is not None:
            clean.finish()
        self.won, self.moves, self.held = np.concatenate(won).astype(np.float32), np.concatenate(moves), np.concatenate(held)
        self.at = np.concatenate([[0], np.cumsum(np.concatenate(n))])
        self.source, self.good = np.array(self.source), np.concatenate(good_)  # a game that did not replay to its end is left out
        self.deck = np.array([s.split()[3] if isinstance(s, str) else s[0] for s in self.start])
        teaches = self.good & ~self.held & ((self.won > 0) | (self.source != "own"))
        self.teach = np.where((self.won > 0) | (self.source != "own"), 1.0, 0.0).astype(np.float32)  # weight of its moves
        counts = np.diff(self.at).copy()
        for t, target in self.clean_labels.items():
            if target is None:
                counts[np.searchsorted(self.at, t, side="right") - 1] -= 1
        for source in np.unique(self.source):
            here = teaches & (self.source == source)
            for deck in np.unique(self.deck[here]):
                share = counts[here & (self.deck == deck)].sum() / counts[here].sum()
                self.teach[(self.source == source) & (self.deck == deck)] /= share * len(np.unique(self.deck[here]))


def stream(games, ids, lanes, threads, seed, forever, share=1.0, policy_weights=False):
    """Decisions of many games at once, one per lane, or a random `share` of them: (model inputs, move, exact-small-discard flag, won, game)."""
    rng = np.random.default_rng(seed)
    env, pool = BalatroVecEnv(lanes, threads=threads, **exact.exact_options(research_options())), StartPool()
    core, seen, point = env._core, exact.Buffers(env._core, lanes), {}
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)

    def order():
        while True:
            yield from rng.permutation(ids)
            if not forever:
                return

    todo, live = order(), np.zeros(lanes, np.uint8)
    clean_labels = getattr(games, "clean_labels", {})
    clean_fingerprints = getattr(games, "clean_fingerprints", {})
    policy = getattr(games, "policy", {})
    at, end, game = (np.zeros(lanes, int) for _ in range(3))
    wait = rng.integers(0, 300, lanes) if forever else np.zeros(lanes, int)  # spreads the lanes over the antes
    t = 0
    while True:
        need, fresh, seeds = np.flatnonzero((live == 0) & (wait <= t)), np.zeros(lanes, np.uint8), np.zeros(lanes, np.uint64)
        for i, g in zip(need, todo, strict=False):
            start = games.start[g]
            if isinstance(start, str):
                if g not in point:
                    point[g] = pool.add(start, [0])[0]
                env.set_start(int(i), pool, point[g], reseed=False)
            else:
                env.set_start(int(i))
                env.set_deck(int(i), start[0], 8)
                seeds[i] = start[1]
            game[i], at[i], end[i], fresh[i] = g, games.at[g], games.at[g + 1], 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)
            live |= fresh
        t += 1
        on = np.flatnonzero(live)
        if not len(on):
            if forever:
                continue
            env.close()
            return
        row = games.moves[at[on]]
        a, pk = row[:, 0].astype(np.int32), row[:, 1:].astype(np.int32)
        if not env._masks[on, a].all():
            raise RuntimeError("a recorded move is not allowed here")
        take = on if share >= 1 else on[rng.random(len(on)) < share]
        if clean_labels:
            replaced = [i for i in on if int(at[i]) in clean_fingerprints]
            if replaced:
                prints = core.policy_fingerprints(np.asarray(replaced, np.int64), *buf)
                for i, fp in zip(replaced, prints, strict=True):
                    if tuple(fp) != clean_fingerprints[int(at[i])] or not buf[2][i, int(clean_labels[int(at[i])][0])]:
                        raise ValueError("clean label replay root or native legal action differs")
            take = np.asarray([i for i in take if int(at[i]) not in clean_labels or clean_labels[int(at[i])] is not None], np.int64)
        packet = None
        while packet is None and len(take):
            some = np.zeros(lanes, np.uint8)
            some[take] = 1
            try:
                packet = seen.rows(some, take)
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                take = np.setdiff1d(take, [row[0] for row in e.details])  # no model may be shown these positions
        if len(take):
            k = np.searchsorted(on, take)
            # Preserve the stream's column count for private replay consumers.
            # This flag certifies a native unordered DISCARD bitset of two or
            # three explicit picks, not the former heuristic free-prefix loss.
            target_a, target_pk = a[k], pk[k]
            if clean_labels:
                changed = []
                for j, i in enumerate(take):
                    target = clean_labels.get(int(at[i]))
                    if target is not None:
                        target_a[j], target_pk[j] = target[0], target[1:]
                        changed.append(j)
                if changed:
                    j = np.asarray(changed, np.int64)
                    lanes_changed = take[j]
                    exact.decision_disposition(buf[2][lanes_changed], buf[3][lanes_changed], buf[4][lanes_changed],
                                               packet.zone_counts[j], target_a[j], target_pk[j])
            count = (target_pk >= 0).sum(1)
            small_discard = (target_a == DISCARD) & np.isin(count, (2, 3))
            batch = (*(z[take] for z in buf), *packet.arrays(), target_a, target_pk, small_discard, games.won[game[take]], game[take].copy())
            if policy_weights:
                weights = games.teach[game[take]].copy()
                changed = [j for j, i in enumerate(take) if int(at[i]) in policy]
                if changed:
                    selected = take[changed]
                    fps = core.policy_fingerprints(selected, *buf)
                    packets = packet_prints(packet)
                    for j, fp in zip(changed, fps, strict=True):
                        weight, expected_fp, expected_packet = policy[int(at[take[j]])]
                        if tuple(fp) != expected_fp or packets[j].hex() != expected_packet or games.held[game[take[j]]]:
                            raise ValueError("counterfactual native public source root differs")
                        weights[j] = weight
                yield (weights, *batch)
            else:
                yield batch
        act, picks = np.full(lanes, -1, np.int32), np.full((lanes, exact.WIDTH), -1, np.int32)
        act[on], picks[on] = a, pk
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("illegal recorded move")
        at[on] += 1
        over = on[at[on] >= end[on]]
        if not (info["terminated"] | info["truncated"])[over].all():
            raise RuntimeError("a game did not end where it should")
        live[over] = 0


def mixed(parts, rows, seed):
    """Mixes the decisions of several steps before they are used."""
    rng, held, n = np.random.default_rng(seed), [], 0
    for p in parts:
        held.append(p)
        n += len(p[-1])
        if n >= rows:
            ix = rng.permutation(n)
            b = [np.concatenate(z)[ix] for z in zip(*held, strict=True)]
            held, n = [], 0
            yield b


def ahead(it, size=1):
    q = queue.Queue(size)

    def work():
        try:
            for x in it:
                q.put(x)
            q.put(None)
        except BaseException as e:  # noqa: BLE001 - shown by the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not None:
        if isinstance(x, BaseException):
            raise x
        yield x


def validate_policy_targets(mask, spec, a, pk, discard_sets):
    """Reject inactive/stale targets at the loss boundary without a GPU sync."""
    n = len(a)
    if (a.shape != (n,) or pk.shape != (n, exact.WIDTH) or discard_sets.shape != (n,)
            or not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(pk.dtype, np.integer)
            or np.any((a < 0) | (a >= len(SELECTOR_MAP))) or not mask[np.arange(n), a].all()):
        raise ValueError("invalid recorded training action")
    vi = SELECTOR_MAP[a]
    hi = spec[np.arange(n), np.maximum(vi, 0), 1]
    active = (vi >= 0) & (hi >= 0)
    if (np.any(pk[~active] != -1) or np.any(pk < -1)
            or np.any((pk[:, 1:] >= 0) & (pk[:, :-1] < 0))):
        raise ValueError("invalid inactive/padded training picks")
    count = (pk >= 0).sum(1)
    if not np.array_equal(discard_sets, (a == DISCARD) & np.isin(count, (2, 3))):
        raise ValueError("discard set certificate differs from native action and explicit pick count")


def likelihood(model, dev, b):
    """Log-probability of the recorded action and of its cards, the action probabilities and the value output, per row."""
    obs, sel, mask, spec, hctx, *packet, a, pk, discard_sets, _, _ = b
    validate_policy_targets(mask, spec, a, pk, discard_sets)
    c = exact.Packet(*packet).device(dev, hctx)

    def on(z):
        return torch.from_numpy(np.ascontiguousarray(z)).to(dev, non_blocking=True)

    out = exact.successor_forward(model, on(np.concatenate([obs, sel], 1)), obs, c, amp=dev == "cuda", encoder_type=HalfPrecision if dev == "cpu" else None)
    act, lp_a = on(a).long(), exact.action_logp(model, out[0].float(), out[3].float(), on(mask).bool())
    vi = model.sel_vmap[act]
    lo, hi, el = on(spec).long().gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    r = torch.where((vi >= 0) & (hi >= 0))[0]
    cards = torch.zeros(len(a), device=dev)
    if len(r):
        picks = on(pk).long()
        count = (picks >= 0).sum(1)
        small_discard = on(discard_sets).bool()
        ordered = r[~small_discard[r]]
        if len(ordered):
            lp = exact.choose(model, out, c, ordered, act[ordered], vi[ordered], lo[ordered], hi[ordered],
                              el[ordered], hctx, forced_order=picks[ordered],
                              max_steps=max(exact.LIMITS[0], int(hi[ordered].max())))[1]
            cards = cards.index_add(0, ordered, lp)
        for size in (2, 3):
            chosen = r[small_discard[r] & (count[r] == size)]
            if len(chosen):
                lp = exact.discard_set_logp(model, out, c, chosen, act[chosen], vi[chosen], lo[chosen],
                                           hi[chosen], el[chosen], hctx, picks[chosen], size)
                cards = cards.index_add(0, chosen, lp)
    return lp_a.gather(1, act[:, None])[:, 0], cards, lp_a, out[1].float()


@torch.no_grad()
def judge(model, dev, games, bank):
    """On games never trained on, per source and kind of decision: how likely the recorded moves are."""
    rows = []
    for s in range(0, len(bank[-1]), 512):
        b = [z[s:s + 512] for z in bank]
        la, lc, lp, v = likelihood(model, dev, b)
        top = lp.argmax(1).cpu().numpy()
        value = model.value(v).clamp(0, 1).cpu().numpy()
        rows.append(np.stack([-la.cpu().numpy(), -lc.cpu().numpy(), (top == b[-5]) | (IS_PLAY[top] & IS_PLAY[b[-5]]), (value - b[-2]) ** 2], 1))
    rows, state, source = np.concatenate(rows), bank[0][:, :10].argmax(1), games.source[bank[-1]]
    report = {}
    for name in np.unique(source):
        on = source == name
        base = games.won[bank[-1][on]].mean()
        report[name] = dict(zip(("action", "cards", "same", "value_error"), rows[on].mean(0).round(4).tolist(), strict=True), value_base=round(float(base * (1 - base)), 4))
        report[name] |= {kind: round(float(rows[on & np.isin(state, st), :2].sum(1).mean()), 3) for kind, st in PHASES.items()}
    loss, deck = rows[:, :2].sum(1), games.deck[bank[-1]]
    return report | dict(decks={d[2:]: round(float(loss[deck == d].mean()), 3) for d in DECKS if (deck == d).any()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path, nargs="+")
    p.add_argument("--clean-manifest", type=Path, action="append", default=[], help="exact source label-view manifest; original games are still replayed")
    p.add_argument("--start", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--micro", type=int, default=256)
    p.add_argument("--lanes", type=int, default=512)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--value", type=float, default=0.1)
    p.add_argument("--only-value", action="store_true", help="games that show what a position is worth, not how to play it")
    p.add_argument("--average", type=float, default=0.998)
    p.add_argument("--every", type=int, default=250)
    args = p.parse_args()
    torch.manual_seed(0)
    many = "RANK" in os.environ
    torch.set_num_threads(1 if many else 2)
    if many:
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=1))
    rank, world = (dist.get_rank(), dist.get_world_size()) if many else (0, 1)
    if args.batch % (world * args.micro):
        raise ValueError("the batch must be shared equally")
    own = args.batch // world
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.monotonic()
    receipt, games = qualified_receipt(), Games(args.games, args.clean_manifest)
    supervision = supervision_receipt(games, receipt, exact.sha(args.start), args.only_value, args.value)
    model, config = exact.load_successor(args.start, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, dev)
    mean, opt = copy.deepcopy(model).requires_grad_(False), torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=dev == "cuda")
    state, step = args.out.with_suffix(".state.pt"), 0
    if state.exists():
        old = torch.load(state, map_location=dev, weights_only=False)  # our own file; it may hold numpy numbers
        require_resume_receipt(old, supervision)
        model.load_state_dict(old["model"]), mean.load_state_dict(old["mean"]), opt.load_state_dict(old["opt"])
        step = old["step"]
        del old
    if rank == 0:  # it tests and saves for all
        held = np.flatnonzero(games.held & games.good)
        held = np.random.default_rng(2).permutation(held)
        held = np.concatenate([held[games.deck[held] == d][:25] for d in DECKS])
        bank = [np.concatenate(z) for z in zip(*stream(games, held, 150, 4, 1, False, share=0.07), strict=True)]
        print(json.dumps(dict(games={s: int((games.source == s).sum()) for s in np.unique(games.source)}, decisions=int(games.at[-1]),
                              held_out=len(bank[-1]), step=step, supervision=supervision,
                              args={k: str(v) for k, v in vars(args).items()})), flush=True)
        print(json.dumps(dict(step=step, held_out=judge(mean, dev, games, bank))), flush=True)
    source, sums, params = ahead(mixed(stream(games, np.flatnonzero(~games.held & games.good), args.lanes, args.threads, (step + 3) * world + rank, True, policy_weights=True), 8 * own, step * world + rank)), [], list(model.parameters())
    while step < args.steps:
        b = next(source)
        for s in range(0, len(b[-1]) - own + 1, own):
            lr = args.lr * min(1, (step + 1) / 100) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * min(1, step / args.steps))))
            opt.param_groups[0]["lr"] = float(lr)
            for q in range(s, s + own, args.micro):
                weights, *part = [z[q:q + args.micro] for z in b]
                la, lc, _, v = likelihood(model, dev, part)
                learn = -((la + lc) * torch.from_numpy(weights).to(dev)).sum() / args.batch * (not args.only_value)
                worth = model.value_loss(v, torch.from_numpy(part[-2]).to(dev)).sum() / args.batch
                (learn + args.value * worth).backward()
                sums.append(torch.stack([learn.detach(), worth.detach()]) * args.batch / args.micro)
            if many:
                grads = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).ravel() for p in params])
                dist.all_reduce(grads)
                for p, g in zip(params, grads.split([p.numel() for p in params]), strict=True):
                    p.grad = g.view_as(p)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(mean.parameters()), params, 1 - min(args.average, step / (step + 10)))
            if rank == 0 and (step % args.every == 0 or step >= args.steps):
                loss = torch.stack(sums).mean(0).tolist()
                print(json.dumps(dict(step=step, train=round(loss[0], 4), value=round(loss[1], 4), seconds=round(time.monotonic() - t0),
                                      held_out=judge(mean, dev, games, bank))), flush=True)
                sums = []
                with atomic(args.out) as f:
                    torch.save(dict(model=mean.state_dict(), config=config, successor_contract=receipt), f)
                with atomic(state) as f:
                    torch.save(dict(model=model.state_dict(), mean=mean.state_dict(), opt=opt.state_dict(), step=step,
                                    supervision=supervision), f)
            if step >= args.steps:
                return


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
