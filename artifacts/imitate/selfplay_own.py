"""Own-data curriculum PPO, with terminal-win supervision; research only.

Uses the user-authorized locally trained starting checkpoint and exclusively local
own-policy self-play / replay-verified own starts thereafter. No external BC.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.algorithms.optim import build_optimizer
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import Buffers, choose, forward, load_policy, on_device
from imitate import cool, gpu
from label_journal import CLEAN_NATIVE, require_clean_native, sha
from own_curriculum import CLEAN_ACTOR, OwnCurriculum
from puzzle_rollout_compute import action_logp
from selfplay import spec_rows
from torch import nn


def add_win_head(m, path):
    m.terminal_win = nn.Sequential(nn.Linear(m.d, 128), nn.GELU(), nn.Linear(128, 1))
    nn.init.zeros_(m.terminal_win[-1].weight)
    nn.init.zeros_(m.terminal_win[-1].bias)
    if path is not None:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if "terminal_head" in ck:
            m.terminal_win.load_state_dict(ck["terminal_head"])
    return m


def forward_dual(m, x, obs, c):
    captured = []
    handle = m.v.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        o = forward(m, x, obs, c, amp=False)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("expected exactly one shared value readout")
    ro = captured[0].float()
    return o, m.terminal_win(ro).squeeze(-1), ro


def terminal_advantages(values, won_reward, end):
    """Undiscounted terminal-return contrast within the current rollout.

    Across a continuing episode the calibrated win probability telescopes to
    the last prediction; a true terminal contributes its actual win label.
    Never leak the next episode's reset value across a termination boundary.
    Timeout segments remain excluded by the caller's validity mask.
    """
    out = np.empty_like(won_reward)
    tail = np.zeros(values.shape[1], np.float32)
    for t in reversed(range(len(won_reward))):
        cont = ~end[t]
        tail = won_reward[t] + cont * (values[t + 1] + tail) - values[t]
        out[t] = tail
    return out


PPO_METHOD = "terminal-PPO-v2"
TERMINAL_REPLAY_ROWS = 8


def terminal_replay_receipt(lanes):
    return dict(
        rows_per_episode=TERMINAL_REPLAY_ROWS,
        episodes_per_rollout=int(lanes),
        sampling="uniform-reservoir",
        target="true-terminal-current-encoder-head-only",
    )


class TerminalReplay:
    """Bounded uniform input rows per episode; never cache stale encoder features."""

    def __init__(self, lanes, seed, limit=TERMINAL_REPLAY_ROWS):
        if lanes < 1 or limit < 1:
            raise ValueError("positive replay capacity required")
        self.rng = np.random.default_rng(seed ^ 0x7E21)
        self.limit, self.lanes = limit, lanes
        self.pending = [[] for _ in range(lanes)]
        self.seen = np.zeros(lanes, np.int64)
        self.generation = 0
        self.begin()

    def begin(self):
        self.generation += 1
        self.completed = []
        self.completed_count = 0

    def observe(self, inputs):
        self.seen += 1
        for i, count in enumerate(self.seen):
            at = int(count - 1) if count <= self.limit else int(self.rng.integers(count))
            if at < self.limit:
                row = (self.generation, tuple(q[i].copy() for q in inputs))
                if at == len(self.pending[i]):
                    self.pending[i].append(row)
                else:
                    self.pending[i][at] = row

    def finish(self, lane, won):
        rows = self.pending[lane]
        self.pending[lane] = []
        self.seen[lane] = 0
        if won is None or not rows:  # no terminal outcome on timeout
            return
        self.completed_count += 1
        # Bound completed episode storage too; usual rollouts keep them all.
        at = (
            self.completed_count - 1
            if self.completed_count <= self.lanes
            else int(self.rng.integers(self.completed_count))
        )
        if at < self.lanes:
            item = ([row for _, row in rows], bool(won), sum(g < self.generation for g, _ in rows))
            if at == len(self.completed):
                self.completed.append(item)
            else:
                self.completed[at] = item


def replay_terminal_head(m, dev, complete, opt, rng, micro):
    """Re-encode actual public inputs, then update only terminal-head parameters."""
    if not complete:
        return 0
    rows, labels, weights = [], [], []
    for episode, won, _ in complete:
        rows.extend(episode)
        labels.extend([float(won)] * len(episode))
        weights.extend([1 / len(episode)] * len(episode))
    y, w = np.asarray(labels, np.float32), np.asarray(weights, np.float32)
    opt.zero_grad()
    for j in np.array_split(rng.permutation(len(rows)), max(1, (len(rows) + micro - 1) // micro)):
        inp = [np.stack([rows[i][k] for i in j]) for k in range(len(rows[0]))]
        with torch.no_grad():
            c = on_device(dev, inp[4:], inp[3])
            x = torch.from_numpy(inp[0]).to(dev)
            _, _, ro = forward_dual(m, x, inp[0], c)
        logit = m.terminal_win(ro.detach()).squeeze(-1)
        yy, ww = torch.from_numpy(y[j]).to(dev), torch.from_numpy(w[j]).to(dev)
        loss = (nn.functional.binary_cross_entropy_with_logits(logit, yy, reduction="none") * ww).sum() / len(complete)
        (0.25 * loss).backward()
    if any(p.grad is not None for name, p in m.named_parameters() if not name.startswith("terminal_win.")):
        raise RuntimeError("terminal replay unexpectedly differentiated the actor")
    nn.utils.clip_grad_norm_(m.terminal_win.parameters(), 0.5)
    opt.step()
    opt.zero_grad()
    return len(rows)


class Arena:
    def __init__(self, n, steps, seed, start_frac, threads=6, focus_deck=None, clean_source=None, seed_range=None):
        self.n, self.T = n, steps
        self.next = 70_000_000_000 + seed * 100_000_000
        self.clean = clean_source is not None
        self.seed_end = None
        if self.clean:
            self.next, self.seed_end = seed_range
            self.curriculum = OwnCurriculum(seed, start_frac, focus_deck, clean_source)
        else:
            self.curriculum = OwnCurriculum(seed, start_frac, focus_deck)
        self.env = env = BalatroVecEnv(n, threads=threads, **mh.options())
        self.core, self.seen = env._core, Buffers(env._core, n)
        self.buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
        self.all = np.ones(n, np.uint8)
        self.deck = np.zeros(n, np.int32)
        self.start_ante = np.zeros(n, np.int32)
        self.replay = TerminalReplay(n, seed)
        self.done = []
        self.start(np.arange(n))
        keep = [np.concatenate(self.buf[:2], 1), *self.buf[2:], *self.seen.all]
        self.store = [np.zeros((steps, *z.shape), z.dtype) for z in keep]

    def start(self, free):
        if not len(free):
            return
        fresh, seeds = np.zeros(self.n, np.uint8), np.zeros(self.n, np.uint64)
        fresh[free] = 1
        for i in free:
            d, a = self.curriculum.choose(self.env, int(i))
            self.deck[i], self.start_ante[i] = d, a
        if self.seed_end is not None and self.next + len(free) > self.seed_end:
            raise RuntimeError("reserved clean self-play seed range exhausted")
        seeds[free] = np.arange(self.next, self.next + len(free))
        self.next += len(free)
        self.core.reset_active(seeds, fresh, *self.buf)

    def now(self):
        comp = self.seen.rows(self.all, slice(None))
        return [np.concatenate(self.buf[:2], 1), *self.buf[2:], *comp]

    @torch.no_grad()
    def play(self, m, dev):
        T, n = self.T, self.n
        act = np.zeros((T, n), np.int32)
        picks = np.zeros((T, n, 5), np.int32)
        lp, rew = (np.zeros((T, n), np.float32) for _ in range(2))
        end, term, trunc = (np.zeros((T, n), bool) for _ in range(3))
        val, win_val = (np.zeros((T + 1, n), np.float32) for _ in range(2))
        won_reward, win_target = (np.zeros((T, n), np.float32) for _ in range(2))
        known = np.zeros((T, n), bool)
        valid_adv = np.ones((T, n), bool)
        starts = np.zeros(n, int)
        self.replay.begin()
        m.eval()
        for t in range(T + 1):
            z = self.now()

            def to(q):
                return torch.from_numpy(q).to(dev)

            c = on_device(dev, z[4:], z[3])
            o, w, _ = forward_dual(m, to(z[0]), z[0], c)
            val[t] = m.value(o[1]).cpu().numpy()
            win_val[t] = w.sigmoid().cpu().numpy()
            if t == T:
                break
            for s, q in zip(self.store, z):
                s[t] = q
            self.replay.observe(z)
            la = action_logp(m, o[0], o[3].float(), to(z[1]).bool())
            a = (la - torch.empty_like(la).exponential_().log()).argmax(1)
            logp = la.gather(1, a[:, None])[:, 0]
            r, vi, lo, hi, el = spec_rows(m, a, to(z[2]))
            pk = torch.full((n, 5), -1, dtype=torch.long, device=dev)
            if len(r):
                pk[r], extra = choose(
                    [m], [1.0], [o], c, r, a[r], vi[r], lo[r], hi[r], el[r], to(z[3]).long()[r], z[3], sample=True
                )
                logp = logp.index_add(0, r, extra)
            act[t], picks[t], lp[t] = a.cpu().numpy(), pk.cpu().numpy(), logp.cpu().numpy()
            info = self.core.step_active(act[t], picks[t], self.all, *self.buf)
            if info["illegal"].any():
                raise RuntimeError("illegal native action")
            term[t], trunc[t] = info["terminated"], info["truncated"]
            end[t] = term[t] | trunc[t]
            rew[t] = info["reward"]
            over = np.flatnonzero(end[t])
            for i in over:
                won = bool(info["won"][i])
                if term[t, i]:
                    win_target[starts[i] : t + 1, i] = won
                    known[starts[i] : t + 1, i] = True
                    won_reward[t, i] = won
                else:
                    # No value of the native final timeout observation is available.
                    # Never bootstrap a timeout from the next reset, or supervise it as a loss.
                    valid_adv[starts[i] : t + 1, i] = False
                self.replay.finish(i, won if term[t, i] else None)
                self.curriculum.outcome(self.deck[i], self.start_ante[i], int(info["ante"][i]), won, term[t, i])
                self.done.append(
                    (
                        won,
                        min(8, int(info["ante"][i])),
                        int(self.deck[i]),
                        int(self.start_ante[i]),
                        bool(term[t, i]),
                        bool(trunc[t, i]),
                    )
                )
                starts[i] = t + 1
            self.start(over)
        adv = np.zeros((T, n), np.float32)
        g = np.zeros(n, np.float32)
        for t in reversed(range(T)):
            cont = ~end[t]
            g = rew[t] + val[t + 1] * cont - val[t] + 0.95 * cont * g
            adv[t] = g
        wa = terminal_advantages(win_val, won_reward, end)
        true_labels = int(known.sum())
        if self.clean:
            # Terminal targets for completed segments, target-policy bootstrap only for continuing segments.
            win_target = np.clip(wa + win_val[:-1], 0, 1)
            known = valid_adv.copy()

        # The shaped critic also excludes current-rollout timeout segments from the update.
        def flat(q):
            return q.reshape(T * n, *q.shape[2:])

        return (
            [flat(s) for s in self.store],
            [flat(q) for q in (act, picks, lp, adv, adv + val[:-1], val[:-1], wa, win_target, known, valid_adv)],
            self.replay.completed,
            dict(
                terminal_labels=true_labels,
                bootstrap_labels=int(known.sum()) - true_labels,
                completed_replay_available=self.replay.completed_count,
            ),
        )


def evaluate(m, dev, inp, act, picks):
    def to(q):
        return torch.from_numpy(np.ascontiguousarray(q)).to(dev, non_blocking=True)

    c = on_device(dev, inp[4:], inp[3])
    o, w, _ = forward_dual(m, to(inp[0]), inp[0], c)
    a, pk = to(act).long(), to(picks).long()
    la = action_logp(m, o[0], o[3].float(), to(inp[1]).bool())
    lp, ent = la.gather(1, a[:, None])[:, 0], -(la.exp() * la.clamp(min=-1e4)).sum(1)
    r, vi, lo, hi, el = spec_rows(m, a, to(inp[2]))
    if len(r):
        x, e = choose(
            [m], [1.0], [o], c, r, a[r], vi[r], lo[r], hi[r], el[r], to(inp[3]).long()[r], inp[3], order=pk[r]
        )
        lp, ent = lp.index_add(0, r, x), ent.index_add(0, r, e)
    return lp, ent, o[1].float(), w


def checkpoint(path, m, config, update, args):
    # Keep the research extra terminal head separate from policy state so the existing
    # computed evaluator consumes exactly the checkpoint's declared policy tensors.
    model = {k: v.detach().cpu() for k, v in m.state_dict().items() if not k.startswith("terminal_win.")}
    head = {k: v.detach().cpu() for k, v in m.terminal_win.state_dict().items()}
    output = Path(path)
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(
        dict(
            model=model,
            config=config,
            terminal_head=head,
            update=update,
            args=vars(args),
            provenance=getattr(args, "clean_provenance", "own simulator self-play and own replay starts only"),
        ),
        tmp,
    )
    tmp.replace(output)


def clean_preflight(args):
    import antezero_sim
    from own_curriculum import CLEAN_VALUE_SPLIT, CLEAN_VALUE_VERSION, clean_games, clean_plan_exclusions
    from paired_fp32_eval import CLEAN_PPO_RANGE, all_clean_reserved_seeds, clean_seed_guard, native_headers

    wheel = next(Path(antezero_sim.__file__).parent.glob("*.so"))
    source = Path(args.clean_source)
    manifest = source.with_suffix("").with_suffix(".manifest.json")
    require_clean_native(sha(wheel))
    if sha(args.start) != CLEAN_ACTOR or sha(wheel) != CLEAN_NATIVE:
        raise ValueError("clean self-play requires exact own b25 actor and corrected wheel")
    # Fully consume the validated generator before any training or reservations.
    count = sum(1 for _ in clean_games(source))
    excluded, plan_hashes = clean_plan_exclusions(source)
    ck = torch.load(args.critic, map_location="cpu", weights_only=True)
    calibration = ck.get("terminal_calibration", {})
    expected = dict(
        model=CLEAN_ACTOR,
        native=CLEAN_NATIVE,
        source=sha(source),
        source_manifest=sha(manifest),
        precision="FP32",
        version=CLEAN_VALUE_VERSION,
        terminal_plan_sha=plan_hashes,
    )
    if (
        not calibration.get("qualified")
        or "terminal_head" not in ck
        or any(calibration.get("provenance", {}).get(k) != v for k, v in expected.items())
        or calibration.get("target") != "behavior-policy recorded terminal wins, not stochastic on-policy value"
    ):
        raise ValueError("unqualified clean terminal calibration")
    start, end = args.seed_base, args.seed_base + args.seed_count
    out = Path(args.out)
    receipt = out.with_suffix(".clean.json")
    if out.exists() or receipt.exists() or out.parent.resolve() != Path("artifacts/imitate").resolve():
        raise ValueError("clean self-play output must be new in existing artifacts/imitate")
    reserved = set()
    for path in out.parent.glob("*.clean.json"):
        prior = json.loads(path.read_text())
        reserved.update(range(*prior["seed_range"]))
    if reserved.intersection(range(start, end)):
        raise ValueError("clean self-play range overlaps prior reservation")
    if (start, end) != CLEAN_PPO_RANGE:
        raise ValueError("clean PPO requires its predeclared independent generation seed range")
    requested = set(range(start, end))
    headers = clean_seed_guard(requested, extra_reserved=all_clean_reserved_seeds() - requested)
    if set(headers.values()).intersection(native_headers(reserved).values()):
        raise ValueError("clean self-play lineage overlaps prior reservation")
    provenance = dict(
        expected,
        critic=sha(args.critic),
        source_games=count,
        source_games_excluded=len(excluded),
        seed_range=[start, end],
        precision="FP32",
        method=PPO_METHOD,
        terminal_replay=terminal_replay_receipt(args.lanes),
        train_source_split=CLEAN_VALUE_SPLIT,
        source_path=source.name,
        torch=str(torch.__version__),
    )
    with receipt.open("x") as f:
        json.dump(provenance, f, sort_keys=True)
    return provenance, (start, end)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="artifacts/imitate/b_25_last.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--updates", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lanes", type=int, default=256)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--micro", type=int, default=256)
    p.add_argument("--start-frac", type=float, default=0.35)
    p.add_argument("--terminal-mix", type=float, default=0.2)
    p.add_argument("--warm", type=int, default=1)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--focus-deck", choices=DECKS, default=None)
    p.add_argument("--head-only", action="store_true")
    p.add_argument("--clean-source")
    p.add_argument("--critic", help="qualified clean behavior-policy terminal calibration")
    p.add_argument("--seed-base", type=int)
    p.add_argument("--seed-count", type=int, default=8192)
    args = p.parse_args()
    clean = args.clean_source is not None
    if not clean:
        raise ValueError(
            "self-play training requires --clean-source and a qualified --critic; historical recipes are excluded"
        )
    if not args.critic or args.seed_base is None or args.seed_base < 80_100_000_000 or args.seed_count <= 0:
        raise ValueError("clean self-play needs a new, explicit reserved seed range and critic")
    if args.focus_deck is not None or not 0 <= args.start_frac <= 0.5:
        raise ValueError("clean self-play retains all decks and at least half fresh full games")
    args.terminal_mix = 1.0
    args.clean_provenance, seeds = clean_preflight(args)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cool()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    arena = Arena(
        args.lanes,
        args.steps,
        args.seed,
        args.start_frac,
        focus_deck=args.focus_deck,
        clean_source=args.clean_source,
        seed_range=seeds,
    )
    m, config = load_policy(args.start, arena.env.groups)
    m = add_win_head(m, args.critic)
    m.eval_fp32 = True
    if not m.v_bins:
        raise ValueError("binned shaped critic required")
    rng = np.random.default_rng(args.seed)
    opt = None
    lr = args.lr
    print(json.dumps(dict(args=vars(args), curriculum=arena.curriculum.info())), flush=True)
    policy_heads = (
        "glob_head.",
        "verb_head.",
        "sel_q.",
        "sel_k.",
        "sel_cond.",
        "sel_verb.",
        "sel_stop",
        "sel_he",
        "hand_emb.",
        "jmove_gate.",
        "computed.pick.",
    )

    def set_trainable(policy):
        for name, q in m.named_parameters():
            critic = name.startswith("terminal_win.")
            q.requires_grad_(critic or (policy and (not args.head_only or name.startswith(policy_heads))))

    set_trainable(True)
    print(json.dumps(dict(trainable_parameters=sum(q.numel() for q in m.parameters() if q.requires_grad))), flush=True)
    for u in range(1, args.updates + 1):
        with gpu():
            t0 = time.perf_counter()
            m.to(dev)
            if opt is None:
                opt, _ = build_optimizer(
                    m, SimpleNamespace(embed_adam=True, fast_opt=True, optimizer="muon", muon_wd=0.05, lr=args.lr), dev
                )
            inp, (act, picks, old, adv, ret, val, wa, target, known, valid), complete, replay_stats = arena.play(m, dev)
            t1 = time.perf_counter()
            # Exact FP32 behavior vs learner logp parity before any parameter update.
            ratio_error = 0.0
            with torch.no_grad():
                for ck in np.array_split(
                    np.flatnonzero(valid), max(1, (int(valid.sum()) + args.micro - 1) // args.micro)
                ):
                    if len(ck):
                        lp, _, _, _ = evaluate(m, dev, [z[ck] for z in inp], act[ck], picks[ck])
                        err = float((lp - torch.from_numpy(old[ck]).to(dev)).abs().max())
                        if not np.isfinite(err) or err > 2e-5:
                            raise RuntimeError(f"clean PPO logp parity failed: {err}")
                        ratio_error = max(ratio_error, err)
            m.eval()  # gradients enabled; identical dropout behavior to collection
            set_trainable(u > args.warm)
            for g in opt.param_groups:
                g["lr"] = lr
            order = rng.permutation(np.flatnonzero(valid))
            logs = []
            for s in range(0, len(order), args.batch):
                j = order[s : s + args.batch]
                nb = len(j)
                if nb < 2:
                    continue
                ta = (wa[j] - wa[j].mean()) / (wa[j].std() + 1e-8)
                ad = ta  # pure terminal win advantage; no historical shaped value signal
                acc = torch.zeros(5, device=dev)
                n_known = int(known[j].sum())
                for q in range(0, nb, args.micro):
                    i = j[q : q + args.micro]
                    A = torch.from_numpy(ad[q : q + args.micro]).to(dev)
                    lp, ent, vo, w = evaluate(m, dev, [z[i] for z in inp], act[i], picks[i])
                    d = lp - torch.from_numpy(old[i]).to(dev)
                    ratio = d.exp()
                    pg = torch.max(-A * ratio, -A * ratio.clamp(0.8, 1.2)).sum() / nb
                    vl = w.sum() * 0  # old shaped critic is not a clean target
                    mask = torch.from_numpy(known[i]).to(dev)
                    if mask.any():
                        y = torch.from_numpy(target[i]).to(dev)
                        wl = nn.functional.binary_cross_entropy_with_logits(w[mask], y[mask], reduction="sum") / max(
                            1, n_known
                        )
                    else:
                        wl = w.sum() * 0
                    loss = wl + (pg - 0.01 * ent.sum() / nb) * float(u > args.warm)
                    loss.backward()
                    acc += torch.stack(
                        [
                            pg.detach(),
                            vl.detach(),
                            wl.detach(),
                            (ratio - 1 - d).detach().sum() / nb,
                            ((ratio - 1).abs() > 0.2).sum() / nb,
                        ]
                    )
                nn.utils.clip_grad_norm_(m.parameters(), 0.5)
                opt.step()
                opt.zero_grad()
                logs.append(acc)
            replayed = replay_terminal_head(m, dev, complete, opt, rng, args.micro)
            pg, vl, wl, kl, clip = torch.stack(logs).mean(0).tolist() if logs else (0.0,) * 5
            # Adaptive small KL correction; no policy changes during warmup.
            if u > args.warm:
                lr *= 0.97 if kl > 0.0015 else 1.03 if kl < 0.0009 else 1.0
                lr = min(args.lr * 2, max(args.lr * 0.25, lr))
            recent = arena.done[-1000:]
            fresh = [x for x in recent if x[3] == 0 and x[4]]
            all_term = [x for x in recent if x[4]]
            torch.cuda.empty_cache()
        arena.curriculum.refresh()
        print(
            json.dumps(
                dict(
                    update=u,
                    games=len(arena.done),
                    fresh_games=len(fresh),
                    fresh_win_pct=100 * np.mean([x[0] for x in fresh]) if fresh else None,
                    all_terminal_win_pct=100 * np.mean([x[0] for x in all_term]) if all_term else None,
                    fresh_ante=float(np.mean([x[1] for x in fresh])) if fresh else None,
                    **replay_stats,
                    completed_replay=len(complete),
                    replayed_terminal_rows=replayed,
                    replayed_prior_rows=sum(prior for _, _, prior in complete),
                    censored_rows=int((~valid).sum()),
                    ratio_error=ratio_error,
                    kl=kl,
                    clip=clip,
                    shaped_loss=vl,
                    win_loss=wl,
                    play_s=t1 - t0,
                    learn_s=time.perf_counter() - t1,
                    lr=lr,
                    cuda_peak_mb=torch.cuda.max_memory_allocated() // 2**20,
                )
            ),
            flush=True,
        )
        if u % args.every == 0 or u == args.updates:
            checkpoint(args.out, m, config, u, args)
        time.sleep(1)


if __name__ == "__main__":
    main()
