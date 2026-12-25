#!/usr/bin/env python3
"""Frozen General, whole-game play and the survival critic that prices puzzle outcomes.

RESEARCH ONLY: needs the research simulator build; no published model,
contract, observation or action changes.

  collect  frozen greedy General self-play; stores encoder readouts + game outcomes
  fit      survival critic on the frozen encoder, source games split train/val/test
  play     whole Gold games of General or another v1-contract checkpoint
  compare  paired wins gained/lost between two play outputs

The critic keeps horizons separate: next-blind clear, next-shop cash and score
margin, and a per-ante hazard whose survival product is the terminal win
probability. It learns E[outcome | public state] from every state of won AND
lost games, so no action is ever labelled good because its game was won.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, env_kwargs
from antezero_agent.models import load
from torch import nn
from torch.nn import functional as F

from barlo.eval import DEFAULTS
from barlo.models.contracts import BASELINE_CONTRACT, validate_policy_config

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/model-cache/models/barlo-general.pt"
MODEL_SHA = "11998a8b05fa8115669002e4b4f4db114fa973a4adec87a93e0cb25cde6976f3"
# Disjoint canonical seed-index blocks. Splits are whole games, never states.
SEED_BLOCKS = {"train": 60_000_000_000, "val": 61_000_000_000, "critic_test": 62_000_000_000,
               "dev": 63_000_000_000, "final": 64_000_000_000}
BLIND_SELECT, SHOP = 0, 3
ANTE, ROUND, DOLLARS = 10, 11, 12
SHARE_COL = 8203 + 3  # round_ctx.last_blind_share: ln(1 + last score) - ln(blind chips)
N_FEAT = 384 + 1 + 48


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def options():
    cfg = json.loads((ROOT / "models/barlo_general/config.json").read_text())
    return env_kwargs({**DEFAULTS, **cfg, "endless_ante": 8, "obs_hide_face_down": True})


class Frozen:
    """The unchanged General policy; also exposes the readout its critic uses."""

    def __init__(self, groups, device, path=None):
        model_sha = sha256(path or MODEL)
        if path is None and model_sha != MODEL_SHA:
            raise ValueError("unexpected base checkpoint")
        self.dev = torch.device(device)
        self.model, config = load(path or MODEL, groups, str(device))
        validate_policy_config(config)
        self.model.float().eval()
        self.cpu_rows = None
        if self.dev.type == "cpu":
            from puzzle_cpu_runtime import qualified_cpu_threshold
            self.cpu_rows = qualified_cpu_threshold(ROOT, model_sha)

    def prepare_rows(self, n):
        """Amortize compilation only after a genuinely long CPU inference run."""
        if self.cpu_rows is None:
            return
        self.cpu_rows -= n
        if self.cpu_rows <= 0:
            from puzzle_cpu_runtime import OpenVinoRows
            with torch.no_grad():
                self.rollout_rows = OpenVinoRows(self.model, torch.get_num_threads())
            self.cpu_rows = None

    @torch.no_grad()
    def act(self, obs, sel, mask, spec, hctx, amp, logp=False, features=True):
        """Actions, ordered picks, requested encoder features and action log-probs."""
        from puzzle_rollout_compute import greedy_actor
        a, pk, _, feat, lp = greedy_actor(self, obs, sel, mask, spec, hctx, amp=amp,
                                           logp=logp, features=features)
        return a, pk, feat, lp


def whole_games(todo, slots, device, results, *, amp, model=None, logp=False, record=False, features=True,
                indices=None, native_threads=None, cpu_runtime=False):
    """Greedy games of a frozen policy, yielding every batch of decisions just before it is played.

    todo: [(deck, seed)]. A batch holds game (index into todo), step, obs, mask,
    action, picks, feat, lp and script(rows), the recorded games so far. How each
    game ended is put in `results` by index.
    """
    n = min(slots, len(todo))
    env = BalatroVecEnv(n, threads=min(native_threads or 16, len(os.sched_getaffinity(0)), n), record=record, **options())
    try:
        net, core = Frozen(env.groups, device, model), env._core
        if cpu_runtime and device == "cpu":
            from puzzle_cpu_runtime import OpenVinoRows, qualified_cpu_threshold
            if qualified_cpu_threshold(ROOT, MODEL_SHA) is None:
                raise RuntimeError("qualified CPU runtime unavailable")
            net.rollout_rows = OpenVinoRows(net.model, torch.get_num_threads())
            net.cpu_rows = None
        buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
        game, step, live, seeds = np.zeros(n, int), np.zeros(n, int), np.zeros(n, np.uint8), np.zeros(n, np.uint64)
        act, picks = np.full(n, -1, np.int32), np.full((n, 5), -1, np.int32)
        last_action, reorder = np.full(n, -1, np.int32), ACTIONS.index("REORDER_JOKERS")
        queue = iter(range(len(todo)) if indices is None else indices)

        def start(free):
            live[free] = 0
            last_action[free] = -1
            fresh = np.zeros(n, np.uint8)
            for i, g in zip(free, queue):  # noqa: B905 - the queue may run out first
                game[i], step[i], seeds[i], fresh[i] = g, 0, todo[g][1], 1
                env.set_deck(int(i), todo[g][0], 8)
            live[fresh == 1] = 1
            if fresh.any():
                core.reset_active(seeds, fresh, *buf)

        start(np.arange(n))
        with torch.autocast("cuda", torch.bfloat16, enabled=amp and net.dev.type=="cuda"):
            while live.any():
                on = np.flatnonzero(live)
                obs, sel, mask, spec, hctx = (z[on] for z in buf)
                a, pk, feat, lp = net.act(obs, sel, mask, spec, hctx, amp=amp, logp=logp, features=features)
                with torch.autocast("cuda", torch.bfloat16, enabled=False):
                    yield SimpleNamespace(game=game[on], step=step[on], obs=obs, mask=mask, action=a, picks=pk, feat=feat,
                                          lp=lp, reorder_locked=(last_action[on] == reorder) & ~mask[:, reorder].astype(bool),
                                          script=lambda rows, on=on: core.recorded_scripts(on[rows].tolist()))
                act[on], picks[on] = a, pk
                info = core.step_active(act, picks, live, *buf)
                step[on] += 1
                last_action[on] = a
                if info["illegal"][on].any():
                    raise RuntimeError("illegal frozen-policy action")
                ended = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                for i in ended:
                    results[int(game[i])] = {"won": bool(info["won"][i]), "ante": int(info["ante"][i]),
                                             "steps": int(step[i]), "truncated": bool(info["truncated"][i])}
                start(ended)
    finally:
        env.close()


class Critic(nn.Module):
    """Separate heads over the frozen readout. Only `win` may choose actions."""

    def __init__(self, mean=None, std=None, width=256):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_FEAT) if mean is None else mean)
        self.register_buffer("std", torch.ones(N_FEAT) if std is None else std)
        self.body = nn.Sequential(nn.Linear(N_FEAT, width), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(width, width), nn.GELU(), nn.Dropout(0.1))
        self.hazard = nn.Linear(width, 8)   # P(lose in ante j | reached ante j), j = 1..8
        self.clear = nn.Linear(width, 1)    # beat the next blind
        self.economy = nn.Linear(width, 2)  # next-shop symlog cash, last-hand score margin

    @staticmethod
    def symlog(x):
        return x.sign() * x.abs().log1p()

    def forward(self, feat):
        x = torch.cat([feat[:, :385], self.symlog(feat[:, 385:])], 1)
        h = self.body(((x - self.mean) / self.std).clamp(-8, 8))
        return self.hazard(h), self.clear(h)[:, 0], self.economy(h)

    @staticmethod
    def future(ante):
        """(B, 8) antes still to be survived, the current one included."""
        return torch.arange(1, 9, device=ante.device)[None] >= ante.clamp(1, 8)[:, None]

    def win(self, feat):
        hz = self(feat)[0]
        return (F.logsigmoid(-hz) * self.future(feat[:, 385 + ANTE])).sum(1).exp()


def hazard_loss(hz, ante, death):
    """Survival negative log-likelihood; death is the losing ante, 9 for a win."""
    j = torch.arange(1, 9, device=hz.device)[None]
    ante = ante.clamp(1, 8)
    death = torch.maximum(death, ante)  # Hieroglyph / Petroglyph can move the ante back
    alive = (j >= ante[:, None]) & (j < death[:, None])
    dies = j == death[:, None]
    return -(F.logsigmoid(-hz) * alive + F.logsigmoid(hz) * dies).sum(1)


# ---------------------------------------------------------------- collection

def collect(args):
    base, t0 = SEED_BLOCKS[args.split] + args.offset, time.perf_counter()
    todo = [(DECKS[g % 15], base + g) for g in range(args.games)]
    last_round, rng = np.zeros(args.games, np.int64), np.random.default_rng(args.offset + 7)
    rows, results = {k: [] for k in ("feat", "game", "share", "leaf")}, {}
    for t in whole_games(todo, args.slots, args.device, results, amp=True):
        rnd = t.obs[:, ROUND].astype(np.int64)
        leaf = (t.obs[:, SHOP] == 1) & (rnd > last_round[t.game])
        last_round[t.game[leaf]] = rnd[leaf]
        k = np.flatnonzero(leaf | (((t.obs[:, SHOP] == 1) | (t.obs[:, BLIND_SELECT] == 1))
                                   & (rng.random(len(t.game)) < 0.15)))
        if len(k):
            rows["feat"].append(t.feat[torch.from_numpy(k).to(t.feat.device)].cpu())
            rows["game"].append(t.game[k])
            rows["share"].append(t.obs[k, SHARE_COL].copy())
            rows["leaf"].append(leaf[k])
    ends = [results[g] for g in range(args.games)]
    death = np.array([-1 if r["truncated"] else 9 if r["won"] else min(8, max(1, r["ante"])) for r in ends], np.int8)
    out = {k: torch.cat(v) if k == "feat" else torch.from_numpy(np.concatenate(v)) for k, v in rows.items()}
    out.update(death=torch.from_numpy(death), base=base, games=args.games, model_sha=MODEL_SHA, split=args.split)
    torch.save(out, args.out)
    print(json.dumps({"games": args.games, "wins": int((death == 9).sum()), "truncated": int((death == -1).sum()),
                      "states": len(out["game"]), "seconds": round(time.perf_counter() - t0, 1)}))


# ------------------------------------------------------------------- fitting

def targets(d):
    """Per-state targets. The next-shop ones come from the same game's next leaf state."""
    game, feat, leaf = d["game"].long(), d["feat"].float(), d["leaf"].bool()
    death = d["death"].long()[game]
    order = torch.argsort(game, stable=True)  # stored in time order within a game
    clear, econ, has = torch.zeros(len(game)), torch.zeros(len(game), 2), torch.zeros(len(game), dtype=torch.bool)
    nxt, prev_game = -1, -1
    leaf_l, game_l = leaf.tolist(), game.tolist()
    nxt_of = [-1] * len(game)
    for i in reversed(order.tolist()):
        if game_l[i] != prev_game:
            nxt, prev_game = -1, game_l[i]
        nxt_of[i] = nxt
        if leaf_l[i]:
            nxt = i
    nx = torch.tensor(nxt_of)
    has = nx >= 0
    clear[:] = (has | (death == 9)).float()
    econ[has, 0] = Critic.symlog(feat[nx[has], 385 + DOLLARS])
    econ[has, 1] = d["share"].float()[nx[has]].clamp(-10, 20)
    ok = death > 0  # truncated games have no outcome
    return {k: v[ok] for k, v in dict(feat=feat, game=game, death=death, clear=clear, econ=econ, has=has,
                                      leaf=leaf).items()}


def auc(score, label):
    """Mann-Whitney AUC, with half credit for tied prediction scores."""
    order = score.double().argsort()
    _, counts = torch.unique_consecutive(score[order].double(), return_counts=True)
    mid = counts.cumsum(0).double() - (counts.double() - 1) / 2
    r = torch.repeat_interleave(mid, counts)
    p, n = label.sum().double(), (~label).sum().double()
    return float((r[label[order]].sum() - p * (p + 1) / 2) / (p * n)) if p > 0 and n > 0 else float("nan")


@torch.no_grad()
def report(critic, d, dev):
    critic.eval()
    p = torch.cat([critic.win(f.to(dev)).cpu() for f in d["feat"].split(8192)])
    won, ante, v = d["death"] == 9, d["feat"][:, 385 + ANTE], d["feat"][:, 384]
    out = {}
    for lo, hi in ((1, 8), (1, 2), (3, 4), (5, 6), (7, 8)):
        m = d["leaf"] & (ante >= lo) & (ante <= hi)
        out[f"ante{lo}-{hi}"] = {"n": int(m.sum()), "win": round(float(won[m].float().mean()), 4),
                                 "pred": round(float(p[m].mean()), 4),
                                 "brier": round(float((p[m] - won[m].float()).square().mean()), 5),
                                 "auc": round(auc(p[m], won[m]), 4), "auc_original_critic": round(auc(v[m], won[m]), 4)}
    return out


def validate_critic_sources(parts):
    """A split tag alone is insufficient to establish independent games or encoder identity."""
    blocks = sorted(SEED_BLOCKS.values())
    spans = []
    for part in parts:
        if part.get("model_sha") != MODEL_SHA:
            raise ValueError("critic trajectories use a different encoder")
        base, games = int(part["base"]), int(part["games"])
        lower = SEED_BLOCKS[part["split"]]
        upper = next((v for v in blocks if v > lower), lower + 10**9)
        if games <= 0 or base < lower or base + games > upper:
            raise ValueError("critic trajectory seeds lie outside their declared split")
        spans.append((base, base + games))
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:], strict=False)):
        raise ValueError("critic trajectory shards contain overlapping seeds")


def fit(args):
    torch.manual_seed(args.seed)
    dev = args.device
    parts = [torch.load(p, weights_only=True) for p in args.train]
    if any(p["split"] != "train" for p in parts):
        raise ValueError("fit data must come from the train seed block")
    val, test = (torch.load(p, weights_only=True) for p in (args.val, args.test))
    if (val["split"], test["split"]) != ("val", "critic_test"):
        raise ValueError("validation/test data come from the wrong seed block")
    validate_critic_sources([*parts, val, test])
    shards = [targets(p) for p in parts]
    offs = np.cumsum([0] + [p["games"] for p in parts])
    tr = {k: torch.cat([s[k] + int(offs[i]) if k == "game" else s[k] for i, s in enumerate(shards)])
          for k in shards[0]}
    val, test = targets(val), targets(test)
    x = torch.cat([tr["feat"][:, :385], Critic.symlog(tr["feat"][:, 385:])], 1)
    critic = Critic(x.mean(0), x.std(0).clamp(min=1e-2), args.width).to(dev)
    del x
    n_state = torch.bincount(tr["game"])[tr["game"]].float()
    weight = (1 / n_state).sqrt()  # long (mostly won) games have more, correlated rows
    weight = (weight / weight.mean()).to(dev)
    tr = {k: v.to(dev) for k, v in tr.items()}
    opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=args.wd)
    n, bs = len(tr["game"]), 4096
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * math.ceil(n / bs))
    best, best_loss, hist = None, float("inf"), []
    for ep in range(args.epochs):
        critic.train()
        for j in torch.randperm(n, device=dev).split(bs):
            hz, cl, ec = critic(tr["feat"][j])
            w = weight[j]
            loss = (hazard_loss(hz, tr["feat"][j, 385 + ANTE], tr["death"][j]) * w).mean()
            loss = loss + 0.3 * (F.binary_cross_entropy_with_logits(cl, tr["clear"][j], reduction="none") * w).mean()
            h = tr["has"][j].float() * w
            loss = loss + 0.1 * (F.smooth_l1_loss(ec, tr["econ"][j], reduction="none").sum(1) * h).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            sched.step()
        critic.eval()
        with torch.no_grad():
            m = val["leaf"]
            f = val["feat"][m].to(dev)
            vl = float(hazard_loss(critic(f)[0], f[:, 385 + ANTE], val["death"][m].to(dev)).mean())
        hist.append(round(vl, 5))
        if vl < best_loss:
            best_loss, best = vl, {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    critic.load_state_dict(best)
    rep = {"val_hazard_nll": hist, "val": report(critic, val, dev), "critic_test": report(critic, test, dev)}
    torch.save({"critic": best, "width": args.width, "model_sha": MODEL_SHA, "report": rep}, args.out)
    print(json.dumps(rep, indent=1))


def load_critic(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["model_sha"] != MODEL_SHA:
        raise ValueError("critic was trained on another encoder")
    c = Critic(width=ck["width"])
    c.load_state_dict(ck["critic"])
    return c.to(dev).eval()


# ------------------------------------------------------------------ gameplay

def shared_indices(counter, size, reserve=0, enabled=None):
    """Claim complete games, not individual decisions or trajectories."""
    while True:
        with counter.get_lock():
            if counter.value >= size - reserve or (enabled is not None and not enabled.value):
                return
            i = counter.value
            counter.value += 1
        yield i


def _balanced_lane(todo, slots, device, model, counter, output, native_threads, reserve, enabled=None):
    torch.set_num_threads(4 if device == "cpu" else 1)
    torch.set_float32_matmul_precision("highest")
    local, sent = {}, set()
    decisions, last_report = 0, 0
    try:
        for batch in whole_games(todo, slots, device, local, amp=False, model=model, features=False,
                             indices=shared_indices(counter, len(todo), reserve, enabled), native_threads=native_threads,
                             cpu_runtime=device == "cpu"):
            decisions += len(batch.game)
            if decisions - last_report >= 256:
                output.put(("rate", device, (decisions, time.monotonic())))
                last_report = decisions
            if len(local) > len(sent):
                batch = {i: row for i, row in local.items() if i not in sent}
                output.put(("results", device, batch))
                sent.update(batch)
        output.put(("results", device, {i: row for i, row in local.items() if i not in sent}))
        output.put(("done", device, None))
    except Exception as exc:
        output.put(("error", device, repr(exc)))
        raise


def _qualify_candidate_cpu(model_path, result):
    """Check current checkpoint's exact FP32 decisions against GPU on real rows."""
    import torch
    from puzzle_cpu_runtime import OpenVinoRows, qualified_cpu_threshold
    from puzzle_rollout_compute import greedy_actor

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if qualified_cpu_threshold(ROOT, MODEL_SHA) is None:
        result.put({"passed": False})
        return
    probe = BalatroVecEnv(1, threads=1, **options())
    cpu = Frozen(probe.groups, "cpu", model_path)
    gpu = Frozen(probe.groups, "cuda", model_path)
    probe.close()
    cpu.rollout_rows = OpenVinoRows(cpu.model, 4)
    cpu.cpu_rows = None
    with np.load(ROOT / "artifacts/lab/cpu-runtime/balance-panel.npz") as p:
        views = tuple(p[f"arr_{i}"] for i in range(len(p.files)))

    def run(net):
        if net.dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        values = [greedy_actor(net, *(v[i:i + 64] for v in views), amp=False)[:2]
                  for i in range(0, len(views[0]), 64)]
        if net.dev.type == "cuda":
            torch.cuda.synchronize()
        return tuple(np.concatenate(z) for z in zip(*values, strict=True)), time.perf_counter() - t

    a, _ = run(gpu)
    b, _ = run(cpu)
    matched = all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    gt, ct = [], []
    for _ in range(2):
        gt.append(run(gpu)[1])
        ct.append(run(cpu)[1])
    result.put({"passed": matched, "gpu_rows_s": len(views[0]) / float(np.median(gt)),
                "cpu_rows_s": len(views[0]) / float(np.median(ct))})


def balanced_plan(args, todo):
    """Only enable a CPU lane where the measured local throughput improves."""
    import multiprocessing as mp
    import subprocess

    from puzzle_cpu_runtime import qualified_cpu_threshold

    path = ROOT / "artifacts/lab/cpu-runtime/balance.json"
    if args.device != "cuda" or not path.is_file() or qualified_cpu_threshold(ROOT, MODEL_SHA) is None:
        return None
    report = json.loads(path.read_text())
    if (len(todo) < max(report["min_games"], 2 * args.slots)
            or report["outcome_diffs"] or report["trajectory_diffs"]
            or report["full_game_seconds"]["mixed"] >= report["full_game_seconds"]["gpu"]):
        return None
    gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if gpu_name != report["gpu"]:
        return None
    gpu_rate, cpu_rate = report["gpu_mixed_rows_s"], report["cpu_mixed_rows_s"]
    model_sha = sha256(args.model or MODEL)
    if model_sha != report["model_sha"]:
        qualified = report["qualification_models"].get(model_sha)
        if qualified is None:
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            p = ctx.Process(target=_qualify_candidate_cpu, args=(args.model, q))
            p.start()
            p.join(120)
            if p.is_alive():
                p.terminate()
                p.join()
                return None
            if p.exitcode:
                return None
            try:
                qualified = q.get(timeout=2)
            except Exception:
                return None
            report["qualification_models"][model_sha] = qualified
            path.write_text(json.dumps(report, indent=2))
        if not qualified["passed"]:
            return None
        # The observed concurrency penalty is applied to new checkpoint timing.
        gpu_rate = qualified["gpu_rows_s"] * report["gpu_mixed_rows_s"] / report["gpu_solo_rows_s"]
        cpu_rate = qualified["cpu_rows_s"] * report["cpu_mixed_rows_s"] / report["cpu_solo_rows_s"]
        if gpu_rate + cpu_rate <= qualified["gpu_rows_s"]:
            return None
    return max(1, round(args.slots * cpu_rate / gpu_rate)), report


def balanced_play(todo, args, results, plan):
    """Adapt the independent CPU lane to the actual GPU-only throughput."""
    import multiprocessing as mp
    import queue

    cpu_slots, report = plan
    ctx = mp.get_context("spawn")
    counter, output = ctx.Value("i", 0), ctx.Queue()
    cpu_enabled = ctx.Value("b", True)
    gpu = ctx.Process(target=_balanced_lane, args=(todo, args.slots, "cuda", args.model, counter,
                                                  output, report["gpu_native_threads"], 0))
    cpu = ctx.Process(target=_balanced_lane, args=(todo, cpu_slots, "cpu", args.model, counter,
                                                  output, report["cpu_native_threads"], args.slots // 2, cpu_enabled))
    gpu.start()
    workers = [gpu]
    done = set()
    samples = {"cuda": [], "cpu": []}
    baseline, mixed_start, previous_check, slow_windows = None, None, 0.0, 0
    last = time.perf_counter()
    try:
        while len(done) < len(workers):
            try:
                event, dev, data = output.get(timeout=15)
            except queue.Empty:
                if gpu.exitcode not in (None, 0):
                    raise RuntimeError("GPU evaluation worker failed")
                if cpu in workers and cpu.exitcode not in (None, 0) and "cpu" not in done:
                    cpu_enabled.value = False
                    done.add("cpu")
                    print("CPU worker stopped; GPU will finish any missing games", flush=True)
                continue
            if event == "results":
                if results.keys() & data.keys():
                    raise RuntimeError("game claimed twice")
                results.update(data)
            elif event == "done":
                done.add(dev)
            elif event == "rate":
                samples[dev].append(data)
                samples[dev] = samples[dev][-16:]
                if cpu not in workers and len(samples["cuda"]) >= 3 and "cuda" not in done:
                    first, end = samples["cuda"][-3], samples["cuda"][-1]
                    observed = (end[0] - first[0]) / (end[1] - first[1])
                    # The packed FP32 GPU path now wins by itself in cooler
                    # conditions. Only start a CPU lane in the measured hot
                    # throughput regime where complete-game offload paid off.
                    ceiling = report.get("cpu_activation_max_gpu_rows_s", float("inf"))
                    if observed <= ceiling and counter.value < len(todo) - args.slots:
                        baseline = observed
                        mixed_start = time.monotonic()
                        cpu.start()
                        workers.append(cpu)
                # Compare sustained aggregate throughput, not CPU utilization.
                if (mixed_start is not None and cpu_enabled.value and "cpu" not in done
                        and "cuda" not in done and len(samples["cpu"]) >= 3):
                    recent_gpu = [z for z in samples["cuda"] if z[1] >= samples["cpu"][0][1]]
                    if len(recent_gpu) >= 3:
                        now = min(recent_gpu[-1][1], samples["cpu"][-1][1])
                        # Three fresh measurement batches from both lanes are a
                        # new observation; overlapping data is not re-counted.
                        if now - previous_check >= 6:
                            previous_check = now
                            rates = []
                            for lane in (recent_gpu[-3:], samples["cpu"][-3:]):
                                rates.append((lane[-1][0] - lane[0][0]) / (lane[-1][1] - lane[0][1]))
                            if sum(rates) < baseline:
                                slow_windows += 1
                            else:
                                slow_windows = 0
                            if slow_windows >= 2:
                                cpu_enabled.value = False
                                print(f"CPU lane draining: measured {sum(rates):.0f} vs {baseline:.0f} decisions/s",
                                      flush=True)
            elif event == "error" and dev == "cpu":
                cpu_enabled.value = False
                done.add("cpu")
                print(f"CPU lane stopped ({data}); GPU will finish any missing games", flush=True)
            else:
                raise RuntimeError(f"{dev} evaluation failed: {data}")
            if time.perf_counter() - last > 60:
                last = time.perf_counter()
                print(f"balanced games {len(results)}/{len(todo)} wins {sum(r['won'] for r in results.values())}", flush=True)
        for p in workers:
            p.join()
        missing = [i for i in range(len(todo)) if i not in results]
        if missing:
            for _ in whole_games(todo, args.slots, "cuda", results, model=args.model,
                                 features=False, amp=False, indices=missing):
                pass
        assert len(results) == len(todo)
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join()


def play(args):
    base, t0 = SEED_BLOCKS[args.split] + args.offset, time.perf_counter()
    todo = [(d, base + s) for s in range(args.episodes) for d in DECKS]
    results, last = {}, t0
    plan = balanced_plan(args, todo)
    if plan is not None:
        print(f"balanced evaluation: GPU {args.slots} slots, CPU {plan[0]} slots", flush=True)
        balanced_play(todo, args, results, plan)
    else:
        for _ in whole_games(todo, args.slots, args.device, results, amp=False, model=args.model, features=False):
            if time.perf_counter() - last > 60:
                last = time.perf_counter()
                print(f"{last - t0:.0f}s games {len(results)}/{len(todo)} "
                      f"wins {sum(r['won'] for r in results.values())}", flush=True)
    rows = [{"deck": d, "seed": s, **results[i]} for i, (d, s) in enumerate(todo)]
    out = {"protocol": "whole-games-v1", "split": args.split, "seed_base": base, "episodes_per_deck": args.episodes,
           "model_sha256": sha256(args.model or MODEL), "contract": BASELINE_CONTRACT,
           "wins": sum(r["won"] for r in rows), "games": len(rows),
           "mean_ante": round(float(np.mean([r["ante"] for r in rows])), 3),
           "seconds": round(time.perf_counter() - t0, 1), "rows": rows}
    args.out.write_text(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "contract")}))


def mcnemar(gained, lost):
    n, k = gained + lost, min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def comparison_rows(paths):
    """Prevent overwritten games or mixed model/schema shards from biasing a comparison."""
    rows, models = {}, set()
    for path in paths:
        f = json.loads(path.read_text())
        if f.get("protocol") != "whole-games-v1" or f.get("contract") != BASELINE_CONTRACT:
            raise ValueError(f"{path}: incompatible evaluation protocol or contract")
        models.add(f["model_sha256"])
        for row in f["rows"]:
            key = row["seed"], row["deck"]
            if key in rows:
                raise ValueError(f"{path}: duplicate game {key}")
            rows[key] = row
    if len(models) != 1:
        raise ValueError("evaluation shards mix different checkpoints")
    return rows


def compare(args):
    a, b = (comparison_rows(ps) for ps in (args.base, args.candidate))
    keys = sorted(set(a) & set(b))
    if not keys or set(a) != set(b) and not args.partial:
        raise ValueError("panels do not contain the same games")
    d = np.array([int(b[k]["won"]) - int(a[k]["won"]) for k in keys])
    seeds = np.array([k[0] for k in keys])
    by_seed = np.array([(d[seeds == s] - d.mean()).sum() for s in np.unique(seeds)])
    groups = len(by_seed)
    se = np.linalg.norm(by_seed) * math.sqrt(groups / (groups - 1)) / len(d) if groups > 1 else None
    g, x = int((d > 0).sum()), int((d < 0).sum())
    print(json.dumps({"games": len(d), "base_wins": sum(a[k]["won"] for k in keys),
                      "candidate_wins": sum(b[k]["won"] for k in keys), "gained": g, "lost": x,
                       "delta_pp": round(100 * d.mean(), 2), "ci95_pp": ([round(100 * (d.mean() + q * se), 2)
                                                                        for q in (-1.96, 1.96)] if se is not None else None),
                      "mcnemar_p": mcnemar(g, x),
                      "decks": {k: [int((d[[i for i, q in enumerate(keys) if q[1] == k]] == s).sum())
                                    for s in (1, -1)] for k in DECKS}}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--split", choices=("train", "val", "critic_test"), required=True)
    c.add_argument("--games", type=int, required=True)
    c.add_argument("--offset", type=int, default=0)
    c.add_argument("--slots", type=int, default=512)
    c.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", type=Path, nargs="+", required=True)
    f.add_argument("--val", type=Path, required=True)
    f.add_argument("--test", type=Path, required=True)
    f.add_argument("--epochs", type=int, default=12)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--wd", type=float, default=0.05)
    f.add_argument("--width", type=int, default=256)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("play")
    g.add_argument("--split", choices=("dev", "final"), default="dev")
    g.add_argument("--model", type=Path, help="another v1-contract checkpoint")
    g.add_argument("--episodes", type=int, required=True, help="games per deck")
    g.add_argument("--offset", type=int, default=0)
    g.add_argument("--slots", type=int, default=96)
    g.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("compare")
    q.add_argument("--base", type=Path, nargs="+", required=True)
    q.add_argument("--candidate", type=Path, nargs="+", required=True)
    q.add_argument("--partial", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    {"collect": collect, "fit": fit, "play": play, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
