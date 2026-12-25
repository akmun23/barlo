#!/usr/bin/env python3
"""Teach the policy from graded puzzles and score it on puzzles from unseen seeds.

RESEARCH ONLY: works on the labels of scripts/puzzle_lab.py and never publishes.

  prepare  graded positions -> exact model inputs plus every graded action
  fit      moves probability between graded actions by how much better or worse
           they turned out, and holds the rest of the policy at General
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import puzzle_gpu_backend as pb
import puzzle_lab as pl
import puzzle_train_compute as pc
import torch
from antezero_agent.env import ACTIONS, StartPool
from antezero_agent.models import hand_select as hs
from puzzle_extras import Extras, Seen
from puzzle_gpu_backend import packed_forward, token_lengths
from puzzle_rollout_compute import action_logp, greedy_picks
from puzzle_snapshots import root_keys
from puzzle_teacher_cache import get_or_compute, signature
from puzzle_train_compute import pick_logprob
from torch import nn
from torch.nn import functional as F

ILLEGAL = -1e8  # log-probability of a sequence that the legal choices do not allow
WIDTH, FAMILIES = 13, ("blind", "discard", "pack", "play", "shop", "use")


class Within:
    """Makes the picker take given cards while recording what was really allowed at every step.

    order: (B, 5) card slots, -1 after the last. They are taken in exactly this order, except in
    the rows marked free, where the model takes the same cards in the order it likes best.
    """

    def __init__(self, base, order, free, lo, hi, elig):
        self.base, self.order, self.free, self.lo, self.hi, self.elig = base, order, free, lo, hi, elig
        self.set = (F.one_hot(order.clamp(min=0), hs.MAX_HAND).bool() & (order >= 0)[..., None]).any(1)
        self.active, self.seen = torch.ones_like(lo, dtype=torch.bool), []

    def card_stop(self, chosen):
        n = chosen.sum(1)
        eligible = ((self.elig[:, None] >> torch.arange(hs.MAX_HAND, device=chosen.device)) & 1).bool() & ~chosen
        card = eligible & (n < self.hi)[:, None]
        stop = n >= self.lo
        if self.base is not None:
            base_card, base_stop = self.base.card_stop(chosen)
            card = torch.where(self.base.active[:, None], base_card, card)
            stop = torch.where(self.base.active, base_stop, stop)
        stop = stop | ~card.any(1)
        due = self.order[:, len(self.seen)]
        self.seen.append(hs.pack_allow(torch.cat([card, stop[:, None]], 1)))
        exact = F.one_hot(due.clamp(min=0), hs.MAX_HAND).bool() & (due >= 0)[:, None]
        return (torch.where(self.free[:, None], self.set & ~chosen, exact),
                torch.where(self.free, (self.set == chosen).all(1), due < 0))


@torch.no_grad()
def encode_pick_views(net, views, host=None):
    """Encode each root once, independently of how many candidates use it."""
    if host is None:
        host = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in views]))
    out = packed_forward(net.model, host.to(net.dev), token_lengths(net.model, host))
    return out[2].float(), out[3].float(), out[4], out[5].float()


@torch.no_grad()
def order_picks(net, views, jobs, encoded, free):
    """Picks, selection rules, legal choices per step and log-probability of each (view, action, cards) job.

    The cards keep their order, except where free. An illegal sequence scores below ILLEGAL.
    Only materialize pointer computation for actions that actually pick cards.
    """
    m = net.model
    act = torch.tensor([a for _, a, _ in jobs])
    idx = np.array([v for v, _, _ in jobs])
    if not hasattr(net, "_pick_route_cpu"):
        net._pick_route_cpu = (m.sel_vmap.cpu(), m.sel_ht.cpu(), m.sel_he.cpu())
    verb_map, hand_types, hand_eval = net._pick_route_cpu
    vi = verb_map[act]
    spec = torch.from_numpy(np.stack([views[v][3] for v in idx])).long()
    lo, hi, el = spec[torch.arange(len(jobs)), vi.clamp(min=0)].unbind(1)
    hi = torch.where(vi >= 0, hi, -1)
    active = (vi >= 0) & (hi >= 0)
    if any(len(c) and not on for (_, _, c), on in zip(jobs, active.tolist(), strict=True)):
        raise ValueError("a graded action has cards that its verb cannot take")
    free = torch.tensor(free, dtype=torch.bool)
    declared = active & (hand_types[vi.clamp(min=0)] >= 0)
    # Inactive policy rows emit no picks, and their recorded mask allows only STOP.
    picks = torch.full((len(jobs), 5), -1, dtype=torch.long)
    pm = torch.full((len(jobs), 5), 1 << hs.MAX_HAND, dtype=torch.int32)
    scores = torch.zeros(len(jobs))
    sp = torch.stack((vi, lo, hi, el), 1)
    for mask, use_declared in ((active & ~declared, False), (declared, True)):
        rows = torch.where(mask)[0]
        if len(rows):
            he_rows = (hand_eval[vi[rows]]).nonzero(as_tuple=True)[0]
            p, masks, lp = _active_order_picks(net, views, [jobs[i] for i in rows.tolist()], encoded,
                                               use_declared, sp[rows], he_rows, free[rows])
            picks[rows], pm[rows], scores[rows] = p.long(), masks, lp
    return picks, sp, pm, scores


@torch.no_grad()
def _active_order_picks(net, views, jobs, encoded, use_declared, sp, he_rows, free):
    m, dev = net.model, net.dev
    indices = torch.tensor([v for v, _, _ in jobs], device=dev)
    hand, readout, info, joker = encoded
    hand, readout, joker = hand[indices], readout[indices], joker[indices]
    info = tuple(z[indices] for z in info)
    order = torch.tensor([[*c, *[-1] * (5 - len(c))] for _, _, c in jobs], device=dev)
    vi, lo, hi, el = sp.to(dev).unbind(1)
    if use_declared:
        hctx = np.ascontiguousarray(np.stack([views[v][4] for v, _, _ in jobs]))
        tgt = m.sel_ht[vi]
        base = hs.HandMasker(torch.from_numpy(hctx).long().to(dev), tgt, boss=True, ctx_host=hctx)
    else:
        base = None
    masker = Within(base, order, free.to(dev), lo, hi, el)
    he_rows = he_rows.to(dev)
    all_rows = torch.arange(len(jobs), device=dev)
    picks = greedy_picks(m, hand, readout, vi, lo, hi, el, info, joker,
                         he_rows, all_rows, masker)
    pm = torch.stack(masker.seen, 1)
    lp = pick_logprob(m, hand, readout, vi, hi, picks.long(), info, pm, joker)
    return picks.cpu(), pm.cpu(), lp.cpu()


def forced_cards(view):
    """Hand slots that a boss forces into every play; they come first and are never listed in the picks."""
    return tuple(i for i in range(hs.MAX_HAND) if view[4][i] >> 9 & 1)


def declared_play_actions(pool, points, part, views):
    """Classify non-incumbent PLAY alternatives by one exact native snapshot per root."""
    requests, columns = [], []
    for v, record in enumerate(part):
        cols = [c for c, a in enumerate(record["actions"][:WIDTH]) if c and a["action"] == "PLAY"]
        if cols:
            requests.append((points[v], [pl.mask_of({*forced_cards(views[v]), *record["actions"][c]["picks"]}) for c in cols]))
            columns.append((v, cols))
    result = {}
    if not requests:
        return result
    for (v, cols), names in zip(columns, pool.exact_play_names(requests), strict=True):
        legal = views[v][2]
        for c, name in zip(cols, names, strict=True):
            key = "PLAY_" + (name or "").upper().replace(" ", "_")
            result[v, c] = ACTIONS.index(key) if key in ACTIONS and legal[ACTIONS.index(key)] else pl.PLAY
    return result


def graded_picks(lab, jobs, encoded):
    """Preserve the exact graded sequence, except for order-independent discards.

    Immediate score equality on a few worlds does not establish equivalence:
    stochastic scoring and later game state can differ on other worlds.
    """
    free = [act == pl.DISCARD for _, act, _ in jobs]
    got, todo = None, list(range(len(jobs)))
    while todo:
        parts = [todo[q:q + 512] for q in range(0, len(todo), 512)]
        new = [torch.cat(z) for z in zip(*(order_picks(lab.net, lab.view, [jobs[j] for j in q], encoded,
                                                       [free[j] for j in q]) for q in parts), strict=True)]
        if got is None:
            got = new
        else:
            for old, z in zip(got, new, strict=True):
                old[todo] = z
        again = []
        for j in todo:
            v, act, cards = jobs[j]
            if got[3][j] < ILLEGAL and act != pl.PLAY and ACTIONS[act].startswith("PLAY"):
                jobs[j] = (v, pl.PLAY, cards)
                again.append(j)
        todo = again
    return got


def prepare(args):
    rows = [r for p in args.graded for r in pl.load_positions(p)]
    lab, store, illegal, repeated = pl.Lab(args.critic, device=args.device), [], 0, 0
    for s in range(0, len(rows), 256):
        part = rows[s:s + 256]
        lab.pool, lab.points, lab.view = StartPool(), [], []
        lab.add(part)
        jobs, meta = [], []
        declared = declared_play_actions(lab.pool._p, lab.points, part, lab.view)
        for v, r in enumerate(part):
            for c, a in enumerate(r["actions"][:WIDTH]):
                act = ACTIONS.index(a["action"])
                act = declared.get((v, c), act)
                jobs.append((v, act, a["picks"]))
                meta.append((v, c))
        host = torch.from_numpy(np.stack([np.concatenate(v[:2]) for v in lab.view]))
        encoded = encode_pick_views(lab.net, lab.view, host)
        got = graded_picks(lab, jobs, encoded)
        n = len(part)
        d = {**pc.compact_observations(host),
             "mask": torch.from_numpy(np.stack([v[2] for v in lab.view]).astype(bool)),
             "act": torch.full((n, WIDTH), -1), "picks": torch.full((n, WIDTH, 5), -1), "sp": torch.full((n, WIDTH, 4), -1),
             "pm": torch.zeros(n, WIDTH, 5, dtype=torch.long), "gain": torch.zeros(n, WIDTH), "se": torch.zeros(n, WIDTH),
             "value": torch.zeros(n, WIDTH), "test": torch.full((n, WIDTH), float("nan"))}
        for j, (v, c) in enumerate(meta):
            a = part[v]["actions"][c]
            if got[3][j] < ILLEGAL or not d["mask"][v, jobs[j][1]]:
                illegal += 1
                continue
            if ((d["act"][v, :c] == jobs[j][1]) & (d["picks"][v, :c] == got[0][j]).all(1)).any():
                repeated += 1  # the same move in another harmless order
                continue
            d["act"][v, c], d["picks"][v, c], d["sp"][v, c], d["pm"][v, c] = jobs[j][1], got[0][j], got[1][j], got[2][j]
            d["gain"][v, c], d["se"][v, c], d["value"][v, c] = a["gain"], a["se"], a["value"]
            if "test" in a:
                d["test"][v, c] = a["test"][0]
        d["root_id"] = torch.from_numpy(root_keys(part))
        d["seed"] = torch.tensor([r["seed"] for r in part])
        d["game"] = torch.tensor([r["game"] for r in part])
        d["ante"] = torch.tensor([r["ante"] for r in part])
        d["family"] = torch.tensor([FAMILIES.index(r["family"]) for r in part])
        d["edited"] = torch.tensor(["edit" in r for r in part])
        store.append(d)
    out = pc.join_observations(store)
    out.update({k: torch.cat([d[k] for d in store]) for k in store[0] if k not in out})
    del store
    keep = out["act"][:, 0] >= 0
    out = {k: v if k == "x_cols" else v[keep] for k, v in out.items()}
    torch.save(out, args.out)
    print(json.dumps({"positions": int(keep.sum()), "lost": int((~keep).sum()), "actions": int((out["act"] >= 0).sum()),
                      "illegal_actions": illegal, "repeated_actions": repeated, "x": str(out["x"].dtype),
                      "exact_columns": len(out["x_cols"])}))


def validate_prepared(d):
    """Remove invalid actions from a bank before they can become training targets."""
    known = d["act"] >= 0
    valid = known & d["mask"].gather(1, d["act"].clamp(min=0))
    invalid = known & ~valid
    n_bad = int(invalid.sum())
    if not n_bad:
        return d, 0, 0
    for name in ("act", "picks", "sp"):
        d[name][invalid] = -1
    for name in ("pm", "gain", "se", "value"):
        d[name][invalid] = 0
    d["test"][invalid] = float("nan")
    keep = valid[:, 0]
    return ({k: v if k == "x_cols" else v[keep] for k, v in d.items()} if not keep.all() else d,
            n_bad, int((~keep).sum()))


class BatchSource:
    """Batches of the prepared bank on the model's device, with everything that only the CPU has to work out."""

    def __init__(self, data, model):
        self.data, self.device, self.seen = data, next(model.parameters()).device, None
        self.cols = data["x_cols"].to(self.device) if "x_cols" in data else None
        self.lens = torch.cat([token_lengths(model, pc.observation_rows(data, r))
                               for r in torch.arange(len(data["x"])).split(1024)])

    def batch(self, rows):
        b = {k: self.data[k][rows].to(self.device) for k in ("mask", "act", "picks", "sp", "pm")}
        b["x"] = pc.observation_rows(self.data, rows, self.device, self.cols)
        if self.seen is not None:
            b["seen"] = self.seen.batch(rows)
        return b

    def route(self, rows):
        """Where the graded actions are, and which of them pick cards."""
        r, c = (self.data["act"][rows] >= 0).nonzero(as_tuple=True)
        need = self.data["sp"][rows][r, c, 2] >= 0
        r2, c2 = r[need], c[need]
        return torch.cat((r, c, r2, c2)).to(self.device).split((len(r), len(c), len(r2), len(c2)))


def joint(model, b, route, lens, cached=None, *, return_greedy=False):
    """Log-probability of every graded (action, cards) and the full action distribution."""
    extras = getattr(model, "extras", None)
    x, act = b["x"].float(), b["act"]
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
        out = packed_forward(model, x, lens) if cached is None else cached(model, x, None)
        logits = out[0]
        if extras is not None:
            logits = logits.float() + extras.actions(out[3], b["seen"]["facts"], b["seen"]["fool"])
        lpa = action_logp(model, logits, out[3], b["mask"])
    r, c, r2, c2 = route  # every graded action, and those that also pick cards
    full = torch.full(act.shape, -1e9, device=x.device).index_put((r, c), lpa[r, act[r, c]])
    if return_greedy:
        greedy = (act >= 0) & (act == lpa.argmax(1)[:, None])
    if r2.numel() == 0:
        return (full, lpa, greedy) if return_greedy else (full, lpa)
    sp = b["sp"][r2, c2]
    more = None
    if extras is not None:
        verb = act[r2, c2]
        more = extras.picks(b["seen"], r2, b["picks"][r2, c2], model.is_play[verb], verb == pl.DISCARD)
    lp = pick_logprob(model, out[2][r2].float(), out[3][r2].float(), sp[:, 0], sp[:, 2],
                      b["picks"][r2, c2], tuple(z[r2] for z in out[4]),
                      b["pm"][r2, c2], out[5][r2].float(), more, return_greedy=return_greedy)
    if return_greedy:
        lp, match = lp
        greedy[r2, c2] &= match
        return full.index_put((r2, c2), lp.float(), accumulate=True), lpa, greedy
    return full.index_put((r2, c2), lp.float(), accumulate=True), lpa


def believed(gain, se, floor):
    """What a graded difference is worth: noise discounted, and nothing if it is below the floor.

    Differences under 2 points hardly repeat on fresh worlds, and they are in every
    position: learnt from, they move the policy everywhere for nothing.
    """
    sure = gain * gain.square() / (gain.square() + se.square() + 1e-9)
    return torch.where(sure.abs() >= floor, sure, 0.0)


def target(lp0, act, gain, se, temp, floor=0.0):
    """The General policy re-weighted by how much better each graded action turned out."""
    sure = believed(gain, se, floor)
    known = act >= 0
    rest = (1 - torch.where(known, lp0.exp(), 0).sum(1)).clamp(1e-6, 1)
    lp = torch.cat([torch.where(known, lp0 + (sure / temp).clamp(-12, 12), -1e9), rest.log()[:, None]], 1)
    return F.log_softmax(lp, 1).exp()


def with_rest(lp, act):
    known = act >= 0
    rest = (1 - torch.where(known, lp.exp(), 0).sum(1)).clamp(1e-6, 1)
    return torch.cat([lp, rest.log()[:, None]], 1)


def score(model, d, rows, source, teacher_lp=None, head_cache=None, *, greedy_stats=False):
    """Graded-candidate ranking; optionally report the hierarchical greedy decision's coverage.

    The latter is measured at scoring precision and only for exact labelled sequences.
    Unlabelled decisions are unknown, not zero-gain or the next graded candidate.
    """
    model.eval()
    lps, matches = [], []
    with torch.no_grad():
        for r in rows.split(256):
            result = joint(model, source.batch(r), source.route(r), source.lens[r],
                           head_cache.encoder(r) if head_cache is not None else None, return_greedy=greedy_stats)
            lps.append(result[0])
            if greedy_stats:
                matches.append(result[2].cpu())
    lp = torch.cat(lps).cpu()
    pick = lp.argmax(1)
    if teacher_lp is not None:
        base = d["gain"][rows].gather(1, teacher_lp.argmax(1)[:, None])[:, 0]
    else:
        base = torch.zeros(len(rows))
    gain = d["gain"][rows].gather(1, pick[:, None])[:, 0] - base
    if not greedy_stats:
        return lp, gain, pick
    matched = torch.cat(matches)
    covered = matched.any(1)
    chosen = matched.long().argmax(1)
    value = d["gain"][rows].gather(1, chosen[:, None])[:, 0]
    test = d["test"][rows].gather(1, chosen[:, None])[:, 0]
    confirmed = covered & torch.isfinite(test)
    diagnostic = {
        "covered": int(covered.sum()), "total": len(rows),
        "graded_rank_matches_greedy": int(matched.gather(1, pick[:, None]).sum()),
        "gain_vs_graded_reference_pp": round(100 * float(value[covered].mean()), 3) if covered.any() else None,
        "independent_alternative_count": int(confirmed.sum()),
        "independent_alternative_gain_pp": round(100 * float(test[confirmed].mean()), 3) if confirmed.any() else None,
    }
    return lp, gain, pick, diagnostic


def summary(gain, d, rows):
    """Average gain in points of win chance per position, with an error bar over seeds."""
    if not len(rows):
        return {"all": [None, None]}
    seeds, inv = torch.unique(d["seed"][rows], return_inverse=True)
    mean = gain.mean()
    residual = torch.zeros(len(seeds), dtype=gain.dtype).index_add_(0, inv, gain - mean)
    n = len(seeds)
    se = float(residual.norm() * (n / (n - 1)) ** .5 / len(rows)) if n > 1 else None
    out = {"all": [round(100 * float(mean), 3), round(100 * se, 3) if se is not None else None]}
    for f, name in enumerate(FAMILIES):
        k = d["family"][rows] == f
        if k.any():
            out[name] = round(100 * float(gain[k].mean()), 2)
    return out


def has_answer(d, floor):
    """Positions where another move than General's own is clearly better: the lessons, against the reminders."""
    return (believed(d["gain"], d["se"], max(floor, 0.02)) > 0).any(1)


def lessons(train, clear, batch, share):
    """Cover an epoch, oversampling lessons without losing partial batches or dividing by zero."""
    if batch < 1 or not 0 <= share <= 1:
        raise ValueError("batch must be positive and lesson share must be between zero and one")
    hard, easy = train[clear[train]], train[~clear[train]]
    if share == 0 or not len(hard) or not len(easy):
        yield from train[torch.randperm(len(train))].split(batch)
        return
    order, at = hard[torch.randperm(len(hard))], 0
    for start in range(0, len(train), batch):
        size = min(batch, len(train) - start)
        n = round(size * share)
        chosen, left = [], n
        while left:
            take = min(left, len(order) - at)
            chosen.append(order[at:at + take])
            at += take
            left -= take
            if at == len(order):
                order, at = hard[torch.randperm(len(hard))], 0
        if n < size:
            chosen.append(easy[torch.randint(len(easy), (size - n,))])
        yield torch.cat(chosen)


def ceiling(d, rows):
    """Fresh-world gain of the action that looked best before: what perfect answers would earn."""
    t = torch.where(torch.isnan(d["test"][rows]), -9.0, d["test"][rows])
    has = t > -9
    early = torch.where(has, (d["gain"][rows] * 56 - t * 32) / 24, -9.0)
    best = early.max(1)
    return torch.where(best.values > 0, t.gather(1, best.indices[:, None])[:, 0], 0.0)


def ceiling_report(d, rows):
    """No independent alternative evaluation means unknown ceiling, not zero potential."""
    tested = int(torch.isfinite(d["test"][rows]).any(1).sum())
    report = summary(ceiling(d, rows), d, rows) if tested else {"all": [None, None]}
    return report | {"tested_rows": tested, "total_rows": len(rows)}


def fit(args):
    torch.manual_seed(args.seed)
    parts = [torch.load(p, weights_only=True, map_location="cpu") for p in args.data]
    if args.seen and any("root_id" not in p for p in parts):
        raise ValueError("prepare the training banks with root identifiers before attaching score previews")
    d = pc.join_observations(parts)
    d.update({k: torch.cat([p[k] for p in parts]) for k in parts[0]
              if k not in ("x", "x_cols", "x_exact")})
    del parts
    d, illegal, lost = validate_prepared(d)
    if illegal:
        print(json.dumps({"invalid_prepared_actions": illegal, "invalid_reference_rows": lost}), flush=True)
    held = d["seed"] % 8 == 0
    train, val = torch.where(~held)[0], torch.where(held)[0]
    if args.train_limit:
        train = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:args.train_limit]]
    if not len(train) or not len(val):
        raise ValueError("training requires nonempty independent training and validation seeds")
    if args.batch < 1 or args.epochs < 1 or not 0 <= args.lessons <= 1:
        raise ValueError("positive batch/epochs and a lesson share in [0, 1] are required")
    probe = pl.BalatroVecEnv(1, threads=1, **mh.options())
    student = mh.Frozen(probe.groups, args.device).model
    probe.close()
    student._forward_hooks.clear()
    source = BatchSource(d, student)
    splits = {"train": train, "val": val}
    cache = args.out.parent / "teacher-scores.pt" if args.out else None
    key = signature(student, args.data, mh.MODEL, splits,
                    (__file__, mh.__file__, pb.__file__, pc.__file__,
                     Path(__file__).with_name("puzzle_rollout_compute.py"))) if cache else None
    teacher, cached = get_or_compute(cache, key, splits, WIDTH,
                                     lambda rows: score(student, d, rows, source)[0])
    print(json.dumps({"teacher_score_cache_hit": cached}), flush=True)
    print(json.dumps({"train": len(train), "val": len(val),
                      "ceiling_train": ceiling_report(d, train),
                      "ceiling_val": ceiling_report(d, val)}), flush=True)
    if args.seen:
        source.seen = Seen(args.seen, args.device, d["root_id"])
        student.extras = Extras(student.d, len(ACTIONS), blind=args.blind).to(args.device)
        student.is_play = torch.tensor([a.startswith("PLAY") for a in ACTIONS], device=args.device)
    train_only = {"full": "", "heads": ("verb_head", "glob_head", "sel_", "extras"), "extras": "extras"}[args.scope]
    for n, q in student.named_parameters():
        q.requires_grad_(not n.startswith("v.") and n.startswith(train_only))
    params = [q for q in student.parameters() if q.requires_grad]
    from puzzle_head_cache import select_head_cache
    head_cache = select_head_cache(student, d, train, source, joint, args, params) if args.scope != "full" else None
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=source.device.type == "cuda")
    lp_t = torch.full((len(d["seed"]), WIDTH), -1e9)
    lp_t[train] = teacher["train"]
    aim = target(lp_t, d["act"], d["gain"], d["se"], args.temp, args.floor)
    clear = has_answer(d, args.floor)
    print(json.dumps({"lessons_train": int(clear[train].sum()), "lessons_val": int(clear[val].sum())}), flush=True)
    step, total, hist = 0, args.epochs * ((len(train) + args.batch - 1) // args.batch), []
    for ep in range(args.epochs):
        losses = []
        for r in lessons(train, clear, args.batch, args.lessons):
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1, (step + 1) / 50) * max(0.05, 1 - step / total)
            student.eval()  # deterministic: no dropout in the policy
            b, t = source.batch(r), aim[r].to(source.device)
            lp, _ = joint(student, b, source.route(r), source.lens[r],
                          head_cache.encoder(r) if head_cache is not None else None)
            loss = (t * (t.clamp(min=1e-9).log() - with_rest(lp, b["act"]))).sum(1).mean()
            loss.backward()
            losses.append(loss.detach())
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        epoch_loss = float(torch.stack(losses).mean())
        if not math.isfinite(epoch_loss):
            raise FloatingPointError("nonfinite training loss; refusing to save a corrupted checkpoint")
        res = {"epoch": ep + 1, "loss": round(epoch_loss, 4)}
        for name, rows in (("train", train[:3000]), ("val", val)):
            _, gain, pick, diagnostic = score(student, d, rows, source, teacher[name][:len(rows)],
                                              head_cache if name == "train" else None, greedy_stats=True)
            res[name] = summary(gain, d, rows)
            res[name]["greedy_at_scoring_precision"] = diagnostic
            moved, hard = pick != teacher[name][:len(rows)].argmax(1), clear[rows]
            res[name]["changed"] = round(float(moved.float().mean()), 3)
            for k, w in (("lessons", hard), ("reminders", ~hard)):
                n = int(w.sum())
                res[name][k] = {"n": n, "gain": round(100 * float(gain[w].mean()), 2) if n else None,
                                "changed": round(float(moved[w].float().mean()), 3) if n else None}
        hist.append(res)
        print(json.dumps(res), flush=True)
    if args.out:
        torch.save({"model": student.state_dict(), "args": {k: str(v) for k, v in vars(args).items()}, "history": hist}, args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--graded", type=Path, nargs="+", required=True)
    a.add_argument("--critic", type=Path, default=mh.ROOT / "artifacts/multihorizon/critic.pt")
    a.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", type=Path, nargs="+", required=True)
    f.add_argument("--scope", choices=("extras", "heads", "full"), default="full")
    f.add_argument("--seen", type=Path, nargs="*", help="looks of the same data (puzzle_extras.py): train with extra inputs")
    f.add_argument("--blind", action="store_true", help="control: the extra layers without the inputs")
    f.add_argument("--train-limit", type=int, default=0)
    f.add_argument("--temp", type=float, default=0.005)
    f.add_argument("--floor", type=float, default=0.0, help="smallest graded difference that teaches anything")
    f.add_argument("--lessons", type=float, default=0.0, help="share of each batch with a clearly better move")
    f.add_argument("--lr", type=float, default=3e-5)
    f.add_argument("--epochs", type=int, default=4)
    f.add_argument("--batch", type=int, default=64)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    {"prepare": prepare, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
