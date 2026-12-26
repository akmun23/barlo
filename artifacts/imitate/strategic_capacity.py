"""Paired terminal strategic teacher with public sequential blind capacity.

The native budget simulation evaluates the build after a legal action, using
common independent future worlds and consuming actual cards/hands/discards.
No new shopping occurs in that reference. Terminal labels, not budget
survival alone, determine the long-term value of choosing the action.
Unavailable estimates are explicit, not treated as certain losses.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS
from computed import forward, load_policy, on_device
from label_journal import JOURNAL as TERMINAL_JOURNAL
from label_journal import PAUSE, Journal, encode, sha, task_hash
from mechanic_terminal_teacher import actor_check
from opus_strategic_ranker import (
    ANTE,
    BLIND_SELECT,
    SHOP,
    fit,
    load_records,
    names,
    phi,
    policy_logp,
    tables,
)
from own_terminal_teacher import BASE, MODEL, Native
from puzzle_rollout_compute import action_logp
from skip_capacity_ranker import BUDGET_NAMES, TAG_NAMES, key, tag_columns
from torch import nn
from train_blind_preferences import act_arrays, macro, pack

PLAIN = {
    "SELECT_BLIND": "select",
    "SKIP_BLIND": "skip",
    "REROLL_BOSS": "reroll_boss",
    "REROLL": "reroll",
    "END_SHOP": "end_shop",
    "CASH_OUT": "cash_out",
    "SKIP_PACK": "skip_pack",
}
PREFIX = {
    "BUY_USE_": ("buy_use", True),
    "BUY_": ("buy", False),
    "SELL_JOKER_": ("sell_joker", False),
    "SELL_CONS_": ("sell_consumable", False),
    "USE_CONS_": ("use", True),
    "REDEEM_": ("redeem", False),
    "OPEN_": ("open", False),
    "PICK_": ("pick", True),
}


def plan(action):
    name = ACTIONS[int(action)]
    if name in PLAIN:
        return [PLAIN[name]]
    for prefix, (native, mask) in PREFIX.items():
        if name.startswith(prefix):
            i = name[len(prefix) :]
            if i.isdigit():
                return [f"{native} {i}" + (" 0" if mask else "")]
    return None


# Offline typed preview target only. The actor never runs a native typed
# simulation at inference, and these weights never enter its state_dict.
TYPED_NAMES = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)
TYPED_HANDS, TYPED_COLS, TYPED_WORLDS = len(TYPED_NAMES), 5, 24


def typed_targets(values):
    """Observed zeros are evidence; invalid worlds and absent conditional scores are not."""
    v = np.asarray(values, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3 + TYPED_HANDS * TYPED_COLS or not np.isfinite(v).all():
        raise ValueError("bad native typed capacity shape or nonfinite value")
    raw = v[:, 3:].reshape(-1, TYPED_HANDS, TYPED_COLS).copy()
    if (v[:, 0] < 0).any() or (v[:, 0] > 1).any() or (v[:, 1:] < 0).any():
        raise ValueError("invalid capacity values")
    if (raw[..., 0] > 1).any() or (raw[..., 4] > raw[..., 0] + 1e-6).any():
        raise ValueError("clear probability exceeds available hand probability")
    # Partial samples can be selection-biased (e.g. unknown face-down hands),
    # so train only complete valid panels; zero score for an unavailable type
    # remains a real unconditional observation, unlike its conditional mean.
    mask = np.broadcast_to(v[:, 0, None, None] == 1, raw.shape).copy()
    mask[..., 1] &= raw[..., 0] > 0
    raw[..., 1:4] = np.log1p(raw[..., 1:4])
    return raw, mask


class TypedCapacityHead(nn.Module):
    """Small training-only auxiliary head conditioned on a public candidate.

    Shared contextual readout and action-target token, a candidate verb/slot
    embedding and five ordered selected-card projections. No separate actor
    checkpoint format, inference head, or native calls at deployment.
    """

    def __init__(self, d, n_actions):
        super().__init__()
        self.action = nn.Embedding(n_actions, 32)
        self.pick = nn.Linear(d, 32)
        self.net = nn.Sequential(
            nn.Linear(2 * d + 32 + 5 * 33, 128), nn.GELU(), nn.Linear(128, TYPED_HANDS * TYPED_COLS)
        )

    def forward(self, readout, target, cards, act, present):
        p = self.pick(cards.float()) * present[..., None]
        x = torch.cat((readout.float(), target.float(), self.action(act), p.flatten(1), present.float()), 1)
        return self.net(x).reshape(-1, TYPED_HANDS, TYPED_COLS)


def typed_features(model, dev, inp, root_ids, actions, picks):
    """One shared encoder pass per distinct public root, then flattened candidate heads.

    ``inp`` follows train_blind_preferences.pack; root_ids indexes those rows.
    The actor must already have validated all candidate macros.
    """

    def to(q):
        return torch.as_tensor(np.ascontiguousarray(q), device=dev)

    x = to(inp[0])
    c = on_device(dev, inp[4:], inp[3])
    captured = []
    hook = model.verb_head.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        o = forward(model, x, inp[0], c, amp=False)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("typed auxiliary expected exactly one shared encoder")
    h = captured[0]
    r, a, p = to(root_ids).long(), to(actions).long(), to(picks).long()
    # Same stable packed ordering as policy._rows: global/readout rows first,
    # then present actor card rows. Action tokens never refer to tags/deck tail.
    original = model.atok[a]
    slot = (original - 4).clamp(min=0)
    cm = (
        x[:, model.card_off : model.card_off + model.card_rows * model.cf].reshape(len(x), model.card_rows, model.cf)[
            ..., 0
        ]
        > 0
    )
    if ((original >= 4) & ~cm[r, slot]).any():
        raise ValueError("typed auxiliary candidate targets an absent public slot")
    at = torch.where(original < 4, original, 3 + cm.long().cumsum(1)[r, slot])
    cards = o[2][r[:, None], p.clamp(min=0)]
    joker_order = model.sel_vmap[a] == model.sel_verb_reorder_jokers
    if (joker_order[:, None] & (p >= o[5].shape[1])).any():
        raise ValueError("typed auxiliary Joker order exceeds visible selection")
    joker_cards = o[5][r[:, None], p.clamp(min=0, max=o[5].shape[1] - 1)]
    cards = torch.where(joker_order[:, None, None], joker_cards, cards)
    return (h[r, 0], h[r, at], cards, a, p >= 0), action_logp(model, o[0], o[3].float(), to(inp[1]).bool())


def typed_predictions(model, head, dev, inp, root_ids, actions, picks):
    features, _ = typed_features(model, dev, inp, root_ids, actions, picks)
    return head(*features)


def typed_loss(prediction, target, mask):
    """Masked BCE for probabilities; robust log-score regression for magnitudes."""
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("typed auxiliary target shape mismatch")
    losses = []
    for i in range(TYPED_COLS):
        keep = mask[..., i]
        p, t = prediction[..., i][keep], target[..., i][keep]
        if p.numel():
            objective = nn.functional.binary_cross_entropy_with_logits if i in (0, 4) else nn.functional.smooth_l1_loss
            losses.append(objective(p, t))
    # Empty panels do not create an auxiliary objective or NaN gradient.
    return torch.stack(losses).mean() if losses else prediction[mask].sum()


def typed_manifest(plan_path):
    raw = plan_path.read_bytes()
    manifest = json.loads(raw)
    source = manifest.get("source_path", "overnight_coverage.jsonl.gz")
    if Path(source).name != source or manifest.get("source_sha") != sha(BASE / source):
        raise ValueError("typed export requires exact source harvest")
    identity = dict(
        schema="typed-capacity-v1",
        plan_sha=hashlib.sha256(raw).hexdigest(),
        source_sha=manifest["source_sha"],
        plan_model=manifest["model_sha"],
        plan_ranker=manifest["ranker_sha"],
        plan_native=manifest["wheel_sha"],
        target_native=sha(next(Path(__import__("antezero_sim").__file__).parent.glob("*.so"))),
        worlds=TYPED_WORLDS,
        world_namespace=f"TYPED-WORLD-0..{TYPED_WORLDS - 1}",
    )
    return manifest, identity


def typed_records(native, plan_path):
    """Export paired native features separately from terminal preferences."""
    if not hasattr(native.core, "typed_previews"):
        raise RuntimeError("typed records require an isolated typed-capacity wheel")
    manifest, identity = typed_manifest(plan_path)
    return {**identity, "records": typed_records_for(native, manifest, list(range(len(manifest["roots"]))))}


def typed_records_for(native, manifest, indices):
    """Replay exact root subset; only direct no-pick actor macros are supported.

    Ordered picks (including Death) require a native macro API, never a guessed
    bitmask. Missing macros and invalid worlds stay explicit in records.
    """
    if not hasattr(native.core, "typed_previews"):
        raise RuntimeError("typed records require an isolated typed-capacity wheel")
    entries = [manifest["roots"][i] for i in indices]
    rows = [e["root"] for e in entries]
    if rows != native.rows:
        raise ValueError("typed export requires exact immutable plan roots")
    arms = {i: [macro(*a) for a in e["actions"]] for i, e in enumerate(entries)}
    direct = {i: [a for a in cs if not a[1] and plan(a[0]) is not None] for i, cs in arms.items()}
    legal = actor_check(native, direct)
    records = []
    for start in range(0, len(rows), native.n):
        ids = list(range(start, min(start + native.n, len(rows))))
        proposals = [[a for a in direct[i] if (i, a) in legal] for i in ids]
        seqs = [[plan(a[0]) for a in cs] for cs in proposals]
        # Same exact actor fingerprints, two different source hidden states;
        # typed preview itself uses the same fixed independent public worlds.
        first = None
        for seed, redeal in ((0, False), (73_997_413_001, True)):
            live = native.reset([(i, seed) for i in ids], redeal)
            on = np.flatnonzero(live)
            if not all(native.verify(on, ids)):
                raise RuntimeError("typed target public root replay mismatch")
            result = native.core.typed_previews(on.tolist(), seqs, TYPED_WORLDS)
            if first is None:
                first = result
            elif first != result:
                raise RuntimeError("typed target changed with source hidden state")
        for i, cs, values in zip(ids, proposals, first, strict=True):
            if values:
                typed_targets(values)  # shape and numeric validation
            available = dict(zip(cs, values, strict=True))
            for a in arms[i]:
                v = available.get(a)
                records.append(
                    dict(
                        root_index=indices[i],
                        deck=rows[i]["deck"],
                        seed=rows[i]["seed"],
                        fingerprint=rows[i]["fingerprint"],
                        action=a,
                        plan=plan(a[0]) if a in available else None,
                        values=v,
                        status="valid"
                        if v is not None and v[0] == 1
                        else "invalid_worlds"
                        if v is not None
                        else "unsupported_or_illegal_macro",
                    )
                )
    return records


def run_typed_targets():
    """Durable CPU-only root-by-root target generation, outside label journals.

    Each root is a transaction. Native batching is independent per root/world,
    so a restart can resume any remaining set without changing its estimates.
    """
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("typed extraction requires one CPU affinity")
    torch.set_num_threads(1)
    path = BASE / "typed_capacity_targets.plan.json"
    journal_path = BASE / "typed_capacity_targets.sqlite3"
    if journal_path.resolve() == TERMINAL_JOURNAL.resolve():
        raise RuntimeError("typed targets may not use terminal journal")
    manifest, identity = typed_manifest(path)
    roots = [e["root"] for e in manifest["roots"]]
    tasks = list(range(len(roots)))
    key = dict(**identity, task_hash=task_hash([(i, e["actions"]) for i, e in enumerate(manifest["roots"])], roots))
    meta = encode(key)
    # The generic Journal permits separate generations. This offline dataset
    # deliberately rejects changed plan/wheel/world identity in the same file.
    if journal_path.exists():
        with contextlib.closing(sqlite3.connect(f"file:{journal_path}?mode=ro", uri=True)) as db:
            if [m for (m,) in db.execute("select metadata from runs")] != [meta]:
                raise ValueError("typed target journal belongs to another immutable manifest")
    j = Journal(journal_path, "typed-capacity-v1", meta)
    try:
        done = j.load(tasks)
        status = collections.Counter()
        for i, records in done.items():
            root = roots[i]
            if [r["action"] for r in records] != manifest["roots"][i]["actions"] or any(
                r["root_index"] != i
                or r["fingerprint"] != root["fingerprint"]
                or r["seed"] != root["seed"]
                or r["deck"] != root["deck"]
                for r in records
            ):
                raise ValueError("typed resume root identity changed")
            status.update(r["status"] for r in records)
        pending = [i for i in tasks if i not in done]
        print(encode(dict(typed_roots=len(roots), resumed=len(done), manifest=key)), flush=True)
        for start in range(0, len(pending), 4):
            while PAUSE.exists():
                time.sleep(2)
            mem = next(
                int(line.split()[1])
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            if mem < 1_500_000:
                print(encode(dict(paused="low available RAM", completed=len(done), mem_kib=mem)), flush=True)
                return
            ids = pending[start : start + 4]
            native = Native([roots[i] for i in ids], len(ids))
            try:
                records = typed_records_for(native, manifest, ids)
            finally:
                native.close()
            by_root = collections.defaultdict(list)
            for r in records:
                by_root[r["root_index"]].append(r)
            for i in ids:
                if len(by_root[i]) != len(manifest["roots"][i]["actions"]):
                    raise RuntimeError("typed export must account for every candidate")
                j.write([i], by_root)
                done[i] = by_root[i]
                status.update(r["status"] for r in by_root[i])
            print(encode(dict(completed=len(done), total=len(roots), status=status)), flush=True)
    finally:
        j.close()


def typed_validation_quality(part, loss, retention):
    """Only validation may choose an auxiliary candidate; held test is report-only."""
    if part != "val":
        raise ValueError("typed auxiliary selection requires validation partition")
    return float(loss) + max(retention.values(), default=0.0)


def typed_diagnostic():
    """Fixed CPU auxiliary experiment; validation selects, held test reports once.

    This is not a terminal-win training run or an actor deployment. The only
    optionally retained weights are the frozen-actor auxiliary head.
    """
    from own_unified_preferences import durable_save, seed_group, split

    threads = len(os.sched_getaffinity(0))
    if not 1 <= threads <= 2:
        raise RuntimeError("typed diagnostic requires one or two CPU affinities")
    torch.set_num_threads(threads)
    torch.manual_seed(8461)
    rng = np.random.default_rng(8461)
    manifest, identity = typed_manifest(BASE / "typed_capacity_targets.plan.json")
    path = BASE / "typed_capacity_targets.sqlite3"
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError("typed targets not closed")
    roots = [e["root"] for e in manifest["roots"]]
    key = dict(**identity, task_hash=task_hash([(i, e["actions"]) for i, e in enumerate(manifest["roots"])], roots))
    with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)) as db:
        run = db.execute("select name,metadata from runs").fetchall()
        if len(run) != 1 or run[0][1] != encode(key):
            raise ValueError("typed training bank identity mismatch")
        results = {
            json.loads(k): json.loads(v)
            for k, v in db.execute("select task,value from results where name=?", (run[0][0],))
        }
    if set(results) != set(range(len(roots))) or len({seed_group(r) for r in roots}) != len(roots):
        raise ValueError("typed training requires complete unique source groups")
    for i, rs in results.items():
        e = manifest["roots"][i]
        if (
            e["evidence"]["split"] != split(roots[i])
            or e["evidence"]["source_group"] != seed_group(roots[i])
            or [r["action"] for r in rs] != e["actions"]
            or any(r["fingerprint"] != roots[i]["fingerprint"] for r in rs)
        ):
            raise ValueError("typed root/group/arm identity mismatch")
    if sha(MODEL) != identity["plan_model"]:
        raise ValueError("typed experiment actor mismatch")

    def load_part(part):
        ids = [i for i in results if split(roots[i]) == part and any(r["status"] == "valid" for r in results[i])]
        rows = [roots[i] for i in ids]
        native = Native(rows, 8)
        try:
            data, _, valid = pack(native, rows)
            if not valid.all():
                raise RuntimeError("typed training actor replay mismatch")
            groups = native.env.groups
        finally:
            native.close()
        rids, arms, vals = [], [], []
        for j, i in enumerate(ids):
            for rec in results[i]:
                if rec["status"] == "valid":
                    rids.append(j)
                    arms.append(macro(*rec["action"]))
                    vals.append(rec["values"])
        t, m = typed_targets(vals)
        a, p = act_arrays(arms)
        byroot = [np.flatnonzero(np.asarray(rids) == i) for i in range(len(rows))]
        return dict(
            rows=rows, data=data, t=torch.tensor(t), mask=torch.tensor(m), a=a, p=p, byroot=byroot, groups=groups
        )

    def batch(model, d, ids):
        ci = np.concatenate([d["byroot"][i] for i in ids])
        ri = np.repeat(np.arange(len(ids)), [len(d["byroot"][i]) for i in ids])
        feats, lp = typed_features(model, "cpu", [x[ids] for x in d["data"]], ri, d["a"][ci], d["p"][ci])
        return ci, feats, lp

    def cached(model, d):
        fs, logs = [], []
        with torch.no_grad():
            for at in range(0, len(d["rows"]), 8):
                _, f, lp = batch(model, d, np.arange(at, min(at + 8, len(d["rows"]))))
                fs.append(f)
                logs.append(lp)
        return tuple(torch.cat(x) for x in zip(*fs, strict=True)), torch.cat(logs)

    def group_loss(pred, d, groups=None):
        groups = d["byroot"] if groups is None else groups
        return torch.stack([typed_loss(pred[ix], d["t"][ix], d["mask"][ix]) for ix in groups]).mean()

    def retention(lp, ref, d):
        rows = (ref.exp() * (ref - lp)).sum(1).clamp_min(0).detach().numpy()
        family = collections.defaultdict(list)
        for r, k in zip(d["rows"], rows, strict=True):
            family[r["family"]].append(float(k))
        return {k: float(np.mean(v)) for k, v in family.items()}

    def report(pred, d, lp, ref):
        y = pred.detach().clone()
        y[..., (0, 4)] = y[..., (0, 4)].sigmoid()
        y[..., 1:4].clamp_min_(0)
        t, m = d["t"], d["mask"]
        by_type = []
        for h in range(TYPED_HANDS):
            err, delta = [], []
            for ix in d["byroot"]:
                for col in (0, 1, 2):
                    keep = ix[m[ix, h, col].numpy()]
                    if len(keep):
                        err.append((col, float((y[keep, h, col] - t[keep, h, col]).abs().mean())))
                    if len(keep) > 1:
                        dy = y[keep, h, col] - y[keep[0], h, col]
                        dt = t[keep, h, col] - t[keep[0], h, col]
                        delta.append((col, float((dy[1:] - dt[1:]).abs().mean())))

            def average(a, k):
                return float(np.mean([v for j, v in a if j == k])) if any(j == k for j, _ in a) else None

            by_type.append(
                dict(
                    hand=TYPED_NAMES[h],
                    mae=[average(err, k) for k in (0, 1, 2)],
                    delta_mae=[average(delta, k) for k in (0, 1, 2)],
                )
            )
        ret = retention(lp, ref, d)
        return dict(
            loss=float(group_loss(pred, d)),
            roots=len(d["rows"]),
            arms=len(y),
            type_errors=by_type,
            retention=ret,
            worst_family_kl=max(ret.values(), default=0.0),
        )

    train, val = load_part("train"), load_part("val")
    model, _ = load_policy(str(MODEL), train["groups"], "cpu")
    model.eval().requires_grad_(False)
    original_keys = tuple(model.state_dict())
    train_f, train_ref = cached(model, train)
    val_f, val_ref = cached(model, val)
    prior = (train["t"] * train["mask"]).sum(0) / train["mask"].sum(0).clamp_min(1)
    prior[..., (0, 4)] = prior[..., (0, 4)].clamp(1e-4, 1 - 1e-4).logit()
    prior_val = float(group_loss(prior.expand_as(val["t"]), val))
    head = TypedCapacityHead(model.d, len(model.actions))
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    best = (float("inf"), None, 0)
    for epoch in range(5):
        for ids in np.array_split(rng.permutation(len(train["rows"])), max(1, (len(train["rows"]) + 7) // 8)):
            ci = np.concatenate([train["byroot"][i] for i in ids])
            p = head(*(f[ci] for f in train_f))
            # Equal weight per source game (candidate counts vary).
            groups = np.repeat(np.arange(len(ids)), [len(train["byroot"][i]) for i in ids])
            loss = torch.stack(
                [
                    typed_loss(p[groups == j], train["t"][ci][groups == j], train["mask"][ci][groups == j])
                    for j in range(len(ids))
                ]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss = float(group_loss(head(*val_f), val))
        print(
            encode(dict(phase="frozen", epoch=epoch + 1, validation_loss=loss, prior_validation=prior_val)), flush=True
        )
        if typed_validation_quality("val", loss, {}) < best[0]:
            best = (loss, {k: v.detach().clone() for k, v in head.state_dict().items()}, epoch + 1)
    head.load_state_dict(best[1])
    frozen_state = best[1]
    # Separate training-only checkpoint; selection is entirely validation.
    if best[0] < prior_val:
        durable_save(
            dict(head=frozen_state, identity=key, validation_loss=best[0], prior_validation=prior_val),
            BASE / "typed_aux_frozen_head.pt",
        )
    last = model.enc.layers[-1]
    original_block = {k: v.detach().clone() for k, v in last.state_dict().items()}
    last.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=last.parameters(), lr=1e-5), dict(params=head.parameters(), lr=1e-4)])
    selected = (best[0], original_block, frozen_state, 0, best[0], 0.0)
    for epoch in range(3):
        for ids in np.array_split(rng.permutation(len(train["rows"])), max(1, (len(train["rows"]) + 7) // 8)):
            ci, feat, lp = batch(model, train, ids)
            p = head(*feat)
            groups = np.repeat(np.arange(len(ids)), [len(train["byroot"][i]) for i in ids])
            loss = torch.stack(
                [
                    typed_loss(p[groups == j], train["t"][ci][groups == j], train["mask"][ci][groups == j])
                    for j in range(len(ids))
                ]
            ).mean()
            ref = train_ref[ids]
            kl = (ref.exp() * (ref - lp)).sum(1).mean()
            opt.zero_grad()
            (loss + kl).backward()
            torch.nn.utils.clip_grad_norm_([*last.parameters(), *head.parameters()], 0.5)
            opt.step()
        f, lp = cached(model, val)
        with torch.no_grad():
            loss = float(group_loss(head(*f), val))
        held_retention = retention(lp, val_ref, val)
        kl = max(held_retention.values(), default=0.0)
        quality = typed_validation_quality("val", loss, held_retention)
        print(
            encode(
                dict(phase="last_block", epoch=epoch + 1, validation_loss=loss, worst_family_kl=kl, quality=quality)
            ),
            flush=True,
        )
        if quality < selected[0]:
            selected = (
                quality,
                {k: v.detach().clone() for k, v in last.state_dict().items()},
                {k: v.detach().clone() for k, v in head.state_dict().items()},
                epoch + 1,
                loss,
                kl,
            )
    # The independent test split is loaded only AFTER all validation choices.
    test = load_part("test")
    last.load_state_dict(original_block)
    head.load_state_dict(frozen_state)
    test_f, test_ref = cached(model, test)
    with torch.no_grad():
        frozen = report(head(*test_f), test, test_ref, test_ref)
    baseline = report(prior.expand_as(test["t"]), test, test_ref, test_ref)
    last.load_state_dict(selected[1])
    head.load_state_dict(selected[2])
    test_f, test_lp = cached(model, test)
    with torch.no_grad():
        updated = report(head(*test_f), test, test_lp, test_ref)
    assert tuple(model.state_dict()) == original_keys and sha(MODEL) == identity["plan_model"]
    print(
        encode(
            dict(
                validation=dict(
                    prior=prior_val,
                    frozen=best[0],
                    frozen_epoch=best[2],
                    last_block=selected[4],
                    last_epoch=selected[3],
                    worst_kl=selected[5],
                ),
                test=dict(prior=baseline, frozen=frozen, last_block=updated),
                actor_exported=False,
            )
        ),
        flush=True,
    )


def paired_typed_targets(target, mask, base, alternative):
    """Public action change relative to the actual legal incumbent.

    Equal-source training uses only jointly observed terms. Probability noise
    is conservatively bounded by marginal Bernoulli standard deviations at 24
    worlds; log-score uncertainty has a .05 floor from independent capacity
    calibration, not consumed held-game results.
    """
    both = mask[alternative] & mask[base]
    delta = target[alternative] - target[base]
    noise = torch.full_like(delta, 0.05)
    for col in (0, 4):
        a, b = target[alternative, :, col], target[base, :, col]
        noise[..., col] = ((a * (1 - a)).clamp_min(0).sqrt() + (b * (1 - b)).clamp_min(0).sqrt()) / TYPED_WORLDS**0.5
        noise[..., col].clamp_min_(1 / TYPED_WORLDS)
    shrunk = delta.sign() * (delta.abs() - noise).clamp_min(0)
    return delta, shrunk, both


def paired_typed_diagnostic():
    """Training/validation ONLY. Old held results are not read or tuned on."""
    from own_unified_preferences import durable_save, seed_group, split

    threads = len(os.sched_getaffinity(0))
    if not 1 <= threads <= 2:
        raise RuntimeError("paired typed diagnostic requires one or two CPU affinities")
    torch.set_num_threads(threads)
    torch.manual_seed(8462)
    rng = np.random.default_rng(8462)
    manifest, identity = typed_manifest(BASE / "typed_capacity_targets.plan.json")
    roots = [e["root"] for e in manifest["roots"]]
    key = dict(**identity, task_hash=task_hash([(i, e["actions"]) for i, e in enumerate(manifest["roots"])], roots))
    path = BASE / "typed_capacity_targets.sqlite3"
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError("typed bank not closed")
    ids = [i for i, r in enumerate(roots) if split(r) in ("train", "val")]
    with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)) as db:
        runs = db.execute("select name,metadata from runs").fetchall()
        if len(runs) != 1 or runs[0][1] != encode(key):
            raise RuntimeError("typed bank identity mismatch")
        results = {
            i: json.loads(
                db.execute("select value from results where name=? and task=?", (runs[0][0], encode(i))).fetchone()[0]
            )
            for i in ids
        }
    for i, rs in results.items():
        e = manifest["roots"][i]
        if (
            [r["action"] for r in rs] != e["actions"]
            or e["evidence"]["source_group"] != seed_group(roots[i])
            or e["evidence"]["split"] != split(roots[i])
            or any(r["fingerprint"] != roots[i]["fingerprint"] for r in rs)
        ):
            raise ValueError("paired typed source identity mismatch")
    if sha(MODEL) != identity["plan_model"]:
        raise RuntimeError("paired typed actor mismatch")
    model = None

    def prepare(part):
        nonlocal model
        ix = [
            i
            for i, rs in results.items()
            if split(roots[i]) == part and rs[0]["status"] == "valid" and sum(r["status"] == "valid" for r in rs) >= 2
        ]
        rows = [roots[i] for i in ix]
        native = Native(rows, 8)
        try:
            data, _, valid = pack(native, rows)
            if not valid.all():
                raise RuntimeError("paired root replay changed")
            if model is None:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                model.eval().requires_grad_(False)
        finally:
            native.close()
        arms = []
        values = []
        groups = []
        for i in ix:
            start = len(arms)
            for r in results[i]:
                if r["status"] == "valid":
                    arms.append(macro(*r["action"]))
                    values.append(r["values"])
            groups.append(np.arange(start, len(arms)))
        a, p = act_arrays(arms)
        features = []
        with torch.no_grad():
            for start in range(0, len(rows), 8):
                end = min(start + 8, len(rows))
                ci = np.concatenate(groups[start:end])
                ri = np.repeat(np.arange(end - start), [len(g) for g in groups[start:end]])
                f, _ = typed_features(model, "cpu", [z[start:end] for z in data], ri, a[ci], p[ci])
                features.append(f)
        f = tuple(torch.cat(z) for z in zip(*features, strict=True))
        t, m = typed_targets(values)
        t, m = torch.tensor(t), torch.tensor(m)
        bas = np.concatenate([np.repeat(g[0], len(g) - 1) for g in groups])
        alt = np.concatenate([g[1:] for g in groups])
        pg = []
        at = 0
        for g in groups:
            pg.append(np.arange(at, at + len(g) - 1))
            at += len(g) - 1
        dt, shr, mask = paired_typed_targets(t, m, bas, alt)
        return dict(features=f, t=t, m=m, groups=groups, base=bas, alt=alt, pairs=pg, delta=dt, shrunk=shr, mask=mask)

    train, val = prepare("train"), prepare("val")
    abshead = TypedCapacityHead(model.d, len(model.actions))
    relhead = TypedCapacityHead(model.d, len(model.actions))
    nn.init.zeros_(relhead.net[-1].weight)
    nn.init.zeros_(relhead.net[-1].bias)
    opt = torch.optim.AdamW([*abshead.parameters(), *relhead.parameters()], lr=2e-4)

    def errors(d, p):
        return np.array([float((p[g] - d["delta"][g]).abs()[d["mask"][g]].mean()) for g in d["pairs"]])

    zero = errors(val, torch.zeros_like(val["delta"]))
    best = (float(zero.mean()), 0, None, None)
    print(
        encode(
            dict(
                train_roots=len(train["groups"]),
                val_roots=len(val["groups"]),
                train_pairs=len(train["base"]),
                val_pairs=len(val["base"]),
                zero_validation=float(zero.mean()),
            )
        ),
        flush=True,
    )
    for epoch in range(5):
        for ids in np.array_split(rng.permutation(len(train["groups"])), max(1, (len(train["groups"]) + 7) // 8)):
            ci = np.concatenate([train["groups"][i] for i in ids])
            pi = np.concatenate([train["pairs"][i] for i in ids])
            f = tuple(x[ci] for x in train["features"])
            absolute = abshead(*f)
            residual = relhead(*f)
            nmap = {int(k): j for j, k in enumerate(ci)}
            base = [nmap[int(k)] for k in train["base"][pi]]
            alt = [nmap[int(k)] for k in train["alt"][pi]]
            delta = residual[alt] - residual[base]
            local = np.repeat(np.arange(len(ids)), [len(train["groups"][i]) for i in ids])
            paired = np.repeat(np.arange(len(ids)), [len(train["pairs"][i]) for i in ids])
            la = torch.stack(
                [
                    typed_loss(absolute[local == j], train["t"][ci][local == j], train["m"][ci][local == j])
                    for j in range(len(ids))
                ]
            ).mean()
            lr = []
            for j in range(len(ids)):
                keep = train["mask"][pi][paired == j]
                lr.append(
                    nn.functional.smooth_l1_loss(delta[paired == j][keep], train["shrunk"][pi][paired == j][keep])
                )
            opt.zero_grad()
            (la + torch.stack(lr).mean()).backward()
            opt.step()
        with torch.no_grad():
            pred = relhead(*val["features"])
            p = pred[val["alt"]] - pred[val["base"]]
            err = errors(val, p)
            score = typed_validation_quality("val", float(err.mean()), {})
        print(
            encode(
                dict(epoch=epoch + 1, validation_delta_mae=score, zero_validation=float(zero.mean()), retention_kl=0.0)
            ),
            flush=True,
        )
        if score < best[0]:
            best = (score, epoch + 1, {k: v.detach().clone() for k, v in relhead.state_dict().items()}, err)
    gains = zero - best[3] if best[3] is not None else np.zeros_like(zero)
    bootstrap = np.random.default_rng(8463).choice(gains, (2000, len(gains)), replace=True).mean(1)
    lower = float(np.quantile(bootstrap, 0.025))
    accepted = best[1] > 0 and lower > 0
    if accepted:
        durable_save(
            dict(
                head=best[2], identity=key, validation_delta=best[0], zero_validation=float(zero.mean()), gain_lcb=lower
            ),
            BASE / "typed_paired_head.pt",
        )
    assert sha(MODEL) == identity["plan_model"]
    print(
        encode(
            dict(
                selected_epoch=best[1],
                validation_delta=best[0],
                zero_validation=float(zero.mean()),
                gain_lcb=lower,
                accepted_for_new_held=accepted,
                old_test_read=False,
                actor_exported=False,
                retention_kl=0.0,
            )
        ),
        flush=True,
    )


BASE_NAMES = ["capacity " + n for n in BUDGET_NAMES]
BASE_NAMES += ["shop capacity " + n for n in BUDGET_NAMES[:6]]
BASE_NAMES += ["ante capacity " + n for n in BUDGET_NAMES[:6]]


def columns(obs, comp, logs, deck, actions, values, tags=None):
    cap = np.asarray(values, dtype=float).copy()
    if cap.shape != (len(actions), 9) or not np.isfinite(cap).all():
        raise ValueError("invalid native capacity")
    cap[:, 3:6] = np.log1p(np.clip(cap[:, 3:6], 0, 1e6)) / 3
    cap[:, 6:] /= 5
    x = np.column_stack(
        (
            phi(obs, comp[1], comp[0], logs, deck, actions),
            cap,
            cap[:, :6] * obs[:, SHOP, None],
            cap[:, :6] * obs[:, ANTE, None] / 8,
        )
    )
    if tags is not None:
        x = np.column_stack((x, tag_columns(obs, actions, tags)))
    return x


def query(core, lanes, arms, worlds):
    """Allow explicit missing features for unsupported plans (e.g. complex picks)."""
    out = [np.zeros((len(a), 9), np.float32) for a in arms]
    requests = []
    for j, aa in enumerate(arms):
        valid = [(i, p) for i, a in enumerate(aa) if (p := plan(a)) is not None]
        if valid:
            requests.append((j, valid))
    if requests:
        values = core.budget_previews(
            [int(lanes[j]) for j, _ in requests], [[p for _, p in v] for _, v in requests], worlds
        )
        for (j, valid), vals in zip(requests, values, strict=True):
            for (i, _), v in zip(valid, vals, strict=True):
                out[j][i] = v
    return out


def extract(args):
    torch.set_num_threads(2)
    records = []
    for stem, row in load_records(args.sources):
        if len(row["actions"]) >= 2 and all(isinstance(a, int) for a in row["actions"]):
            records.append((stem, row))
    unique = {}
    for stem, row in records:
        root = row["root"]
        unique[(root["deck"], root["seed"], tuple(root["fingerprint"]))] = (stem, row)
    records = list(unique.values())
    roots = [r["root"] for _, r in records]
    native = Native(roots, args.slots)
    wheel = next(Path(__import__("antezero_sim").__file__).parent.glob("*.so"))
    version = hashlib.sha256(wheel.read_bytes()).hexdigest()
    use_tags = hasattr(native.core, "tag_contexts")
    db = sqlite3.connect(BASE / "strategic_capacity_features.sqlite3")
    db.execute("create table if not exists rows (key text primary key, value text not null)")
    model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
    model.eval()
    selected, capacities, acts, counts, xs = [], [], [], [], []
    start = time.monotonic()
    try:
        for i in range(0, len(roots), native.n):
            inds = list(range(i, min(i + native.n, len(roots))))
            active = native.reset([(j, 0) for j in inds], False)
            on, b, comp = native.input_rows(active)
            good = native.verify(on, inds)
            obs, sel, mask, _, ctx = b
            cache, requests = {}, []
            for k, j in enumerate(inds):
                acts_j = records[j][1]["actions"]
                if not good[k] or not (obs[k, BLIND_SELECT] or obs[k, SHOP]) or not mask[k, acts_j].all():
                    continue
                tag = key(roots[j], acts_j, args.worlds, version)
                row = db.execute("select value from rows where key=?", (tag,)).fetchone()
                if row:
                    cache[k] = json.loads(row[0])
                else:
                    requests.append((k, tag, acts_j))
            if requests:
                vals = query(native.core, [on[k] for k, _, _ in requests], [a for _, _, a in requests], args.worlds)
                for (k, tag, _), v in zip(requests, vals, strict=True):
                    cache[k] = v.tolist()
                    db.execute("insert into rows values (?,?)", (tag, json.dumps(cache[k])))
                db.commit()
            if not cache:
                continue
            at = np.array(list(cache))
            tags = np.asarray(native.core.tag_contexts(on[at].tolist())) if use_tags else None
            logs = policy_logp(
                model, torch.device("cpu"), *(z[at] for z in (obs, sel, mask, ctx)), [z[at] for z in comp]
            )
            for n, k in enumerate(at):
                j = inds[k]
                row = records[j][1]
                actions = np.asarray(row["actions"])
                ix = np.repeat(k, len(actions))
                iv = np.repeat(n, len(actions))
                v = np.asarray(cache[k])
                deck = np.repeat(DECKS.index(roots[j]["deck"]), len(actions))
                xs.append(
                    columns(
                        obs[ix], [z[ix] for z in comp], logs[iv], deck, actions, v, None if tags is None else tags[iv]
                    )
                )
                capacities.extend(v.tolist())
                acts.extend(actions.tolist())
                counts.append(tables(row))
                selected.append(j)
            print(
                json.dumps(
                    {
                        "roots": i + len(inds),
                        "total": len(roots),
                        "valid": len(selected),
                        "seconds": time.monotonic() - start,
                    }
                ),
                flush=True,
            )
    finally:
        native.close()
        db.close()
    if not selected:
        raise RuntimeError("no valid own terminal roots")
    root_index = np.repeat(np.arange(len(selected)), [len(records[j][1]["actions"]) for j in selected])
    d = dict(
        x=np.concatenate(xs).astype(np.float32),
        names=np.array(names() + BASE_NAMES + (TAG_NAMES if use_tags else [])),
        root=root_index,
        action=np.asarray(acts),
        counts=np.concatenate(counts),
        seed=np.asarray([int(roots[j]["seed"]) for j in selected]),
        deck=np.asarray([DECKS.index(roots[j]["deck"]) for j in selected]),
        ante=np.asarray([roots[j]["ante"] for j in selected]),
        shop=np.asarray([roots[j]["family"] == "shop" for j in selected]),
        source=np.asarray([records[j][0] for j in selected]),
        capacity=np.asarray(capacities),
    )
    name = "strategic_tag_capacity" if use_tags else "strategic_capacity"
    np.savez_compressed(BASE / f"{name}_features.npz", **d)
    ranker, report = fit(d)
    old = {**d, "x": d["x"][:, : len(names())], "names": np.array(names())}
    _, baseline = fit(old)
    report["matched_original"] = {
        "validation_loss": baseline["validation_loss"],
        "test": baseline["test"],
        "enabled": baseline["enabled"],
    }
    report["native_capacity_valid_fraction"] = float((d["capacity"][:, 0] == 1).mean())
    torch.save({**ranker, "worlds": args.worlds, "report": json.loads(json.dumps(report))}, BASE / f"{name}_ranker.pt")
    (BASE / f"{name}_ranker.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


def common_world_effect(base, alternative):
    """Four paired targets: availability, conditional log score, unconditional log score, clear.

    Empirical delta covariance uses identical worlds rather than independent marginal
    variances. Conditional scores require at least six jointly available worlds.
    Invalid worlds never count as zero: reject the entire comparison.
    """
    if base["world_ids"] != alternative["world_ids"]:
        raise ValueError("different paired worlds")
    x, y = [np.asarray(r["samples"], np.float64) for r in (base, alternative)]
    if x.shape != (24, 15) or y.shape != x.shape or not np.all(x[:, 0] == 1) or not np.all(y[:, 0] == 1):
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite common world")
    a, b = x[:, 3:], y[:, 3:]
    log = np.log1p(np.maximum(b, 0)) - np.log1p(np.maximum(a, 0))
    d = np.stack(((b >= 0).astype(float) - (a >= 0), log, log, (b >= 1).astype(float) - (a >= 1)), axis=-1)
    observed = np.ones_like(d, bool)
    observed[..., 1] = (a >= 0) & (b >= 0)
    n = observed.sum(0)
    mask = n >= 6
    mean = np.where(observed, d, 0).sum(0) / np.maximum(n, 1)
    # Full paired covariance for fully observed terms; conditional term gets its
    # own empirical common-subset variance rather than an invented covariance.
    full = d[..., [0, 2, 3]].reshape(24, -1)
    cov = np.cov(full, rowvar=False, ddof=1)
    var = np.zeros_like(mean)
    var[..., [0, 2, 3]] = np.diag(cov).reshape(12, 3)
    var[..., 1] = np.where(observed[..., 1], (d[..., 1] - mean[..., 1]) ** 2, 0).sum(0) / np.maximum(n[..., 1] - 1, 1)
    se = np.sqrt(np.maximum(var, 0) / np.maximum(n, 1))
    shrunk = np.sign(mean) * np.maximum(abs(mean) - se, 0)
    return mean.astype(np.float32), shrunk.astype(np.float32), mask, se.astype(np.float32)


def clean_paired_diagnostic():
    """One fixed, frozen-actor diagnostic against zero and computed-feature ridge.

    A positive source-group bootstrap lower bound against zero is mandatory;
    learned head must also beat simple computed features before held is read.
    """
    import typed_clean_plan as clean
    import typed_pack_continuation as continuation
    from own_unified_preferences import durable_save

    threads = len(os.sched_getaffinity(0))
    if not 1 <= threads <= 2 or continuation.memory_available() < continuation.MIN_RAM_KIB:
        raise RuntimeError("clean paired diagnostic needs two-or-fewer CPU threads and RAM headroom")
    torch.set_num_threads(threads)
    torch.manual_seed(8681)
    rng = np.random.default_rng(8681)
    plan, tasks, identity = clean.fresh_tasks()
    identity.update(continuation_sha=sha(Path(continuation.__file__)), nomination_sha=sha(Path(clean.__file__)))
    wal = clean.DB.with_name(clean.DB.name + "-wal")
    if (
        (wal.exists() and wal.stat().st_size)
        or sha(clean.DB) != "3236f7eef6b0b4cfcb5d4a4be6d97bc267ea1985d526d8c15155fd62fe90d225"
    ):
        raise ValueError("unqualified or mutable clean paired bank")
    model = None

    def prepare(part):
        nonlocal model
        ids = [i for i in tasks if plan["roots"][i]["evidence"]["split"] == part]
        entries, arms, bas, alt, effects, groups = [], [], [], [], [], []
        with contextlib.closing(sqlite3.connect(f"file:{clean.DB}?mode=ro&immutable=1", uri=True)) as db:
            runs = db.execute("select name,metadata from runs").fetchall()
            if len(runs) != 1 or runs[0][1] != encode(identity):
                raise ValueError("clean paired bank provenance mismatch")
            for i in ids:
                e = plan["roots"][i]
                rs = json.loads(
                    db.execute("select value from results where name=? and task=?", (runs[0][0], encode(i))).fetchone()[
                        0
                    ]
                )
                continuation.validate_record(i, rs, e, stage=clean.STAGE)
                valid = [(r, common_world_effect(rs[0], r)) for r in rs[1:] if r["paired_summary"]["complete"]]
                if not valid:
                    continue
                entries.append(e)
                at, first = len(arms), len(effects)
                arms.append(macro(*rs[0]["action"]))
                for r, v in valid:
                    if v is None:
                        raise ValueError("claimed complete comparison invalid")
                    bas.append(at)
                    alt.append(len(arms))
                    effects.append(v)
                    arms.append(macro(*r["action"]))
                groups.append(np.arange(first, len(effects)))
        rows = [e["root"] for e in entries]
        n = Native(rows, 8, threads=1)
        try:
            data, _, valid = pack(n, rows)
            if not valid.all():
                raise RuntimeError("fresh typed actor inputs changed")
            if model is None:
                model, _ = load_policy(str(MODEL), n.env.groups, "cpu")
                model.eval().requires_grad_(False)
        finally:
            n.close()
        a, p = act_arrays(arms)
        ri = np.repeat(np.arange(len(rows)), [1 + len(g) for g in groups])
        fs = []
        with torch.no_grad():
            for lo in range(0, len(rows), 8):
                hi = min(lo + 8, len(rows))
                ci = np.flatnonzero((ri >= lo) & (ri < hi))
                f, _ = typed_features(model, "cpu", [z[lo:hi] for z in data], ri[ci] - lo, a[ci], p[ci])
                fs.append(f)
        f = tuple(torch.cat(z) for z in zip(*fs, strict=True))
        # Explicit public raw action-target and ordered selected-card values.
        original = model.atok[torch.as_tensor(a)].numpy()
        slot = np.maximum(original - 4, 0)
        item = data[5]
        target = item[ri, slot] * (original >= 4)[:, None]
        raw = data[0][:, model.card_off : model.card_off + model.card_rows * model.cf].reshape(
            len(rows), model.card_rows, model.cf
        )
        target_raw = raw[ri, slot] * (original >= 4)[:, None]
        picked = raw[ri[:, None], np.maximum(p, 0)] * (p >= 0)[..., None]
        picked_comp = item[ri[:, None], np.maximum(p, 0)] * (p >= 0)[..., None]
        verbs = np.eye(len(ACTIONS), dtype=np.float32)[a]
        simple = np.concatenate(
            (verbs, target, (original >= 4)[:, None], picked_comp.reshape(len(a), -1), (p >= 0)), axis=1
        )
        explicit = np.concatenate((simple, target_raw, picked.reshape(len(a), -1), data[4][ri]), axis=1)
        mean, shrunk, mask, se = map(lambda z: torch.as_tensor(np.stack(z)), zip(*effects, strict=True))
        return dict(
            f=f,
            simple=torch.tensor(simple, dtype=torch.float32),
            explicit=torch.tensor(explicit, dtype=torch.float32),
            base=np.array(bas),
            alt=np.array(alt),
            groups=groups,
            mean=mean,
            shrunk=shrunk,
            mask=mask,
            se=se,
            rows=rows,
        )

    train, val = prepare("train"), prepare("val")
    for feature_key in ("simple", "explicit"):
        mu = train[feature_key].mean(0)
        sd = train[feature_key].std(0).clamp_min(0.1)
        for d in (train, val):
            d[feature_key] = (d[feature_key] - mu) / sd
        if feature_key == "simple":
            simple_norm = (mu, sd)
        else:
            explicit_norm = (mu, sd)

    def errors(d, p):
        return np.array([float((p[g] - d["mean"][g]).abs()[d["mask"][g]].mean()) for g in d["groups"]])

    def difference(x, d):
        return x[d["alt"]] - x[d["base"]]

    x = difference(train["simple"], train)
    weights = torch.tensor(np.concatenate([np.repeat(1 / len(g), len(g)) for g in train["groups"]]), dtype=x.dtype)
    coefficients = []
    for h in range(12):
        for c in range(4):
            keep = train["mask"][:, h, c]
            xx = x[keep]
            w = weights[keep].sqrt()
            # Ridge measured as a compact computed-feature-only fit, no contextual actor.
            xx = xx * w[:, None]
            yy = train["shrunk"][keep, h, c] * w
            coefficients.append(
                xx.T @ torch.linalg.solve(xx @ xx.T + 15 * torch.eye(len(xx)), yy)
                if len(xx)
                else torch.zeros(x.shape[1])
            )
    ridge = torch.stack(coefficients, 1)

    def ridge_prediction(d):
        return (difference(d["simple"], d) @ ridge).reshape(-1, 12, 4)

    zero = errors(val, torch.zeros_like(val["mean"]))
    ridge_err = errors(val, ridge_prediction(val))
    head = TypedCapacityHead(model.d, len(ACTIONS))
    extra = nn.Linear(train["explicit"].shape[1], 48, bias=False)
    nn.init.zeros_(head.net[-1].weight)
    nn.init.zeros_(head.net[-1].bias)
    nn.init.zeros_(extra.weight)
    opt = torch.optim.AdamW([*head.parameters(), *extra.parameters()], lr=2e-4)

    def pred(d):
        return difference(head(*d["f"])[..., [0, 1, 2, 4]] + extra(d["explicit"]).reshape(-1, 12, 4), d)

    best = (float("inf"), None, None, None)
    for epoch in range(6):
        for ids in np.array_split(rng.permutation(len(train["groups"])), max(1, (len(train["groups"]) + 7) // 8)):
            p = pred(train)
            losses = []
            for j in ids:
                ix = train["groups"][j]
                m = train["mask"][ix]
                losses.append(nn.functional.smooth_l1_loss(p[ix][m], train["shrunk"][ix][m]))
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            opt.step()
        with torch.no_grad():
            err = errors(val, pred(val))
        score = float(err.mean())
        print(
            encode(dict(epoch=epoch + 1, validation_mae=score, zero=float(zero.mean()), ridge=float(ridge_err.mean()))),
            flush=True,
        )
        if score < best[0]:
            best = (
                score,
                {k: v.detach().clone() for k, v in head.state_dict().items()},
                {k: v.detach().clone() for k, v in extra.state_dict().items()},
                err,
            )

    def lower(gain):
        return float(
            np.quantile(np.random.default_rng(8682).choice(gain, (4000, len(gain)), replace=True).mean(1), 0.025)
        )

    ridge_lcb = lower(zero - ridge_err)
    head_lcb = lower(zero - best[3])
    over_ridge = lower(ridge_err - best[3])
    choice = "head" if head_lcb > 0 and over_ridge > 0 else "ridge" if ridge_lcb > 0 else None
    report = dict(
        train_roots=len(train["groups"]),
        val_roots=len(val["groups"]),
        train_pairs=len(train["base"]),
        val_pairs=len(val["base"]),
        zero=float(zero.mean()),
        ridge=float(ridge_err.mean()),
        head=best[0],
        ridge_lcb=ridge_lcb,
        head_lcb=head_lcb,
        head_over_ridge_lcb=over_ridge,
        retention_kl=0.0,
        choice=choice,
        held_read=False,
        actor_exported=False,
    )
    if choice:
        held = prepare("test")
        for feature_key, (mu, sd) in (("simple", simple_norm), ("explicit", explicit_norm)):
            held[feature_key] = (held[feature_key] - mu) / sd
        head.load_state_dict(best[1])
        extra.load_state_dict(best[2])
        with torch.no_grad():
            p = pred(held) if choice == "head" else ridge_prediction(held)
        z = errors(held, torch.zeros_like(p))
        e = errors(held, p)
        report.update(
            held_read=True,
            held_zero=float(z.mean()),
            held_mae=float(e.mean()),
            held_lcb=lower(z - e),
            held_roots=len(z),
        )
        if report["held_lcb"] > 0:
            durable_save(
                dict(
                    report=report,
                    identity=identity,
                    ridge=ridge,
                    head=best[1] if choice == "head" else None,
                    extra=best[2] if choice == "head" else None,
                    simple_norm=simple_norm,
                    explicit_norm=explicit_norm,
                ),
                BASE / "clean_typed_paired_head_v15.pt",
            )
    if sha(MODEL) != identity["model_sha"]:
        raise RuntimeError("actor checkpoint changed")
    print(encode(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources",
        nargs="+",
        default=["strategic_pairs", "early_strategic_teacher", "strategic_value_teacher", "strategic_racing"],
    )
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--slots", type=int, default=16)
    extract(p.parse_args())


if __name__ == "__main__":
    main()
