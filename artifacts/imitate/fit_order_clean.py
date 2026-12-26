"""Local short-score order distillation; never a terminal-win label or evaluator."""

from __future__ import annotations

import collections
import hashlib
import json
from inspect import getfile
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
import order_clean_plan as order
import torch
from computed import load_policy
from label_journal import CLEAN_NATIVE, encode, require_clean_native, sha
from own_terminal_teacher import BASE, MODEL, Native
from own_unified_preferences import control_kl, durable_save, seed_group, split, validate
from paired_fp32_eval import clean_seed_guard
from selfplay_own import add_win_head
from train_blind_preferences import logps, macro
from winner_retention import balanced, family

EPOCHS, LR, SCALE = 6, 8e-5, 8.0 * 4 / 6
PLAN = BASE / f"{order.STEM}.plan.json"
OUT = BASE / f"clean_order_{CLEAN_NATIVE[:8]}_short.pt"
REPORT = OUT.with_suffix(".json")
DEV = torch.device("cpu")
HEADS = (
    "glob_head.",
    "verb_head.",
    "jmove_gate.",
    "sel_q.",
    "sel_k.",
    "sel_cond.",
    "sel_verb.",
    "sel_stop",
    "sel_he",
    "hand_emb.",
    "computed.pick.",
)


def reward(rows, need):
    """Useful clipped score, actual clear bonus, and immediate loss penalty."""
    x = np.asarray(rows, dtype=np.float64)
    return order.useful(x, need) + 0.25 * x[..., 1]


def teacher_target(ref, values):
    # Coherent root utilities. Equal-score arms retain exact frozen relative odds.
    return (ref + SCALE * torch.as_tensor(values, dtype=ref.dtype, device=ref.device)).softmax(0)


def controls(manifest, source, journal, plan):
    used, seeds, fps, _ = order.exclusions()
    for e in plan["roots"]:
        r = e["root"]
        used.add(seed_group(r))
        seeds.add(r["seed"])
        fps.add(tuple(r["fingerprint"]))
    # Respect any other already reserved source roots as well.
    for p in BASE.glob("*.plan.json"):
        for e in json.loads(p.read_text()).get("roots", []):
            r = e.get("root", e)
            if "script" in r:
                used.add(seed_group(r))
                seeds.add(r["seed"])
                fps.add(tuple(r["fingerprint"]))
    catalogue = []
    for ep in mech.clean_episodes(manifest, source, journal):
        if not ep["outcome"]["won"] or ep["seed"] in seeds:
            continue
        seen = set()
        for r in ep["roots"]:
            group = seed_group(r)
            f = family(r["action"])
            if group in used or tuple(r["fingerprint"]) in fps or not order.aligned(r):
                continue
            if f is None or f in seen:
                continue
            seen.add(f)
            catalogue.append(
                dict(
                    root=r, group=group, number=str(r["seed"]), deck=r["deck"], ante=r["ante"], family=f, part=split(r)
                )
            )
    chosen = balanced(catalogue, {"train": 60, "val": 18, "test": 18})
    for p in ("train", "val", "test"):
        counts = collections.Counter(e["family"] for e in chosen if e["part"] == p)
        if min(counts["order"], counts["hand"]) < 2 or sum(counts.values()) < (40 if p == "train" else 14):
            raise ValueError(f"insufficient independent winner controls: {p} {counts}")
    roots = [e["root"] for e in chosen]
    clean_seed_guard({r["seed"] for r in roots}, own_harvest=source)
    return roots


def pack(entries, keep, model):
    roots = [e["root"] for e in entries] + keep
    arms = [[macro(*a) for a in e["actions"]] for e in entries]
    pairs = [(i, aa[0], a) for i, aa in enumerate(arms) for a in aa[1:]]
    ctr = [(len(entries) + i, macro(r["action"], r["picks"])) for i, r in enumerate(keep)]
    native = Native(roots, 24, threads=2)
    try:
        rr, data, pp, _, cc = validate(native, model, roots, pairs, [], ctr)
        if rr != roots or len(pp) != len(pairs) or len(cc) != len(ctr):
            raise ValueError("ordered bank or winner macro did not qualify exactly")
        labels, held_receipts = [], []
        vmap = model.sel_vmap.cpu().numpy()
        for i, e in enumerate(entries):
            r = e["root"]
            ev = e["evidence"]
            part = split(r)
            if part == "train":
                raw = ev["score_probe_confirmation"]
            else:
                on, b, _ = native.input_rows(native.reset([(i, 0)], False))
                g = mech.visible_game(native, i)
                spec = order.target_arms(g, r, b[0][0], b[2][0], b[3][0], vmap)
                if spec is None:
                    raise ValueError("held fixed order state changed")
                base, jm, cards, _, _ = spec
                if any(a not in jm and a not in cards for a in arms[i]):
                    raise ValueError("held fixed candidate changed")
                # No option search on held. Only exactly predeclared macros in 8 independent worlds.
                q = order.probe(
                    g,
                    base,
                    {a: jm[a] for a in arms[i] if a in jm},
                    {a: cards[a] for a in arms[i] if a in cards},
                    r,
                    part,
                    range(8),
                )
                raw = [q[a] for a in arms[i]]
                held_receipts.append(
                    dict(
                        group=seed_group(r),
                        actions=arms[i],
                        need=ev["need"],
                        worlds=[f"ORDER18-{part}-{seed_group(r)}-{k}" for k in range(8)],
                        outcomes=raw,
                    )
                )
            labels.append(np.asarray(reward(raw, ev["need"]).mean(1), np.float64))
        return data, arms, ctr, labels, held_receipts
    finally:
        native.close()


def lps(model, data, arms, inds):
    ids = np.asarray([i for k in inds for i in [k] * len(arms[k])], int)
    flat = [a for k in inds for a in arms[k]]
    return logps(model, DEV, data, ids, flat).split([len(arms[k]) for k in inds])


def rc_lps(model, data, controls, inds):
    return logps(model, DEV, data, np.asarray([controls[k][0] for k in inds], int), [controls[k][1] for k in inds])


@torch.no_grad()
def reference(model, data, arms, ctrl):
    lp = []
    for at in range(0, len(arms), 12):
        lp.extend(lps(model, data, arms, np.arange(at, min(at + 12, len(arms)))))
    cp = torch.cat(
        [rc_lps(model, data, ctrl, np.arange(at, min(at + 24, len(ctrl)))) for at in range(0, len(ctrl), 24)]
    )
    return lp, cp


@torch.no_grad()
def metrics(model, data, arms, ctrl, labels, ref, rc, ids, ci):
    gains, actual, shifts = [], [], []
    for k, logit in zip(ids, lps(model, data, arms, ids), strict=True):
        old = ref[k]
        u = torch.as_tensor(labels[k] - labels[k][0], dtype=old.dtype)
        gains.append(float((logit.softmax(0) - old.softmax(0)) @ u))
        actual.append(float((logit.exp() - old.exp()) @ u))
        shifts.append(int(logit.argmax() != old.argmax()))
    cl = rc_lps(model, data, ctrl, ci)
    delta = cl - rc[ci]
    families = collections.defaultdict(list)
    for k, v in zip(ci, delta.tolist(), strict=True):
        families[family(ctrl[k][1][0])].append(v)
    rms = {f: float(np.sqrt(np.mean(np.square(v)))) for f, v in families.items()}
    gain = float(np.mean(gains))
    raw = float(np.mean(actual))
    kl = float(control_kl(cl, rc[ci]).mean())
    worst = max(rms.values())
    return dict(
        roots=len(ids),
        informative=int(sum(np.ptp(labels[k]) > 1e-6 for k in ids)),
        conditional_gain=gain,
        actual_macro_gain=raw,
        gain_lcb=gain - 1.645 * float(np.std(gains, ddof=1) / np.sqrt(len(gains))),
        positive_roots=sum(v > 0 for v in gains),
        conditional_argmax_changes=sum(shifts),
        retention_kl=kl,
        retention_family_rms=rms,
        worst_retention_rms=worst,
        quality=gain - 0.02 * worst - 0.25 * kl,
    )


def admissible(m):
    return (
        m["informative"] >= 2
        and m["conditional_gain"] > 0
        and m["actual_macro_gain"] > 0
        and m["worst_retention_rms"] <= 0.30
        and m["quality"] > 0
    )


def main():
    if OUT.exists() or REPORT.exists():
        raise ValueError("order fit output must be new")
    native = sha(next(Path(sim.__file__).parent.glob("*.so")))
    require_clean_native(native)
    model_hash, ranker_hash = sha(MODEL), sha(mech.RANKER)
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    order.validate_plan(plan)
    if native != plan["wheel_sha"] or model_hash != plan["model_sha"] or ranker_hash != plan["ranker_sha"]:
        raise ValueError("order source actor identity changed")
    manifest, source, journal = mech.clean_plan_source(plan, model_hash, ranker_hash, native)
    mech.check_plan_collisions(PLAN, [e["root"] for e in plan["roots"]], order.STAGES)
    keeps = controls(manifest, source, journal, plan)
    entries = plan["roots"]
    meta = dict(
        method="own-short-order-v1",
        terminal_labels=False,
        native=native,
        model=model_hash,
        ranker=ranker_hash,
        source=sha(source),
        manifest=plan["source_manifest_sha"],
        plan=hashlib.sha256(raw).hexdigest(),
        control_roots_sha=hashlib.sha256(encode(keeps).encode()).hexdigest(),
        control_groups=[
            (seed_group(r), r["seed"], r["deck"], r["fingerprint"], macro(r["action"], r["picks"]), split(r))
            for r in keeps
        ],
        precision="CPU-FP32",
        threads=2,
        epochs=EPOCHS,
        lr=LR,
        scale=SCALE,
        source_code_sha={
            Path(f).name: sha(Path(f))
            for f in (__file__, order.__file__, getfile(logps), getfile(validate), getfile(load_policy))
        },
    )
    print(json.dumps({**meta, "training": "only exact short-horizon labels"}), flush=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(8520)
    np_rng = np.random.default_rng(8520)
    entries_tv = [e for e in entries if split(e["root"]) != "test"]
    keep_tv = [r for r in keeps if split(r) != "test"]
    native0 = Native([entries_tv[0]["root"]], 1, threads=2)
    try:
        model, config = load_policy(str(MODEL), native0.env.groups, "cpu")
    finally:
        native0.close()
    model = add_win_head(model, str(MODEL)).eval()
    model.eval_fp32 = True
    data, arms, ctr, labels, val_receipts = pack(entries_tv, keep_tv, model)
    ref, rc = reference(model, data, arms, ctr)
    train = np.array([i for i, e in enumerate(entries_tv) if split(e["root"]) == "train"])
    val = np.array([i for i, e in enumerate(entries_tv) if split(e["root"]) == "val"])
    ct = np.array([i for i, r in enumerate(keep_tv) if split(r) == "train"])
    cv = np.array([i for i, r in enumerate(keep_tv) if split(r) == "val"])
    targets = {i: teacher_target(ref[i], labels[i]) for i in train}
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(HEADS))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    history = []
    best = None
    baseline = metrics(model, data, arms, ctr, labels, ref, rc, val, cv)
    print(json.dumps(dict(epoch=0, **baseline)), flush=True)
    for epoch in range(1, EPOCHS + 1):
        for inds in np.array_split(np_rng.permutation(train), max(1, len(train) // 8)):
            logits = lps(model, data, arms, inds)
            pref = torch.stack(
                [-(targets[i] * lp.log_softmax(0)).sum() for i, lp in zip(inds, logits, strict=True)]
            ).mean()
            c = np_rng.choice(ct, min(24, len(ct)), replace=False)
            cl = rc_lps(model, data, ctr, c)
            loss = pref + 0.5 * control_kl(cl, rc[c]).mean() + 0.05 * (cl - rc[c]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        m = metrics(model, data, arms, ctr, labels, ref, rc, val, cv)
        history.append(dict(epoch=epoch, **m))
        print(json.dumps(history[-1]), flush=True)
        if admissible(m) and (best is None or m["quality"] > best[0]):
            best = (m["quality"], epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}, m)
    report = dict(
        provenance=meta,
        baseline=baseline,
        validation=history,
        validation_evidence=val_receipts,
        selected_epoch=0 if best is None else best[1],
        test=None,
        test_evidence=None,
        accepted=False,
    )
    if best is not None:
        # Only now open/replay/score the fixed test panel. Never tune after test.
        model.load_state_dict(best[2])
        test_entries = [e for e in entries if split(e["root"]) == "test"]
        test_controls = [r for r in keeps if split(r) == "test"]
        test_data, ta, tc, tl, test_receipts = pack(test_entries, test_controls, model)
        report["test_evidence"] = test_receipts
        native0 = Native([test_entries[0]["root"]], 1, threads=2)
        try:
            old, _ = load_policy(str(MODEL), native0.env.groups, "cpu")
        finally:
            native0.close()
        old = add_win_head(old, str(MODEL)).eval()
        old.eval_fp32 = True
        tr, cr = reference(old, test_data, ta, tc)
        del old
        report["test"] = metrics(model, test_data, ta, tc, tl, tr, cr, np.arange(len(ta)), np.arange(len(tc)))
        report["accepted"] = admissible(report["test"])
        if report["accepted"]:
            require_clean_native(sha(next(Path(sim.__file__).parent.glob("*.so"))))
            if (
                sha(PLAN) != meta["plan"]
                or sha(MODEL) != model_hash
                or sha(mech.RANKER) != ranker_hash
                or sha(source) != meta["source"]
            ):
                raise ValueError("order training provenance changed during fit")
            ck = torch.load(MODEL, map_location="cpu", weights_only=True)
            ck["model"] = {
                k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("terminal_win.")
            }
            ck["order_short_receipt"] = report
            durable_save(ck, OUT)
    mech.atomic(REPORT, report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
