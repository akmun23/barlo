"""Conditional Ante-1 Black Deck SELECT vs SKIP research ranker.

Fits paired terminal-win differences on discovery train seeds only. Caution
is chosen on held-out discovery seeds, and confirmation worlds never enter
fitting or threshold selection. No runtime override or promotion is enabled.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sqlite3

import numpy as np
from antezero_agent.env import IDS
from label_journal import JOURNAL, encode, sha
from opus_strategic_ranker import ONE_SIDED_95, solve
from own_terminal_teacher import BASE, worlds
from skip_capacity_ranker import BUDGET_NAMES, SELECT, SKIP

STEM = "black_opening_teacher"
PLAN = BASE / (STEM + ".plan.json")
TAG = {v + 1: k for k, v in IDS["tag"].items()}
SHOP_NAMES = (
    "resolution",
    "reach_observed",
    "reach_if_resolved",
    "reach_valid",
    "conditional_cash",
    "conditional_affordable",
    "conditional_free",
    "conditional_shop_valid",
)


def shop_features(proj):
    n, valid, reach = (int(proj[k]) for k in ("worlds", "resolved", "first_shop_reached"))
    if not 0 <= reach <= valid <= n or n <= 0:
        raise ValueError("invalid shop projection counts")
    conditional = [proj[k] for k in ("projected_cash_if_shop", "affordable_offers_if_shop", "free_offers_if_shop")]
    if reach and any(v is None or not np.isfinite(v) for v in conditional):
        raise ValueError("reached first shop without public conditional summary")
    if not reach and any(v is not None for v in conditional):
        raise ValueError("cash cannot be conditional on a shop never reached")
    # Reach/worlds alone does not distinguish an unresolved pack from a loss.
    # Preserve resolution and validity explicitly; conditional economics are
    # zero-filled only with the explicit conditional_shop_valid flag.
    return np.array(
        [
            valid / n,
            reach / n,
            reach / valid if valid else 0.0,
            float(valid > 0),
            *(
                [float(conditional[0]) / 10, float(conditional[1]) / 5, float(conditional[2]) / 5]
                if reach
                else [0.0, 0.0, 0.0]
            ),
            float(reach > 0),
        ],
        float,
    )


def features(root):
    tag = int(root["skip_tag"])
    if tag not in TAG:
        raise ValueError("unknown displayed tag")
    # Identity learned from the observed tag; no fixed preference for Charm,
    # Economy, Investment or any other tag.
    one = np.array([tag == k for k in sorted(TAG)], float)
    cap = np.asarray(root["budget"], float).copy()
    if cap.shape != (2, len(BUDGET_NAMES)) or not np.isfinite(cap).all() or not np.isin(cap[:, 0], [0, 1]).all():
        raise ValueError("invalid public native capacity")
    cap[:, 3:6] = np.log1p(np.clip(cap[:, 3:6], 0, 1e6)) / 3
    cap[:, 6:] /= 5
    cap[:, 1:] *= cap[:, 0, None]  # invalid estimate != measured zero capacity
    delta = (cap[1, 1:] - cap[0, 1:]) * float(cap[:, 0].all())
    shops = np.stack([shop_features(root["shop_projection"][a]) for a in ("select", "skip")])
    # Difference features are usable only when both sides were resolved. Cash
    # and offer differences require BOTH shops actually reached.
    shop_delta = shops[1] - shops[0]
    shop_delta[2] *= float(shops[:, 3].all())
    shop_delta[4:7] *= float(shops[:, 7].all())
    return np.r_[one, cap.ravel(), delta, shops.ravel(), shop_delta]


def names():
    return (
        [TAG[i] for i in sorted(TAG)]
        + [f"{action} capacity {k}" for action in ("select", "skip") for k in BUDGET_NAMES]
        + [f"valid capacity difference {k}" for k in BUDGET_NAMES[1:]]
        + [f"{action} {k}" for action in ("select", "skip") for k in SHOP_NAMES]
        + [f"shop difference {k}" for k in SHOP_NAMES]
    )


def group(root):
    # Source seed lineage, deterministic even while additional roots arrive.
    header = root["script"].splitlines()[0].split()
    if header[0] != "seed":
        raise ValueError("missing native game seed")
    return header[1]


def part(root):
    k = int(hashlib.sha256(("black-opening-v1:" + group(root)).encode()).hexdigest(), 16) % 5
    return "validation" if k == 0 else "test" if k == 1 else "train"


def terminal(v):
    return isinstance(v, list) and len(v) >= 2 and type(v[0]) is bool and type(v[1]) is int and 1 <= v[1] <= 9


def read_stage(plan, stage):
    cfg = plan["config"]
    k = 0 if stage == "discovery" else 1
    n = int(cfg["discovery" if k == 0 else "confirm"])
    prefix = f"{STEM}-{stage}:"
    if not JOURNAL.is_file():
        return {}, None
    with sqlite3.connect(f"file:{JOURNAL}?mode=ro", uri=True) as db:
        candidates = []
        for name, meta in db.execute("select name,metadata from runs where name like ?", (prefix + "%",)):
            m = json.loads(meta)
            if any(m.get(x) != cfg[x] for x in ("model", "native", "ranker")) or m.get("method") != "grade":
                continue
            rows = {t: json.loads(v) for t, v in db.execute("select task,value from results where name=?", (name,))}
            pairs = {}
            for i, _ in enumerate(plan["roots"]):
                seeds = worlds(i, cfg["stages"][k], n)
                vals = [[rows.get(encode((i, a, s))) for s in seeds] for a in (SELECT, SKIP)]
                if all(terminal(v) for ys in vals for v in ys):
                    pairs[i] = np.array(vals, dtype=object)
            candidates.append((len(pairs), name, m, pairs))
        if not candidates:
            return {}, None
        # Never combine runs, even with compatible models: CPU/GPU modes and
        # immutable task panels remain separate. Use the most complete run.
        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        _, name, m, pairs = candidates[0]
        return pairs, {"name": name, "meta": m}


def target(v):
    return (np.asarray(v[1, :, 0], bool).astype(float) - np.asarray(v[0, :, 0], bool).astype(float)).mean()


def design(x, center, scale):
    return np.column_stack((np.ones(len(x)), (x - center) / scale))


def fit(train_x, train_y):
    center = train_x.mean(0)
    scale = train_x.std(0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = design(train_x, center, scale)
    gram = z.T @ z
    cross = z.T @ train_y
    # One root per seed. Exact leave-one-source-root-out ridge residuals,
    # selecting regularization only within the training partition.
    tried = {}
    for ridge in (2.0, 8.0, 32.0, 128.0, 512.0):
        beta, inv = solve(gram, cross, ridge)
        hat = np.einsum("ij,jk,ik->i", z, inv, z)
        resid = (train_y - z @ beta) / np.maximum(1 - hat, 1e-6)
        tried[ridge] = float(np.mean(resid**2))
    ridge = min(tried, key=tried.get)
    beta, inv = solve(gram, cross, ridge)
    return dict(center=center, scale=scale, beta=beta, inverse=inv, ridge=ridge, residual=tried[ridge], cv=tried)


def predict(model, x):
    z = design(x, model["center"], model["scale"])
    mean = z @ model["beta"]
    error = np.sqrt(np.maximum(model["residual"] * np.einsum("ij,jk,ik->i", z, model["inverse"], z), 1e-12))
    return mean, error


def choose(roots, mean, error, caution):
    base = np.array([r["action"] for r in roots])
    if not np.isin(base, [SELECT, SKIP]).all():
        raise ValueError("unexpected incumbent opening action")
    alt = np.where(base == SELECT, SKIP, SELECT)
    advantage = np.where(base == SELECT, mean, -mean)
    return np.where(advantage > caution * error, alt, base)


def summarize(roots, decisions, labels):
    delta = []
    gain = harm = changed = 0
    by = collections.defaultdict(lambda: [0, 0, 0])
    incumbent_wins = chosen_wins = early_base = early_new = 0
    for i, vals in labels.items():
        base = int(roots[i]["action"] == SKIP)
        j = int(decisions[i] == SKIP)
        x, y = np.asarray(vals[base, :, 0], bool), np.asarray(vals[j, :, 0], bool)
        g = int((y & ~x).sum())
        h = int((x & ~y).sum())
        delta.append((g - h) / len(x))
        changed += int(j != base)
        gain += g
        harm += h
        incumbent_wins += int(x.sum())
        chosen_wins += int(y.sum())
        early_base += int((np.asarray(vals[base, :, 1], int) == 1).sum())
        early_new += int((np.asarray(vals[j, :, 1], int) == 1).sum())
        q = by[TAG[int(roots[i]["skip_tag"])]]
        q[0] += int(j != base)
        q[1] += g
        q[2] += h
    a = np.asarray(delta)
    mean = float(a.mean()) if len(a) else 0.0
    se = float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("inf")
    return dict(
        roots=len(a),
        changed=changed,
        gains=gain,
        harms=harm,
        win_diff_pp=100 * mean,
        lower_pp=100 * (mean - ONE_SIDED_95 * se) if len(a) > 1 else None,
        incumbent_wins=incumbent_wins,
        chosen_wins=chosen_wins,
        ante1_deaths_incumbent=early_base,
        ante1_deaths_chosen=early_new,
        by_tag={k: dict(changed=q[0], gains=q[1], harms=q[2]) for k, q in sorted(by.items())},
    )


def paired_by_tag(roots, labels):
    """Diagnostic endpoint contrast; public projections are not terminal labels."""
    groups = collections.defaultdict(list)
    for i, vals in labels.items():
        groups[TAG[int(roots[i]["skip_tag"])]].append((roots[i], vals))
    groups["all"] = [(roots[i], v) for i, v in labels.items()]
    result = {}
    for tag, rows in groups.items():
        if not rows:
            continue
        out = {"roots": len(rows), "world_pairs": sum(len(v[0]) for _, v in rows)}
        select = np.concatenate([np.asarray(v[0, :, 0], bool) for _, v in rows])
        skip = np.concatenate([np.asarray(v[1, :, 0], bool) for _, v in rows])
        out.update(skip_gains=int((skip & ~select).sum()), skip_harms=int((select & ~skip).sum()))
        for j, action in enumerate(("select", "skip")):
            projections = [r["shop_projection"][action] for r, _ in rows]
            reached = sum(q["first_shop_reached"] for q in projections)
            resolved = sum(q["resolved"] for q in projections)
            worlds_count = sum(q["worlds"] for q in projections)
            econ = {
                key: sum(q[key] * q["first_shop_reached"] for q in projections if q["first_shop_reached"]) / reached
                if reached
                else None
                for key in ("projected_cash_if_shop", "affordable_offers_if_shop", "free_offers_if_shop")
            }
            out[action] = {
                "wins": int((select if j == 0 else skip).sum()),
                "ante1_deaths": sum(int((np.asarray(v[j, :, 1], int) == 1).sum()) for _, v in rows),
                "public_shop_projection": dict(
                    worlds=worlds_count,
                    resolved=resolved,
                    reached=reached,
                    reach_if_resolved=reached / resolved if resolved else None,
                    **econ,
                ),
            }
        result[tag] = out
    return result


def run(plan, discovery, confirmation):
    roots = plan["roots"]
    if len({group(r) for r in roots}) != len(roots):
        raise ValueError("expected one independent source game per Black opening")
    x = np.stack([features(r) for r in roots])
    assert x.shape[1] == len(names())
    splits = {p: [i for i in discovery if part(roots[i]) == p] for p in ("train", "validation", "test")}
    if min(map(len, splits.values())) < 8:
        raise ValueError("not enough complete independent discovery roots")
    tr = splits["train"]
    y = np.array([target(discovery[i]) for i in tr])
    # Training-only feature ablations expose whether conditional economics
    # provide actual predictive signal beyond the displayed tag. No threshold
    # or held-out seed is used to compare these diagnostic models.
    base_cols = len(TAG)
    capacity_cols = base_cols + 2 * len(BUDGET_NAMES) + len(BUDGET_NAMES) - 1
    ablation = {
        "tag_only": fit(x[tr, :base_cols], y)["residual"],
        "tag_budget": fit(x[tr, :capacity_cols], y)["residual"],
    }
    model = fit(x[tr], y)
    ablation["tag_budget_economy"] = model["residual"]
    mean, error = predict(model, x)
    val = {i: discovery[i] for i in splits["validation"]}
    options = []
    for caution in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        decisions = choose(roots, mean, error, caution)
        options.append(dict(caution=caution, **summarize(roots, decisions, val)))
    usable = [o for o in options if o["changed"] >= 6 and o["lower_pp"] > 0]
    best = max(usable or options, key=lambda o: o["lower_pp"])
    candidate = choose(roots, mean, error, best["caution"])
    enabled = bool(usable)
    actual = candidate if enabled else np.array([r["action"] for r in roots])
    report = dict(
        complete_discovery=len(discovery) == len(roots),
        complete_confirmation=len(confirmation) == len(roots),
        splits={p: len(v) for p, v in splits.items()},
        model_ridge=model["ridge"],
        training_loo_mse=model["cv"],
        training_feature_ablation_loo_mse=ablation,
        validation_options=[{k: v for k, v in o.items() if k != "by_tag"} for o in options],
        candidate_caution=best["caution"],
        enabled_by_validation=enabled,
        promoted=False,
        # No model/threshold can depend on the result below.
        discovery_test=summarize(roots, candidate, {i: discovery[i] for i in splits["test"]}),
        confirmation_test=summarize(
            roots, candidate, {i: confirmation[i] for i in confirmation if part(roots[i]) == "test"}
        ),
        confirmation_all_diagnostic=summarize(roots, candidate, confirmation),
        actual_conservative_confirmation=summarize(roots, actual, confirmation),
        paired_discovery_by_tag=paired_by_tag(roots, discovery),
        paired_confirmation_by_tag=paired_by_tag(roots, confirmation),
        invalid_budget_roots=sum(not np.asarray(r["budget"])[:, 0].all() for r in roots),
        charm_roots=sum(TAG[r["skip_tag"]] == "tag_charm" for r in roots),
        note="Independent confirmation is evaluation only, never a fit/threshold input. All-root confirmation overlaps discovery states; test is additionally source-disjoint.",
    )
    return model, report


def selftest():
    unresolved = dict(
        resolved=0,
        worlds=3,
        first_shop_reached=0,
        projected_cash_if_shop=None,
        affordable_offers_if_shop=None,
        free_offers_if_shop=None,
    )
    lost = {**unresolved, "resolved": 3}
    reached = dict(
        resolved=2,
        worlds=3,
        first_shop_reached=1,
        projected_cash_if_shop=8.0,
        affordable_offers_if_shop=2.0,
        free_offers_if_shop=1.0,
    )
    assert not np.array_equal(shop_features(unresolved), shop_features(lost))
    z = shop_features(reached)
    assert np.isclose(z[1], 1 / 3) and np.isclose(z[2], 0.5) and np.isclose(z[4], 0.8)
    charm = next(i for i, k in TAG.items() if k == "tag_charm")
    root = dict(
        skip_tag=charm,
        budget=[[1.0, 0.8, 0.4, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0], [0.0] * 9],
        shop_projection=dict(select=reached, skip=unresolved),
    )
    f = features(root)
    assert len(f) == len(names()) and np.isfinite(f).all() and f[sorted(TAG).index(charm)] == 1
    print(
        json.dumps(
            {
                "black_opening_test": "Charm invalid budget retained; unresolved is not failure; conditional economy separated"
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--save", action="store_true", help="save a research-only candidate only after both label stages complete"
    )
    args = p.parse_args()
    selftest()
    plan = json.loads(PLAN.read_text())
    discovery, dmeta = read_stage(plan, "discovery")
    # Confirmation is read only after fitting/threshold logic is complete;
    # pass the immutable observed panels to run(), which never models on them.
    confirmation, cmeta = read_stage(plan, "confirmation")
    model, report = run(plan, discovery, confirmation)
    report.update(
        plan_sha=sha(PLAN),
        discovery_journal=dmeta,
        confirmation_journal=cmeta,
        discovery_roots=len(discovery),
        confirmation_roots=len(confirmation),
    )
    print(json.dumps(report), flush=True)
    if args.save:
        if not report["complete_discovery"] or not report["complete_confirmation"]:
            raise RuntimeError("wait for both complete label panels before saving a candidate")
        if not report["enabled_by_validation"] or (report["confirmation_test"]["lower_pp"] or -1) <= 0:
            raise RuntimeError("Black opening ranker did not qualify; incumbent retained")
        dest = BASE / "black_opening_ranker.json"
        value = dict(
            report=report,
            names=names(),
            model={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in model.items()},
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(dest)


if __name__ == "__main__":
    main()
