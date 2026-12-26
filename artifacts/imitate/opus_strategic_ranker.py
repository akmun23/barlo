"""Terminal advantage of shop, blind and skip actions, from our own paired counterfactual games.

RESEARCH ONLY: it reads the computed inputs, which are not in a published observation contract.

Model. In future world w, action a of root i wins with probability alpha(i, w) + phi(i, a) . beta. Every arm of a
root was played in the same worlds, so centring over the arms removes alpha exactly: what the whole state is worth
never enters, only what the actions change about it. This is the least-squares use of all pairs of arms at once
(two alternatives share their incumbent; separate incumbent/alternative pairs would count its luck twice). The
advantage over the incumbent is (phi(a) - phi(incumbent)) . beta: zero for the incumbent, and the same whichever
action is the reference. phi is linear with a ridge prior at zero, so without evidence nothing is changed.

Selection. Everything is grouped by seed: a seed gives all 15 decks the same shops, so deck and seed together are not
independent games. A fifth of the seeds is the test part, touched once by the finished model. On the rest, the
ridge, the calibration and the caution are chosen from predictions by models that saw none of that seed. An action
replaces the incumbent only if its calibrated advantage minus `caution` standard errors is positive, and the ranker
is switched off if that did not win games on the validation predictions.

usage, from the repository root after `. artifacts/computed/env.sh`:
  opus_strategic_ranker.py extract                   replay the graded roots, CPU only -> features
  opus_strategic_ranker.py train                     CPU, seconds -> ranker and its report
  opus_strategic_ranker.py evaluate --seed-base N    GPU: fresh games with the rescue ranker, without and with this
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, IDS
from computed import forward, greedy, load_policy, on_device
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native
from preview_accuracy import item_index
from puzzle_rollout_compute import action_logp
from train_blind_preferences import pack

# Every action of these files has terminal results in common worlds, whether it did well or not.
SOURCES = ("strategic_pairs", "early_strategic_teacher", "strategic_value_teacher")
FEATURES = BASE / "opus_strategic_features.npz"
RANKER = BASE / "opus_strategic_ranker.pt"
BLIND_SELECT, SHOP = 0, 3
ALWAYS = ("SELECT_BLIND", "SKIP_BLIND", "END_SHOP", "REROLL", "REROLL_BOSS")

# --- What an action does, from the public observation ---------------------------------------------------------------
# Columns of the observation (CONTRACTS.md C1): scalars from 0, the 78 card rows of 39 from 108 in the order of the
# computed item rows, counts at 7854, the skip tags at 7864, the blinds' rewards at 8203 + 43.
ANTE, CASH, JOKER_ROOM, REROLL_COST, INTEREST_CAP, ON_DECK, FREE_REROLLS, INTEREST = 10, 12, 21, 23, 24, 26, 39, 41
CARDS, CARD_F, N_JOKERS, SKIP_TAGS, REWARDS = 108, 39, 7855, 7864, 8246
BOSS_LOG, BOSS_RATIO, BOSS_CLEAR, NEXT_LOG = 8, 9, 10, 11
NEGATIVE, N_TAGS, BOSS_REROLL_PRICE = 4, 24, 10

VERBS = (  # the longest prefix first: BUY_USE_0 is not a BUY_
    ("BUY_USE_", "use_now", 54),
    ("BUY_", "buy", 54),
    ("REDEEM_", "redeem", 62),
    ("OPEN_", "open", 66),
    ("SELL_JOKER_", "sell_joker", 24),
    ("SELL_CONS_", "sell_cons", 44),
    ("USE_CONS_", "use_cons", 44),
)
PLAIN = {
    "SELECT_BLIND": "select",
    "SKIP_BLIND": "skip",
    "REROLL_BOSS": "reroll_boss",
    "END_SHOP": "leave",
    "REROLL": "reroll",
}


def _verb(name):
    if name in PLAIN:
        return PLAIN[name], -1
    for prefix, kind, start in VERBS:
        if name.startswith(prefix):
            return kind, start + int(name[len(prefix) :])
    return "", -1


KIND, SLOT = (np.array(z) for z in zip(*map(_verb, ACTIONS), strict=True))
PLANETS = {
    "c_" + n for n in ("mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris").split()
}
SPECTRALS = {
    "c_" + n
    for n in (
        "ankh aura black_hole cryptid deja_vu ectoplasm familiar grim hex immolate incantation medium "
        "ouija sigil soul talisman trance wraith"
    ).split()
}
CATEGORIES = ("joker", "tarot", "planet", "spectral", "arcana", "celestial", "buffoon", "standard", "spectral_pack")


def _category(key):
    if key.startswith("j_"):
        return "joker"
    if key.startswith("p_"):
        kind = key.split("_")[1]
        return "spectral_pack" if kind == "spectral" else kind
    if key.startswith("c_") and key != "c_base":
        return "planet" if key in PLANETS else "spectral" if key in SPECTRALS else "tarot"
    return ""


_centers = IDS["center"]
_centers = {k: i for i, k in enumerate(_centers)} if isinstance(_centers, list) else _centers
CATEGORY = np.full(1024, "", dtype="U16")  # by the card row's center column (id + 1); a card back has none
for _k, _i in _centers.items():
    CATEGORY[_i + 1] = _category(_k)


def interest(cash, per_five, cap):
    return per_five * np.minimum(np.floor(np.maximum(cash, 0) / 5), cap / 5)


def columns(obs, items, glob, logp, deck, act):
    """phi by name: one row per (state, action), all arguments aligned. Public inputs only, all of order one."""
    act, deck = np.asarray(act), np.asarray(deck)
    r, kind, slot = np.arange(len(act)), KIND[act], np.maximum(SLOT[act], 0)
    card = obs[r[:, None], CARDS + CARD_F * slot[:, None] + np.arange(CARD_F)] * (SLOT[act] >= 0)[:, None]
    what = CATEGORY[np.clip(card[:, 1].astype(int), 0, len(CATEGORY) - 1)]
    selling = np.isin(kind, ("sell_joker", "sell_cons"))
    sign = np.where(selling, -1.0, 1.0)  # what is sold leaves the build
    kind = np.where(
        kind != "buy",
        kind,
        np.where(
            what == "joker",
            "buy_joker",
            np.where(np.isin(what, ("tarot", "planet", "spectral")), "buy_consumable", "buy_other"),
        ),
    )
    is_ = lambda *names: np.isin(kind, names).astype(float)  # noqa: E731
    f = {
        f"kind {k}": is_(k)
        for k in (
            "select",
            "skip",
            "reroll_boss",
            "leave",
            "reroll",
            "buy_joker",
            "buy_consumable",
            "buy_other",
            "use_now",
            "redeem",
            "open",
            "sell_joker",
            "sell_cons",
            "use_cons",
        )
    }

    # The card itself.
    f |= {f"card {c}": sign * (what == c) for c in CATEGORIES}
    f["card negative"] = sign * (card[:, 4] == NEGATIVE)
    f["card edition"] = sign * ((card[:, 4] > 0) & (card[:, 4] != NEGATIVE))
    f["card mult"] = sign * np.log1p(np.clip(card[:, 14], 0, 400)) / 3
    f["card xmult"] = sign * np.log(np.clip(card[:, 15], 1, 50))
    f["card eternal"], f["card perishable"], f["card rental"] = (
        sign * card[:, 11],
        sign * (card[:, 12] > 0),
        sign * card[:, 13],
    )

    # The native preview of the build with the change made (a sale: without the card). Selling a consumable is not
    # what its preview shows (using it).
    seen = items[r, slot] * ((SLOT[act] >= 0) & (kind != "sell_cons") & (items[r, slot, 3] > 0))[:, None]
    log = np.clip(seen[:, 0], -4, 4)
    boss = np.clip(glob[:, BOSS_LOG], -4, 4)
    f["effect known"] = seen[:, 3]
    f["effect log"] = log / 2
    f["effect ratio"] = (seen[:, 1] - glob[:, BOSS_RATIO]) * seen[:, 3] / 2
    f["effect clear"] = (seen[:, 2] - glob[:, BOSS_CLEAR]) * seen[:, 3]
    f["effect deficit"] = (np.minimum(boss + log, 0) - np.minimum(boss, 0)) / 2  # the part the coming boss still needs

    # Money now, and the interest it would have earned.
    cash = obs[:, CASH]
    price = (
        card[:, 9] * is_("buy_joker", "buy_consumable", "buy_other", "use_now", "redeem", "open")
        - card[:, 10] * selling
    )
    price = (
        price
        + is_("reroll") * obs[:, REROLL_COST] * (obs[:, FREE_REROLLS] <= 0)
        + is_("reroll_boss") * BOSS_REROLL_PRICE
    )
    earns = (deck != DECKS.index("b_green")) * 1.0  # the Green Deck has no interest
    f["price"] = np.clip(price / 10, -3, 3)
    f["price share"] = np.clip(np.maximum(price, 0) / np.maximum(cash, 1), 0, 1.5)
    f["interest"] = (
        earns
        * (
            interest(cash - price, obs[:, INTEREST], obs[:, INTEREST_CAP])
            - interest(cash, obs[:, INTEREST], obs[:, INTEREST_CAP])
        )
        / 5
    )
    room = np.clip(obs[:, JOKER_ROOM] - obs[:, N_JOKERS], 0, 5)
    f["joker room"] = (is_("sell_joker") - is_("buy_joker")) * (card[:, 4] != NEGATIVE) / (1 + room)

    # Skipping: the tag gained, the reward given up.
    blind = np.clip(obs[:, ON_DECK].astype(int) - 1, 0, 2)
    tag = obs[r, SKIP_TAGS + np.minimum(blind, 1)].astype(int)
    f |= {f"tag {t}": is_("skip") * (tag == t + 1) for t in range(N_TAGS)}
    f["reward given up"] = is_("skip") * obs[r, REWARDS + blind] / 5

    # How much the policy itself prefers it.
    f["policy"] = np.clip(logp[r, act], -8, 0) / 4

    # The same effects by situation and, more weakly, by deck: half the scale is a quarter of the prior variance.
    f |= {"use": is_("use_now", "use_cons")}
    core = [f"kind {k}" for k in ("leave", "select", "skip", "reroll", "buy_joker", "open", "redeem", "sell_joker")]
    core += ["use", "effect log", "price share", "interest", "policy"]
    situation = {
        "ante": (obs[:, ANTE] - 4.5) / 3.5,
        "boss": boss / 2,
        "next": np.clip(glob[:, NEXT_LOG], -4, 4) / 2,
        "cash": np.log1p(np.clip(cash, 0, 400)) / 3 - 1,
        "room": room / 5,
    }
    f |= {f"{c} * {s}": 0.5 * f[c] * v for c in core for s, v in situation.items()}
    f |= {
        f"{c} * {d}": 0.5 * f[c] * (deck == i)
        for c in ("effect log", "price share", "interest", "kind skip")
        for i, d in enumerate(DECKS)
    }
    return f


def phi(*state_action):
    x = np.column_stack(list(columns(*state_action).values()))
    if not np.isfinite(x).all():
        raise ValueError("an input of the strategic ranker is not finite")
    return x


def names():
    one = np.zeros((1, 8282)), np.zeros((1, 78, 4)), np.zeros((1, 34)), np.zeros((1, len(ACTIONS)))
    return list(columns(*one, np.zeros(1, int), np.zeros(1, int)))


def shortlist(base, mask, spec, vmap, logs, item):
    """The candidates of strategic_pairs.py, incumbent first: the ranker never judges a kind of arm it was not taught."""
    direct = [int(q) for q in np.flatnonzero(mask) if allowed(int(q), (), mask, spec, vmap)]
    if base not in direct:
        return []
    offers = [q for q in direct if item_index(q) is not None and item[item_index(q), 3] > 0]
    arms = [base] + [q for q in direct if ACTIONS[q] in ALWAYS]
    arms += sorted(offers, key=lambda q: item[item_index(q), 0], reverse=True)[:2]
    arms += sorted(direct, key=lambda q: logs[q], reverse=True)[:3]
    return list(dict.fromkeys(arms))[:7]


@torch.no_grad()
def policy_logp(model, dev, obs, sel, mask, hctx, comp):
    x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
    o = forward(model, x, obs, on_device(dev, comp, hctx), amp=False)
    return (
        action_logp(model, o[0], o[3].float(), torch.from_numpy(np.ascontiguousarray(mask)).to(dev).bool())
        .cpu()
        .numpy()
    )


# --- Data -----------------------------------------------------------------------------------------------------------
def tally(base, arm):
    """(wins, worlds, gains, harms) of an arm next to the incumbent; no worlds if any game was cut off."""
    if not base or any(v is None for v in [*base, *arm]):
        return 0, 0, 0, 0
    x, y = (np.array([bool(v[0]) for v in z]) for z in (base, arm))
    return int(y.sum()), len(y), int((y & ~x).sum()), int((x & ~y).sum())


def tables(record):
    """Common-world counts including uncertainty-raced discovery blocks.

    Slot 0: discovery seen by every arm. Slot 1: independent confirmation.
    Slots 2..4: the extra 8/16/32-world racing blocks, only for surviving
    arms. Never compare unequal pools of worlds or silently discard the
    extra experiments. Validation/confirmation remain independent.
    """
    actions = record["actions"]
    out = np.zeros((len(actions), 5, 4), np.int64)
    discovery = record["discovery"]
    if isinstance(discovery, dict):
        runs = [discovery[str(a)] for a in actions]
        if len(runs[0]) not in (8, 16, 32, 64):
            raise ValueError("unrecognized adaptive discovery block boundaries")
        if any(len(r) not in (8, 16, 32, 64) or len(r) > len(runs[0]) for r in runs):
            raise ValueError("adaptive arms must contain complete shared blocks")
        for stage, lo, hi in ((0, 0, 8), (2, 8, 16), (3, 16, 32), (4, 32, 64)):
            if len(runs[0]) >= hi:
                for j, r in enumerate(runs):
                    if len(r) >= hi:
                        out[j, stage] = tally(runs[0][lo:hi], r[lo:hi])
    else:
        if len(discovery) != len(actions) or any(len(r) != len(discovery[0]) for r in discovery):
            raise ValueError("discovery arms must share identical world counts")
        for j, r in enumerate(discovery):
            out[j, 0] = tally(discovery[0], r)
    confirmation_actions = record.get("confirmation_actions", ())
    confirmation = record.get("confirmation", ())
    if confirmation and (not confirmation_actions or confirmation_actions[0] != actions[0]):
        raise ValueError("independent confirmation must retain the incumbent")
    for a, runs in zip(confirmation_actions, confirmation, strict=True):
        if len(runs) != len(confirmation[0]):
            raise ValueError("confirmation arms must share identical world counts")
        out[actions.index(a), 1] = tally(confirmation[0], runs)
    return out


def load_records(stems):
    out = []
    for stem in stems:
        path = next((p for p in (BASE / f"{stem}.json", BASE / f"{stem}.discovery.json") if p.exists()), None)
        if path is None:
            print(json.dumps(dict(source=stem, missing=True)), flush=True)
            continue
        data = json.loads(path.read_text())
        rows = data["roots"] if isinstance(data, dict) else data
        out += [(stem, r) for r in rows]
        print(json.dumps(dict(source=stem, file=path.name, roots=len(rows))), flush=True)
    return out


def extract(args):
    torch.set_num_threads(args.threads)
    records = load_records(args.sources)
    if not records:
        raise SystemExit("no graded roots yet")
    roots = [r["root"] for _, r in records]
    native = Native(roots, args.slots)
    try:
        data, raw, valid = pack(native, roots)
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
    finally:
        native.close()
    model.eval()
    (obs, sel, mask, _, hctx), comp = raw, data[4:]
    at_choice = (obs[:, BLIND_SELECT] == 1) | (obs[:, SHOP] == 1)
    keep = [i for i in np.flatnonzero(valid & at_choice) if mask[i, records[i][1]["actions"]].all()]
    arms = [(i, a) for i in keep for a in records[i][1]["actions"]]
    logs = np.zeros(mask.shape, np.float32)
    for at in np.array_split(keep, max(1, len(keep) // 32)):
        logs[at] = policy_logp(
            model, torch.device("cpu"), *(z[at] for z in (obs, sel, mask, hctx)), [z[at] for z in comp]
        )
    row, act = np.array(arms).T
    deck = np.array([DECKS.index(r["deck"]) for r in roots])
    x = phi(obs[row], comp[1][row], comp[0][row], logs[row], deck[row], act)
    index = {i: k for k, i in enumerate(keep)}
    tmp = args.features.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        x=x.astype(np.float32),
        names=np.array(names()),
        root=np.array([index[i] for i in row]),
        action=act,
        counts=np.concatenate([tables(records[i][1]) for i in keep]),
        seed=np.array([int(roots[i]["seed"]) for i in keep]),
        deck=deck[keep],
        shop=obs[keep, SHOP] == 1,
        ante=obs[keep, ANTE].astype(int),
        source=np.array([records[i][0] for i in keep]),
    )
    tmp.replace(args.features)
    print(
        json.dumps(dict(roots=len(keep), left_out=len(roots) - len(keep), arms=len(act), columns=x.shape[1])),
        flush=True,
    )


# --- Fitting --------------------------------------------------------------------------------------------------------
FOLDS, RIDGES, CAUTIONS = 5, np.geomspace(3, 30_000, 13), (0.5, 1.0, 1.5, 2.0, 3.0)
ONE_SIDED_95 = 1.645


def part(seed):
    """Test (-1) or the validation fold of a seed. Fixed by the seed alone, so more data never moves one."""
    h = int(hashlib.sha256(f"strategic {int(seed)}".encode()).hexdigest(), 16)
    return -1 if h % 5 == 0 else (h // 5) % FOLDS


def moments(d, groups):
    """X'X and X'y of the common-world contrasts, by group. A world counts the same in both stages: which arms were
    graded again was decided before the new worlds were drawn, so their results stay unbiased."""
    p = d["x"].shape[1]
    gram, cross = np.zeros((groups.max() + 1, p, p)), np.zeros((groups.max() + 1, p))
    for i, arms in enumerate(arms_of(d)):
        for stage in range(d["counts"].shape[1]):
            wins, n = d["counts"][arms, stage, :2].T
            on = n > 0
            if on.sum() < 2:
                continue
            if len(set(n[on])) != 1:
                raise ValueError("the arms of a root were not graded in the same worlds")
            x, y = d["x"][arms[on]].astype(float), wins[on] / n[on]
            x, y = x - x.mean(0), y - y.mean()
            gram[groups[i]] += n[on][0] * x.T @ x
            cross[groups[i]] += n[on][0] * x.T @ y
    return gram, cross


def arms_of(d):
    order = np.argsort(d["root"], kind="stable")
    return np.split(order, np.flatnonzero(np.diff(d["root"][order])) + 1)


def solve(gram, cross, ridge):
    inverse = np.linalg.inv(gram + ridge * np.eye(len(gram)))
    return inverse @ cross, inverse


def crossfit(gram, cross, fold, ridge):
    """For each fold the model of the other folds, its loss there, and what the calibration and errors need."""
    models, hit, size, noise, unit = {}, [], [], 0.0, 0.0
    for k in np.unique(fold):
        beta, inverse = solve(gram[fold != k].sum(0), cross[fold != k].sum(0), ridge)
        models[k] = beta, inverse
        for g in np.flatnonzero(fold == k):
            miss = cross[g] - gram[g] @ beta
            hit.append(beta @ cross[g])
            size.append(beta @ gram[g] @ beta)
            noise += miss @ inverse @ miss
            unit += np.trace(inverse @ gram[g])
    loss = sum(size) - 2 * sum(hit)  # squared error minus that of always keeping the incumbent
    slope = float(np.clip(sum(hit) / max(sum(size), 1e-12), 0, 1))
    # Residuals summed by seed: dependence inside a game family and what a linear model misses widen the errors.
    return dict(models=models, loss=float(loss), slope=slope, scale=float(noise / max(unit, 1e-12)))


def advantage(x, base, beta, inverse, slope, scale):
    """Calibrated mean and standard error of the win probability gained over the row `base`."""
    z = x - x[base]
    return slope * z @ beta, np.sqrt(np.maximum(scale * np.einsum("ij,jk,ik->i", z, inverse, z), 0))


def pick(mean, error, caution, base=0):
    """The arm to play: the incumbent unless another is better by more than the caution."""
    low = mean - caution * error
    low[base] = 0.0
    best = int(np.argmax(low))
    return best if low[best] > 0 else base


def outcome(d, picks, seeds):
    """Paired results of picking arm `picks[i]` at roots i. The decisions do not depend on these results."""
    arms, out = arms_of(d), {}
    changed = [i for i, k in picks.items() if k]
    for stage, label in ((0, "all_arms"), (1, "graded_again")):
        net, gains, harms, ties, roots = {}, 0, 0, 0, 0
        for i in changed:
            _, n, gain, harm = d["counts"][arms[i][picks[i]], stage]
            if n:
                gains, harms, ties, roots = gains + int(gain), harms + int(harm), ties + int(n - gain - harm), roots + 1
                net[seeds[i]] = net.get(seeds[i], 0) + (gain - harm) / n
        total, spread = sum(net.values()), np.sqrt(sum(v * v for v in net.values()))
        out[label] = dict(
            changed=roots,
            gains=gains,
            ties=ties,
            harms=harms,
            wins_per_100_roots=100 * total / max(len(picks), 1),
            lower=100 * (total - ONE_SIDED_95 * spread) / max(len(picks), 1),
        )
    return out


def breakdown(d, picks, seeds):
    values = dict(deck=np.array(DECKS)[d["deck"]], ante=d["ante"], shop=d["shop"], source=d["source"])
    return {
        name: {
            str(v): {
                k: z
                for k, z in outcome(d, {i: p for i, p in picks.items() if col[i] == v}, seeds)["all_arms"].items()
                if k in ("changed", "gains", "ties", "harms")
            }
            for v in np.unique(col[list(picks)])
        }
        for name, col in values.items()
    }


def reliability(predicted, actual, bins=5):
    """Predicted against measured advantage of the alternatives, in equal groups."""
    order = np.argsort(predicted)
    return [
        dict(arms=len(q), predicted=float(np.mean(predicted[q])), measured=float(np.mean(actual[q])))
        for q in np.array_split(order, bins)
        if len(q)
    ]


def fit(d):
    """(ranker, report). The counts of test seeds are read only by the last block."""
    seeds, group = np.unique(d["seed"], return_inverse=True)
    parts = np.array([part(s) for s in seeds])
    arms, where = arms_of(d), parts[group]
    dev, test = np.flatnonzero(where >= 0), np.flatnonzero(where < 0)
    if len(np.unique(where[dev])) < 2 or not len(test):
        raise ValueError("too few seeds for training, validation and test parts")
    learn = {**d, "counts": np.where(np.isin(d["root"], test)[:, None, None], 0, d["counts"])}
    gram, cross = moments(learn, group)
    on = np.unique(group[dev])
    tried = {float(r): crossfit(gram[on], cross[on], parts[on], r) for r in RIDGES}
    ridge = min(tried, key=lambda r: tried[r]["loss"])
    cv = tried[ridge]

    def judge(roots, model_of):
        scored = {i: advantage(d["x"][arms[i]].astype(float), 0, *model_of(i), cv["slope"], cv["scale"]) for i in roots}
        pairs = [
            (scored[i][0][k], (d["counts"][j, 0, 2] - d["counts"][j, 0, 3]) / d["counts"][j, 0, 1])
            for i in roots
            for k, j in enumerate(arms[i])
            if k and d["counts"][j, 0, 1]
        ]
        return scored, reliability(*np.array(pairs).reshape(-1, 2).T)

    scored, valid_curve = judge(dev, lambda i: cv["models"][where[i]])
    options = []
    for caution in CAUTIONS:
        picks = {i: pick(*scored[i], caution) for i in dev}
        options.append(dict(caution=caution, **outcome(d, picks, d["seed"])))
    usable = [o for o in options if o["all_arms"]["lower"] > 0 and o["graded_again"]["wins_per_100_roots"] >= 0]
    best = max(usable or options, key=lambda o: o["all_arms"]["lower"])
    beta, inverse = solve(gram[on].sum(0), cross[on].sum(0), ridge)
    ranker = dict(
        names=[str(n) for n in d["names"]],
        beta=torch.tensor(beta),
        inverse=torch.tensor(inverse),
        slope=cv["slope"],
        scale=cv["scale"],
        caution=best["caution"],
        enabled=bool(usable),
    )

    # Nothing above depends on what follows.
    scored, test_curve = judge(test, lambda i: (beta, inverse))
    picks = {i: pick(*scored[i], best["caution"]) for i in test}
    top = np.argsort(-np.abs(beta))[:20]
    report = dict(
        enabled=bool(usable),
        seeds=dict(dev=len(on), test=int((parts < 0).sum())),
        roots=dict(dev=len(dev), test=len(test)),
        ridge=ridge,
        slope=cv["slope"],
        scale=cv["scale"],
        validation_loss={f"{r:.0f}": t["loss"] for r, t in tried.items()},
        cautions=options,
        chosen=best["caution"],
        validation_curve=valid_curve,
        test=outcome(d, picks, d["seed"]),
        test_curve=test_curve,
        test_by=breakdown(d, picks, d["seed"]),
        note="test is what the chosen caution would do, also when the ranker is switched off",
        largest={str(d["names"][j]): float(beta[j]) for j in top},
    )
    return ranker, report


def train(args):
    torch.set_num_threads(args.threads)
    with np.load(args.features) as z:
        d = {k: z[k] for k in z.files}
    if list(d["names"]) != names():
        raise SystemExit("the features were extracted by another version: run extract again")
    ranker, report = fit(d)
    report = json.loads(json.dumps(report))  # plain numbers, which a weights-only load accepts
    tmp = args.out.with_suffix(".tmp")
    torch.save({**ranker, "report": report}, tmp)
    tmp.replace(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


# --- Play -----------------------------------------------------------------------------------------------------------
class StrategicRanker:
    """Changes shop and blind-select actions of `inner` (such as BlindRanker, or None for the policy alone)."""

    def __init__(self, path, inner=None):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["names"] != names():
            raise ValueError("this ranker was made for other features")
        self.beta, self.inverse = ck["beta"].numpy(), ck["inverse"].numpy()
        self.slope, self.scale, self.caution, self.enabled = (ck[k] for k in ("slope", "scale", "caution", "enabled"))
        self.inner, self.changed, self.eligible = inner, 0, 0

    @torch.no_grad()
    def act(self, model, dev, obs, sel, mask, spec, hctx, comp, decks):
        if self.inner is None:
            a, p = greedy([model], dev, obs, sel, mask, spec, hctx, comp)
        else:
            a, p = self.inner.act(model, dev, obs, sel, mask, spec, hctx, comp, decks)
        at = np.flatnonzero(((obs[:, BLIND_SELECT] == 1) | (obs[:, SHOP] == 1)) & (p < 0).all(1))
        if not self.enabled or not len(at):
            return a, p
        logs = policy_logp(model, dev, *(z[at] for z in (obs, sel, mask, hctx)), [z[at] for z in comp])
        vmap = model.sel_vmap.cpu().numpy()
        arms = [shortlist(int(a[j]), mask[j], spec[j], vmap, logs[k], comp[1][j]) for k, j in enumerate(at)]
        row = np.repeat(np.arange(len(at)), [len(c) for c in arms])
        if not len(row):
            return a, p
        full, decks = at[row], np.asarray(decks)
        x = phi(obs[full], comp[1][full], comp[0][full], logs[row], decks[full], np.concatenate(arms).astype(int))
        for k, j in enumerate(at):
            if len(arms[k]) < 2:
                continue
            self.eligible += 1
            best = pick(*advantage(x[row == k], 0, self.beta, self.inverse, self.slope, self.scale), self.caution)
            if best:
                a[j] = arms[k][best]
                self.changed += 1
        return a, p


def evaluate(args):
    """The same new games with the rescue ranker alone and with this one on top."""
    from antezero_agent.env import BalatroVecEnv
    from blind_ranker import BlindRanker
    from fresh_eval import games, mh, sha, summary
    from imitate import cool, gpu

    if args.games % len(DECKS):
        raise SystemExit("use equal deck counts")
    ranker = StrategicRanker(args.out, BlindRanker(args.inner))
    if not ranker.enabled:
        raise SystemExit("the ranker is switched off: it did not win games on its validation seeds")
    todo = [(DECKS[i % len(DECKS)], args.seed_base + i // len(DECKS)) for i in range(args.games)]
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    model, _ = load_policy(str(MODEL), probe.groups, "cpu")
    probe.close()
    cool()
    torch.set_num_threads(2)
    dev, runs = torch.device("cuda"), {}
    with gpu():
        model.to(dev).eval()
        for name, r in (("rescue", BlindRanker(args.inner)), ("rescue+strategic", ranker)):
            runs[name] = games(model, todo, dev, args.slots, ranker=r)
    pairs = list(zip(runs["rescue"], runs["rescue+strategic"], strict=True))

    def paired(rows):
        return dict(
            gains=sum(y["won"] and not x["won"] for x, y in rows),
            harms=sum(x["won"] and not y["won"] for x, y in rows),
        )

    out = dict(
        seed_base=args.seed_base,
        games=args.games,
        model=sha(MODEL),
        inner=sha(args.inner),
        ranker=sha(args.out),
        changed=ranker.changed,
        eligible=ranker.eligible,
        paired=paired(pairs),
        by_deck={d: paired([q for q in pairs if q[0]["deck"] == d]) for d in DECKS},
        summary={k: summary(v) for k, v in runs.items()},
        rows=runs,
    )
    dest = BASE / f"opus_strategic_fresh_{args.seed_base}.json"
    dest.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=Path, default=FEATURES)
    p.add_argument("--out", type=Path, default=RANKER)
    p.add_argument("--threads", type=int, default=2)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("extract")
    q.add_argument("--sources", nargs="+", default=SOURCES)
    q.add_argument("--slots", type=int, default=64)
    sub.add_parser("train")
    q = sub.add_parser("evaluate")
    q.add_argument(
        "--seed-base", type=int, required=True, help="seeds that no training, selection or earlier test has used"
    )
    q.add_argument("--games", type=int, default=1800)
    q.add_argument("--slots", type=int, default=448)
    q.add_argument("--inner", default=str(BASE / "own_blind_ranker_extended_last.pt"))
    args = p.parse_args()
    dict(extract=extract, train=train, evaluate=evaluate)[args.command](args)


if __name__ == "__main__":
    main()
