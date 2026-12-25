"""Find when expanding or vetoing the proven rescue selector wins whole games.

Harvest actual disagreements between the unchanged policy, current last-hand
rescue and wider rescue, along the current incumbent's own games. Label every
arm with paired terminal outcomes, using fresh draws and a separate confirmation.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from blind_ranker import BlindRanker
from computed import Buffers, greedy, load_policy
from imitate import cool, gpu
from label_journal import run_batched
from own_terminal_teacher import BASE, MODEL, Native, score, worlds
from train_blind_preferences import canonical, macro


def harvest(n, slots, seed_base):
    todo = [(DECKS[i % 15], seed_base + i // 15) for i in range(n)]
    env = BalatroVecEnv(slots, threads=6, **{**mh.options(), "record": True})
    core, seen = env._core, Buffers(env._core, slots)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    model, _ = load_policy(str(MODEL), env.groups, "cpu")
    current = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
    broad = BlindRanker(str(BASE / "own_blind_ranker_extended_all.pt"))
    game = np.zeros(slots, int)
    live = np.zeros(slots, np.uint8)
    seeds = np.zeros(slots, np.uint64)
    roots = [[] for _ in range(slots)]
    queue = iter(range(n))
    done = 0

    def start(free):
        live[free] = 0
        fresh = np.zeros(slots, np.uint8)
        for i, k in zip(free, queue):
            game[i], seeds[i], fresh[i] = k, todo[k][1], 1
            env.set_deck(int(i), todo[k][0], 8)
            roots[i] = []
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(seeds, fresh, *buf)

    path = BASE / "rescue_disagreement.jsonl.gz"
    tmp = path.with_suffix(".tmp.gz")
    with gzip.open(tmp, "wt") as f, gpu(), torch.no_grad():
        dev = torch.device("cuda")
        model.to(dev).eval()
        start(np.arange(slots))
        while live.any():
            on = np.flatnonzero(live)
            comp = seen.rows(live, on)
            b = [z[on] for z in buf]
            deck = [DECKS.index(todo[game[i]][0]) for i in on]
            a, p = greedy([model], dev, *b, comp)
            ca, cp = current.decide(model, b[0], b[2], b[3], comp, deck, a, p)
            ba, bp = broad.decide(model, b[0], b[2], b[3], comp, deck, a, p)
            changed = np.flatnonzero((ca != ba) | (ca != a) | np.any(cp != bp, 1) | np.any(cp != p, 1))
            candidates = {}
            for j in changed:
                if b[0][j, 1] != 1:
                    continue
                arms = [macro(ca[j], cp[j][cp[j] >= 0])]
                types = ["current"]
                for name, k, v in (("veto", a, p), ("expand", ba, bp)):
                    q = macro(k[j], v[j][v[j] >= 0])
                    if canonical(q) not in [canonical(z) for z in arms]:
                        arms.append(q)
                        types.append(name)
                if len(arms) > 1:
                    candidates[int(on[j])] = (arms, types)
            if candidates:
                idx = list(candidates)
                scripts = core.recorded_scripts(idx)
                fps = core.policy_fingerprints(np.asarray(idx, np.int64), *buf)
                for i, s, fp in zip(idx, scripts, fps, strict=True):
                    arms, types = candidates[i]
                    d, seed = todo[game[i]]
                    roots[i].append(
                        dict(
                            deck=d,
                            seed=int(seed),
                            game=int(game[i]),
                            ante=int(buf[0][i, 10]),
                            round=int(buf[0][i, 11]),
                            family="risk",
                            script=s,
                            fingerprint=[int(v) for v in fp],
                            action=arms[0][0],
                            picks=arms[0][1],
                            arms=arms,
                            types=types,
                            hands=float(buf[0][i, 13]),
                        )
                    )
            act = np.full(slots, -1, np.int32)
            picks = np.full((slots, 5), -1, np.int32)
            act[on] = ca
            picks[on] = cp
            info = core.step_active(act, picks, live, *buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal native decision")
            over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
            for i in over:
                d, seed = todo[game[i]]
                outcome = dict(
                    won=bool(info["won"][i]),
                    ante=int(info["ante"][i]),
                    terminated=bool(info["terminated"][i]),
                    truncated=bool(info["truncated"][i]),
                )
                f.write(json.dumps(dict(deck=d, seed=seed, outcome=outcome, roots=roots[i])) + "\n")
            done += len(over)
            start(over)
            if done and done % 100 < len(over):
                print(json.dumps(dict(games=done, changes=current.changed, broad=broad.changed)), flush=True)
    env.close()
    tmp.replace(path)
    print(json.dumps(dict(games=done, changes=current.changed, broad=broad.changed)), flush=True)
    return path


def sample(path, n):
    rng = np.random.default_rng(2026)
    buckets = collections.defaultdict(list)
    for line in gzip.open(path, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            family = "veto" if "veto" in r["types"] else "expand"
            buckets[r["deck"], r["ante"], family, ep["outcome"]["won"]].append(r)
    keys = list(buckets)
    rng.shuffle(keys)
    used = set()
    out = []
    for _ in range(10):
        for k in keys:
            bank = buckets[k]
            while bank:
                r = bank.pop(int(rng.integers(len(bank))))
                g = r["deck"], r["seed"]
                if g not in used:
                    used.add(g)
                    out.append(r)
                    break
            if len(out) == n:
                return out
    return out


def label(path, n, slots):
    rows = sample(path, n)
    native = Native(rows, slots)
    dev = torch.device("cuda")
    native.ranker = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
    arms = {}
    for start in range(0, len(rows), native.n):
        ids = [i for i in range(start, min(start + native.n, len(rows))) if native.ids[i] >= 0]
        if not ids:
            continue
        active = native.reset([(i, 0) for i in ids], False)
        on, b, c = native.input_rows(active)
        for j, i in enumerate(ids):
            if not native.verify(np.array([j]), [i])[0]:
                continue
            arms[i] = [macro(*a) for a in rows[i]["arms"]]
            native.public_computed[i] = tuple(x[j].copy() for x in c)
    print(json.dumps(dict(eligible=len(arms), arms=sum(map(len, arms.values())))), flush=True)
    stages = (8100, 8101)
    world_counts = (8, 16)
    all_stages = []
    for stage, count in zip(stages, world_counts, strict=True):
        model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
        model.eval()
        tasks = [(i, a, w) for i, cs in arms.items() for w in worlds(i, stage, count) for a in cs]
        all_stages.append(
            run_batched(
                f"rescue-disagreement-{stage}",
                native,
                model,
                dev,
                tasks,
                "grade",
                MODEL,
                BASE / "own_blind_ranker_extended_last.pt",
            )
        )
        del model
    native.close()
    roots = []
    gains = harms = 0
    for i, cs in arms.items():
        w = [worlds(i, s, n) for s, n in zip(stages, world_counts, strict=True)]
        d, c = [[score(z, i, a, ww) for a in cs] for z, ww in zip(all_stages, w, strict=True)]
        roots.append(
            dict(
                root=rows[i],
                actions=cs,
                types=rows[i]["types"],
                discovery=d,
                confirmation_actions=cs,
                confirmation=c,
                seeds=w[0],
                confirmation_seeds=w[1],
            )
        )
        for y in c[1:]:
            good = [(a, b) for a, b in zip(c[0], y, strict=True) if a is not None and b is not None]
            gains += sum(b[0] and not a[0] for a, b in good)
            harms += sum(a[0] and not b[0] for a, b in good)
    out = dict(roots=roots, eligible=len(arms), gains=gains, harms=harms)
    dst = BASE / "rescue_disagreement_labels.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dst)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=600)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--roots", type=int, default=180)
    p.add_argument("--seed-base", type=int, default=76300000000)
    p.add_argument("--label-only", action="store_true")
    args = p.parse_args()
    if args.games % 15:
        raise ValueError("use equal deck counts")
    cool()
    torch.set_num_threads(2)
    path = BASE / "rescue_disagreement.jsonl.gz" if args.label_only else harvest(args.games, args.slots, args.seed_base)
    label(path, args.roots, args.slots)


if __name__ == "__main__":
    main()
