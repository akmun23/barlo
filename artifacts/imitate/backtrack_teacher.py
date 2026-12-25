"""Automatic counterfactual recovery of our own failed full games.

The original seed is used only for offline discovery. Successful alternatives
must independently beat the incumbent under freshly resampled public-consistent
futures before becoming training labels. Preserve useful improved trajectories
even if another deviation is required to win the original seed.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import time
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, BalatroVecEnv
from computed import Buffers, choose, forward, greedy, load_policy, on_device
from imitate import cool, gpu
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, action_cards, action_index, score, worlds
from puzzle_rollout_compute import action_logp


def parse(line):
    tokens = line.split()
    if not tokens:
        return None
    kind, *parts = tokens
    try:
        args = tuple(map(int, parts))
    except ValueError:
        return None
    plain = {
        "select": "SELECT_BLIND",
        "skip": "SKIP_BLIND",
        "end_shop": "END_SHOP",
        "reroll": "REROLL",
        "reroll_boss": "REROLL_BOSS",
        "skip_pack": "SKIP_PACK",
        "play": "PLAY",
        "discard": "DISCARD",
    }
    indexed = {
        "buy": "BUY_",
        "buy_use": "BUY_USE_",
        "sell_joker": "SELL_JOKER_",
        "sell_cons": "SELL_CONS_",
        "redeem": "REDEEM_",
        "open": "OPEN_",
        "pick": "PICK_",
        "use_cons": "USE_CONS_",
    }
    if kind in plain:
        name = plain[kind]
        p = args if kind in ("play", "discard") else ()
    elif kind in indexed and args:
        name = indexed[kind] + str(args[0])
        p = args[1:] if kind in ("use_cons", "pick", "buy_use") else ()
    else:
        return None
    if name not in ACTIONS or len(p) > 5:
        return None
    return ACTIONS.index(name), p


def points(script):
    ops = [s.split("#")[0].strip() for s in script.splitlines() if s.split("#")[0].strip()]
    out = []
    for i, line in enumerate(ops[1:], 1):
        m = parse(line)
        if m is not None:
            out.append(dict(script="\n".join(ops[:i]) + "\n", original=m, position=i, command=line))
    return out


def choose_backpoints(script):
    p = points(script)
    if not p:
        return []
    # Spread early probes across the entire trajectory instead of exhausting
    # almost identical last-hand states. Then revisit intervening regions.
    idx = []

    def add(i):
        if i is not None and i not in idx:
            idx.append(i)

    def previous_shop(i):
        return next(
            (
                j
                for j in range(i, -1, -1)
                if ACTIONS[p[j]["original"][0]].startswith(
                    ("BUY", "SELL", "REROLL", "END_SHOP", "REDEEM", "OPEN", "PICK")
                )
            ),
            None,
        )

    def previous_blind(i):
        return next(
            (j for j in range(i, -1, -1) if ACTIONS[p[j]["original"][0]] in ("SELECT_BLIND", "SKIP_BLIND")), None
        )

    last = len(p) - 1
    add(last)
    add(previous_blind(last))
    add(previous_shop(last))
    for frac in (0.75, 0.5, 0.25, 0.1):
        i = int(last * frac)
        add(previous_shop(i))
        add(previous_blind(i))
        add(i)
    add(0)
    for gap in (1, 3, 7, 15, 31, 63, 127, 255, 511):
        i = max(0, last - gap)
        add(i)
        add(previous_shop(i))
    # No proof of impossibility from this ranking: all remaining earlier
    # decisions are retained on the frontier for continued search.
    for i in range(last, -1, -1):
        add(i)
    return [p[i] for i in idx]


def digest(script):
    return hashlib.sha256(script.encode()).hexdigest()


def next_points(game, n):
    paths = [game["points"]] + [choose_backpoints(v["script"]) for v in game["beam"]]
    result = []
    # One original earlier point plus diverse promising alternative paths.
    for _ in range(n):
        for path in paths:
            r = next((r for r in path if digest(r["script"]) not in game["tried"]), None)
            if r is not None:
                game["tried"].add(digest(r["script"]))
                result.append(r)
                if len(result) == n:
                    return result
    return result


def source_games(n, seed):
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for line in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt"):
        ep = json.loads(line)
        if ep["outcome"]["terminated"] and not ep["outcome"]["won"]:
            by[ep["deck"], ep["outcome"]["ante"]].append(ep)
    keys = list(by)
    rng.shuffle(keys)
    out = []
    for _ in range(8):
        for k in keys:
            if by[k]:
                j = int(rng.integers(len(by[k])))
                e = by[k].pop(j)
                e["points"] = choose_backpoints(e["final_script"])
                e["solved"] = False
                e["seed_solved"] = False
                e["tried"] = set()
                e["beam"] = []
                out.append(e)
            if len(out) == n:
                return out
    return out


class BacktrackNative(Native):
    def __init__(self, rows, slots):
        super().__init__(rows, slots)
        self.env.close()
        self.env = BalatroVecEnv(slots, threads=6, **{**mh.options(), "record": True})
        self.core = self.env._core
        self.buf = (self.env._obs, self.env._sel, self.env._masks, self.env._specs, self.env._hctx)
        self.computed = Buffers(self.core, slots)

    @torch.no_grad()
    def proposals(self, model, dev):
        res = {}
        vmap = model.sel_vmap.cpu().numpy()
        discard = ACTIONS.index("DISCARD")
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 0) for i in inds], False)
            on, b, c = self.input_rows(active)
            obs, sel, mask, spec, hctx = b
            ga, gp = greedy([model], dev, *b, c)
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            cc = on_device(dev, c, hctx)
            o = forward(model, x, obs, cc, amp=False)
            logs = action_logp(model, o[0], o[3].float(), torch.from_numpy(mask).to(dev).bool()).cpu().numpy()
            vi = int(vmap[discard])
            ss = torch.from_numpy(spec[:, vi]).to(dev).long()
            r = torch.from_numpy(np.flatnonzero(mask[:, discard] & (spec[:, vi, 1] > 0))).to(dev)
            disc = {}
            if len(r):
                hc = torch.from_numpy(hctx).to(dev).long()
                for _ in range(3):
                    pk, _ = choose(
                        [model],
                        [1.0],
                        [o],
                        cc,
                        r,
                        torch.full_like(r, discard),
                        torch.full_like(r, vi),
                        ss[r, 0],
                        ss[r, 1],
                        ss[r, 2],
                        hc[r],
                        hctx,
                        sample=True,
                    )
                    for j, p in zip(r.cpu().numpy(), pk.cpu().numpy(), strict=True):
                        disc.setdefault(int(j), []).append(tuple(int(k) for k in p if k >= 0))
            fp = self.core.policy_fingerprints(on.astype(np.int64), *self.buf)
            for j, i in enumerate(inds):
                rec = self.rows[i]
                base = (int(ga[j]), tuple(int(p) for p in gp[j] if p >= 0))
                original = rec.get("original", base)
                original = (int(original[0]), tuple(original[1]))
                rec["recorded_move_replayable"] = allowed(*original, mask[j], spec[j], vmap)
                if not rec["recorded_move_replayable"]:
                    original = base
                if not allowed(*original, mask[j], spec[j], vmap):
                    continue
                arms = [original]

                def add(a, p):
                    arm = (int(a), tuple(p))
                    if allowed(*arm, mask[j], spec[j], vmap) and arm not in arms:
                        arms.append(arm)

                add(*base)
                if obs[j, 1] == 1:
                    plays, values = c[2][j], c[3][j]
                    ranked = sorted(
                        (k for k, m in enumerate(plays) if m > 0),
                        key=lambda k: (values[k, 1], values[k, 0]),
                        reverse=True,
                    )
                    for k in ranked[:3]:
                        cards = tuple(i for i in range(24) if int(plays[k]) & (1 << i))
                        add(ACTIONS.index("PLAY"), cards)
                    for p in disc.get(j, []):
                        add(discard, p)
                # All direct legal alternatives, ranked by our policy; include exit
                # and the best visible item effect as diversity proposals.
                direct = [int(a) for a in np.flatnonzero(mask[j]) if allowed(int(a), (), mask[j], spec[j], vmap)]
                direct.sort(key=lambda a: logs[j, a], reverse=True)
                for a in direct:
                    if ACTIONS[a] in ("END_SHOP", "SELECT_BLIND", "SKIP_BLIND"):
                        add(a, ())
                for a in direct[:3]:
                    add(a, ())
                buy = sorted(
                    (a for a in direct if ACTIONS[a].startswith("BUY_") and ACTIONS[a][4:].isdigit()),
                    key=lambda a: c[1][j, 54 + int(ACTIONS[a][4:]), 0],
                    reverse=True,
                )
                if buy:
                    add(buy[0], ())
                if len(arms) > 1:
                    res[i] = arms[:6]
                    rec["fingerprint"] = [int(v) for v in fp[j]]
                    rec["ante"] = int(obs[j, 10])
                    rec["round"] = int(obs[j, 11])
                    rec["action"] = original[0]
                    rec["picks"] = list(original[1])
                    self.public_computed[i] = tuple(arr[j].copy() for arr in c)
        return res

    @torch.no_grad()
    def exact(self, model, dev, tasks):
        results = {}
        for start in range(0, len(tasks), self.n):
            batch = tasks[start : start + self.n]
            active = self.reset([(i, 0) for i, _ in batch], False)
            on, b, c = self.input_rows(active)
            valid = self.verify(on, [i for i, _ in batch])
            for j, (i, a) in enumerate(batch):
                if (
                    not valid[j]
                    or not b[2][j, action_index(a)]
                    or not all(np.array_equal(z[j], ref) for z, ref in zip(c, self.public_computed[i], strict=True))
                ):
                    active[j] = 0
                    results[i, a] = None
            first = True
            while active.any():
                on = np.flatnonzero(active)
                act = np.full(self.n, -1, np.int32)
                picks = np.full((self.n, 5), -1, np.int32)
                if first:
                    act[on] = [action_index(batch[j][1]) for j in on]
                    for j in on:
                        cards = action_cards(batch[j][1])
                        picks[j, : len(cards)] = cards
                else:
                    comp = self.computed.rows(active, on)
                    act[on], picks[on] = greedy([model], dev, *(a[on] for a in self.buf), comp)
                info = self.core.step_active(act, picks, active, *self.buf)
                bad = on[info["illegal"][on].astype(bool)]
                if len(bad):
                    if not first:
                        raise RuntimeError("continuation illegal")
                    for j in bad:
                        results[batch[j]] = None
                    active[bad] = 0
                    on = on[~info["illegal"][on].astype(bool)]
                over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                scripts = self.core.recorded_scripts(over.tolist()) if len(over) else []
                for j, script in zip(over, scripts, strict=True):
                    results[batch[j]] = (
                        None
                        if info["truncated"][j]
                        else dict(
                            won=bool(info["won"][j]),
                            ante=int(info["ante"][j]),
                            round=int(self.buf[0][j, 11]),
                            script=script,
                        )
                    )
                active[over] = 0
                first = False
        return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=30)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--roots-per-round", type=int, default=2)
    p.add_argument("--confirm", type=int, default=10)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--resume", default=None)
    p.add_argument("--out", default=str(BASE / "own_backtrack.json"))
    args = p.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    cool()
    dest = Path(args.out)
    if args.resume:
        old = json.loads(Path(args.resume).read_text())
        games = []
        for j, e in enumerate(old["frontier"]):
            e["seed_solved"] = e.get("seed_solved", e["solved"])
            e["solved"] = any(w["root"]["game"] == j and w.get("plus", 0) >= w.get("minus", 0) + 2 for w in old["wins"])
            e["points"] = choose_backpoints(e["final_script"])
            e["tried"] = set(e["tried"])
            games.append(e)
        records, wins, branch_count = old["records"], old["wins"], old["exact_branches"]
        offset = int(old["level"]) + 1
        args.seed = int(old["args"]["seed"])
    else:
        games = source_games(args.games, args.seed)
        records = []
        wins = []
        branch_count = 0
        offset = 0
    dev = torch.device("cuda")
    for level in range(offset, offset + args.rounds):
        rows = []
        for j, e in enumerate(games):
            if e["solved"]:
                continue
            for candidate in next_points(e, args.roots_per_round):
                rows.append({**candidate, "game": j, "seed": e["seed"], "deck": e["deck"]})
        if not rows:
            break
        native = BacktrackNative(rows, args.slots)
        with gpu():
            model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
            model.eval()
            arms = native.proposals(model, dev)
            todo = [(i, a) for i, cs in arms.items() for a in cs]
            exact = native.exact(model, dev, todo)
            branch_count += len(todo)
            finalist = {}
            for i, cs in arms.items():
                root = rows[i]
                e = games[root["game"]]
                values = [exact.get((i, a)) for a in cs]
                if not values[0]:
                    continue
                if values[0]["won"]:
                    e["seed_solved"] = True
                    records.append(dict(level=level, root=root, actions=cs, baseline_recovered=True))
                    continue
                good = [k for k in range(1, len(cs)) if values[k] is not None and values[k]["won"]]
                if good:
                    finalist[i] = [cs[0]] + [cs[k] for k in good[:2]]
                    e["seed_solved"] = True
                    for k in good[:2]:
                        wins.append(
                            dict(
                                level=level,
                                root_index=i,
                                root=root,
                                actions=[cs[0], cs[k]],
                                winning_script=values[k]["script"],
                                original_lost_ante=e["outcome"]["ante"],
                            )
                        )
                else:
                    ranked = sorted(
                        (k for k in range(1, len(cs)) if values[k] is not None),
                        key=lambda k: (values[k]["ante"], values[k]["round"]),
                        reverse=True,
                    )
                    # Preserve a diverse frontier even if a new path only ties the
                    # original terminal depth; a later branch can escape that basin.
                    for k in ranked[:2]:
                        v = values[k]
                        if v["script"] != e["final_script"] and not any(b["script"] == v["script"] for b in e["beam"]):
                            e["beam"].append(dict(ante=v["ante"], round=v["round"], script=v["script"]))
                    e["beam"].sort(key=lambda b: (b["ante"], b["round"]), reverse=True)
                    e["beam"] = e["beam"][:3]
                records.append(
                    dict(
                        level=level,
                        root=root,
                        actions=cs,
                        outcomes=[None if v is None else {k: w for k, w in v.items() if k != "script"} for v in values],
                    )
                )
            todo = [
                (i, a, w)
                for i, cs in finalist.items()
                for w in worlds(i, args.seed * 20 + level, args.confirm)
                for a in cs
            ]
            confirmed = native.grade(model, dev, todo)
            for z in wins:
                if z["level"] != level:
                    continue
                i = z["root_index"]
                w = worlds(i, args.seed * 20 + level, args.confirm)
                x, y = [score(confirmed, i, a, w) for a in z["actions"]]
                z["confirmation"] = [x, y]
                z["confirmation_seeds"] = w
                if not any(v is None for v in x + y):
                    z["plus"] = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
                    z["minus"] = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
                    if z["plus"] >= z["minus"] + 2:
                        games[z["root"]["game"]]["solved"] = True
            native.close()
            del model
            torch.cuda.empty_cache()
        frontier = [
            dict(
                deck=e["deck"],
                seed=e["seed"],
                outcome=e["outcome"],
                final_script=e["final_script"],
                solved=e["solved"],
                seed_solved=e["seed_solved"],
                tried=sorted(e["tried"]),
                beam=e["beam"],
            )
            for e in games
        ]
        out = dict(
            args=vars(args),
            sources=len(games),
            forced_wins=len(wins),
            forced_win_games=len({z["root"]["game"] for z in wins}),
            solved=sum(e["seed_solved"] for e in games),
            confirmed_games=sum(e["solved"] for e in games),
            exact_branches=branch_count,
            level=level,
            confirmed_gains=sum(z.get("plus", 0) for z in wins),
            confirmed_harms=sum(z.get("minus", 0) for z in wins),
            seconds=time.monotonic() - t0,
            wins=wins,
            records=records,
            frontier=frontier,
        )
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(dest)
        print(json.dumps({k: v for k, v in out.items() if k not in ("wins", "records", "frontier")}), flush=True)
    # The frontier is durable; the next run can resume exactly without a fixed terminal search cutoff.


if __name__ == "__main__":
    main()
