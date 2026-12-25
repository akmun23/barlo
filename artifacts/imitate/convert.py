"""Published expert games (scripts of primitive moves) -> our environment's actions, step by step.

Every decision is checked for legality and every finished game against its own script.
usage: convert.py first count out.npz   (out: per game deck, seed, won, exact; per decision action, picks)
"""

import collections
import gzip
import json
import sys
import time

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, HANDS, SEL_VERBS, BalatroVecEnv, StartPool
from antezero_agent.models import hand_select as HS

A = {k: i for i, k in enumerate(ACTIONS)}
ONE = {
    "select": "SELECT_BLIND",
    "skip": "SKIP_BLIND",
    "reroll_boss": "REROLL_BOSS",
    "cash_out": "CASH_OUT",
    "end_shop": "END_SHOP",
    "reroll": "REROLL",
    "skip_pack": "SKIP_PACK",
    "dbg_skip_pack": "SKIP_PACK",
}
IDX = {
    "buy": "BUY",
    "buy_use": "BUY_USE",
    "redeem": "REDEEM",
    "open": "OPEN",
    "sell_joker": "SELL_JOKER",
    "sell_cons": "SELL_CONS",
    "use": "USE_CONS",
    "pick": "PICK",
}
FORCED = 1 << 9


def order_after(moves):
    at = list(range(64))
    for f, t in moves:
        at.insert(t, at.pop(f))
    return at


def decision(lines, p):
    """The next decision at line p: (action, picked slots in order incl. forced, next p)."""
    if lines[p].startswith("move_joker"):
        q, moves = p, []
        while lines[q].startswith("move_joker"):
            moves.append(tuple(map(int, lines[q].split()[1:])))
            q += 1
        return A["REORDER_JOKERS"], order_after(moves), q
    q, moves = p, []
    while lines[q].startswith("move_hand"):
        moves.append(tuple(map(int, lines[q].split()[1:])))
        q += 1
    verb, *arg = lines[q].split()
    arg = list(map(int, arg))
    at = order_after(moves)
    if verb in ONE:
        return A[ONE[verb]], [], q + 1
    if verb in ("play", "discard"):
        return A[verb.upper()], [at[i] for i in sorted(arg)], q + 1
    # Death turns the left card into the right one; the environment is told the right card first. The order of
    # any other card's targets changes nothing.
    cards = [at[i] for i in sorted(arg[1:], reverse=True)]
    return A[f"{IDX[verb]}_{arg[0]}"], cards, q + 1


def declared(hctx, hands, picks):
    """The verb that names the played hand, where the policy may pick these cards under it; else plain PLAY."""
    names = ["PLAY_" + HANDS[h].upper().replace(" ", "_") for h in hands]
    verb = np.array([A.get(k, A["PLAY"]) for k in names])
    tgt = torch.tensor([HANDS.index(HANDS[h]) if v != A["PLAY"] else -1 for h, v in zip(hands, verb)])
    m = HS.HandMasker(torch.from_numpy(hctx).long(), tgt, boss=True, ctx_host=hctx)
    chosen, ok = torch.zeros(len(hands), HS.MAX_HAND, dtype=torch.bool), torch.ones(len(hands), dtype=torch.bool)
    row, pk = torch.arange(len(hands)), torch.from_numpy(picks).long()
    for k in range(5):
        card, stop = m.card_stop(chosen)
        more = pk[:, k] >= 0
        ok &= torch.where(
            more, card[row, pk[:, k].clamp(min=0)], stop | (chosen.any(1) & ~more & (k > 0) & (pk[:, k - 1] < 0))
        )
        chosen[row[more], pk[more, k]] = True
    ok &= m.card_stop(chosen)[1]
    return np.where(ok.numpy(), verb, A["PLAY"])


def convert(rows, lanes=1000, threads=2, keep=None):
    pool, n = StartPool(), min(lanes, len(rows))
    env = BalatroVecEnv(n, threads=threads, record=True, **mh.options())
    core, buf = env._core, (env._obs, env._sel, env._masks, env._specs, env._hctx)
    todo, why = iter(range(len(rows))), collections.Counter()
    game, live, p = np.zeros(n, int), np.zeros(n, np.uint8), [0] * n
    lines, acts, out = [None] * n, [None] * n, [None] * len(rows)

    def start(free):
        fresh = np.zeros(n, np.uint8)
        live[free] = 0
        for i, g in zip(free, todo):
            head, *rest = [x for x in rows[g]["script"].splitlines() if x.strip()]
            game[i], lines[i], p[i], acts[i], fresh[i] = g, rest, 0, [], 1
            env.set_start(int(i), pool, pool.add(head + "\n", [0])[0], reseed=False)
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(np.zeros(n, np.uint64), fresh, *buf)

    def stop(i, won, text):
        why[text] += 1
        out[game[i]] = (won, text, np.array(acts[i], np.int16).reshape(-1, 6))

    start(np.arange(n))
    while live.any():
        on, act, picks, bad = np.flatnonzero(live), np.full(n, -1, np.int32), np.full((n, 5), -1, np.int32), []
        for i in on:
            text = None
            while True:
                if p[i] >= len(lines[i]):
                    text = "script ended before the game"
                    break
                a, cards, q = decision(lines[i], p[i])
                if env._masks[i, a]:
                    break
                if cards or a == A["REORDER_JOKERS"] or lines[i][p[i]].startswith("move"):
                    text = f"not allowed: {ACTIONS[a]}"
                    break
                p[i] = q  # the environment already took this forced step itself
            if text:
                bad.append(i)
                stop(i, False, text)
                continue
            if a == A["REORDER_JOKERS"]:
                v = int(env._specs[i].reshape(-1, 3)[SEL[a], 0])
                cards = cards[:v]
            elif cards:
                forced = {s for s in range(24) if env._hctx[i, s] & FORCED}
                cards = [c for c in cards if c not in forced]
            act[i], p[i] = a, q
            picks[i, : len(cards)] = cards
            acts[i].append([a, *picks[i]])
        live[bad] = 0
        on = np.flatnonzero(live)
        hctx = env._hctx.copy()
        info = core.step_active(act, picks, live, *buf)
        plays = [i for i in on if act[i] == A["PLAY"] and info["hand_played"][i] >= 0]
        if plays:
            for i, v in zip(plays, declared(hctx[plays], info["hand_played"][plays], picks[plays])):
                acts[i][-1][0] = int(v)
        over = (info["terminated"] | info["truncated"]).astype(bool)
        for i in on:
            if info["illegal"][i]:
                stop(i, False, f"illegal: {ACTIONS[act[i]]}")
                bad.append(i)
            elif over[i]:
                mine = core.recorded_scripts([int(i)])[0].splitlines()[1:]
                mine = [x for x in mine if x.strip() and x != "endless"]
                stop(i, bool(info["won"][i]), "same script" if mine[: len(lines[i])] == lines[i] else "other script")
                if keep is not None and why["other script"] <= 3 and mine[: len(lines[i])] != lines[i]:
                    keep.append((mine, lines[i]))
                bad.append(i)
        start(np.array(bad, int))
    env.close()
    return out, why


SEL = {A[k]: v for v, k in enumerate(SEL_VERBS)}
if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    rows = [
        json.loads(x)
        for k, x in enumerate(gzip.open("artifacts/upstream/games/games.jsonl.gz", "rt"))
        if first <= k < first + count
    ]
    t, odd = time.perf_counter(), []
    out, why = convert(rows, keep=odd)
    good = [x[1] == "same script" for x in out]
    print(f"{len(rows)} games, {sum(len(x[2]) for x in out)} decisions, {time.perf_counter() - t:.0f}s;", dict(why))
    print(f"won {100 * np.mean([x[0] for x in out]):.2f}%")
    for mine, theirs in odd[:2]:
        k = next((j for j, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
        print(
            "first difference at", k, "of", len(theirs), "ours:", mine[k - 2 : k + 6], "theirs:", theirs[k - 2 : k + 6]
        )
    verbs = collections.Counter(ACTIONS[a] for x in out for a in x[2][:, 0])
    print(verbs.most_common(60))
    np.savez_compressed(
        sys.argv[3],
        k=np.array([r["k"] for r in rows]),
        won=np.array([x[0] for x in out]),
        good=np.array(good),
        n=np.array([len(x[2]) for x in out]),
        acts=np.concatenate([x[2] for x in out]),
    )
