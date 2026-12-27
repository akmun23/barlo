"""Published expert games (scripts of primitive moves) -> decisions of our own engine, step by step.

RESEARCH ONLY. Every decision is checked for legality and every finished game against its own script: only games our
engine replays move for move are kept.
usage: expert_games.py games.jsonl.gz first count out.npz
"""

import collections
import gzip
import itertools
import json
import sys
import time

import numpy as np
import torch
from antezero_agent.env import ACTIONS, HANDS, SEL_VERBS, BalatroVecEnv, StartPool
from antezero_agent.models import hand_select as hs
from successor_actor import LIMITS, WIDTH, exact_options

from barlo.eval import research_options

A = {k: i for i, k in enumerate(ACTIONS)}
SEL = {A[k]: v for v, k in enumerate(SEL_VERBS)}
ONE = {"select": "SELECT_BLIND", "skip": "SKIP_BLIND", "reroll_boss": "REROLL_BOSS", "cash_out": "CASH_OUT",
       "end_shop": "END_SHOP", "reroll": "REROLL", "skip_pack": "SKIP_PACK", "dbg_skip_pack": "SKIP_PACK"}
INDEXED = {"buy": "BUY", "buy_use": "BUY_USE", "redeem": "REDEEM", "open": "OPEN", "sell_joker": "SELL_JOKER",
           "sell_cons": "SELL_CONS", "use": "USE_CONS", "pick": "PICK"}
FORCED = 1 << 9


def order_after(moves):
    at = list(range(64))
    for f, t in moves:
        at.insert(t, at.pop(f))
    return at


def decision(lines, p):
    """The next decision at line p: (action, picked slots in order, next p)."""
    q, moves, kind = p, [], lines[p].split()[0]
    while kind in ("move_joker", "move_hand") and q < len(lines) and lines[q].startswith(kind):
        moves.append(tuple(map(int, lines[q].split()[1:])))
        q += 1
    at = order_after(moves)
    if kind == "move_joker":
        return A["REORDER_JOKERS"], at, q
    verb, *arg = lines[q].split()
    arg = list(map(int, arg))
    if verb in ONE:
        return A[ONE[verb]], [], q + 1
    if verb in ("play", "discard"):
        return A[verb.upper()], [at[i] for i in sorted(arg)], q + 1
    # Death turns the left card into the right one; the engine is told the right card first. The order of
    # any other card's targets changes nothing.
    return A[f"{INDEXED[verb]}_{arg[0]}"], [at[i] for i in sorted(arg[1:], reverse=True)], q + 1


def declared(hctx, hands, picks):
    """The verb that names the played hand, where the policy may pick these cards under it; else plain PLAY."""
    verb = np.array([A.get("PLAY_" + HANDS[h].upper().replace(" ", "_"), A["PLAY"]) for h in hands])
    target = torch.tensor([h if v != A["PLAY"] else -1 for h, v in zip(hands.tolist(), verb, strict=True)])
    m = hs.HandMasker(torch.from_numpy(hctx).long(), target, boss=True, ctx_host=hctx)
    chosen, ok = torch.zeros(len(hands), hs.MAX_HAND, dtype=torch.bool), torch.ones(len(hands), dtype=torch.bool)
    row, pk = torch.arange(len(hands)), torch.from_numpy(picks).long()
    # The masker counts forced cards as chosen from the start.
    forced = ((torch.from_numpy(hctx[:, :hs.MAX_HAND]).long() >> 9) & 1).bool()
    for k in range(5):
        card, _ = m.card_stop(chosen)
        slot = pk[:, k].clamp(min=0)
        more = pk[:, k] >= 0
        ok &= ~more | card[row, slot] | forced[row, slot]
        chosen[row[more], slot[more]] = True
    ok &= m.card_stop(chosen)[1]
    return np.where(ok.numpy(), verb, A["PLAY"])


def convert(rows, lanes=1000, threads=4, keep=None):
    pool, n = StartPool(), min(lanes, len(rows))
    env = BalatroVecEnv(n, threads=threads, record=True, **exact_options(research_options()))
    core, buf = env._core, (env._obs, env._sel, env._masks, env._specs, env._hctx)
    todo, why = iter(range(len(rows))), collections.Counter()
    game, live, p = np.zeros(n, int), np.zeros(n, np.uint8), [0] * n
    lines, acts, out = [None] * n, [None] * n, [None] * len(rows)

    def start(free):
        fresh = np.zeros(n, np.uint8)
        live[free] = 0
        for i, g in zip(free, todo, strict=False):
            head, *rest = [x for x in rows[g]["script"].splitlines() if x.strip()]
            game[i], lines[i], p[i], acts[i], fresh[i] = g, rest, 0, [], 1
            env.set_start(int(i), pool, pool.add(head + "\n", [0])[0], reseed=False)
        live[fresh == 1] = 1
        if fresh.any():
            core.reset_active(np.zeros(n, np.uint64), fresh, *buf)

    def stop(i, won, text):
        why[text] += 1
        out[game[i]] = (won, text, np.array(acts[i], np.int16).reshape(-1, WIDTH + 1))

    start(np.arange(n))
    while live.any():
        act, picks, bad = np.full(n, -1, np.int32), np.full((n, WIDTH), -1, np.int32), []
        for i in np.flatnonzero(live):
            text = None
            while True:
                if p[i] >= len(lines[i]):
                    text = "script ended before the game"
                    break
                a, cards, q = decision(lines[i], p[i])
                if env._masks[i, a]:
                    break
                if cards or lines[i][p[i]].startswith("move"):
                    text = f"not allowed: {ACTIONS[a]}"
                    break
                p[i] = q  # the engine already took this forced step itself
            if text:
                bad.append(i)
                stop(i, False, text)
                continue
            if a == A["REORDER_JOKERS"]:
                cards = cards[: int(env._specs[i, SEL[a], 0])]
            elif cards:
                able = int(env._specs[i, SEL[a], 2])  # leaves out what a boss forces into a discard
                cards = [c for c in cards if able >> c & 1]
            if len(cards) > (LIMITS[1] if a == A["REORDER_JOKERS"] else LIMITS[0]):
                bad.append(i)
                stop(i, False, "too many cards")
                continue
            act[i], p[i] = a, q
            picks[i, : len(cards)] = cards
            acts[i].append([a, *picks[i]])
        live[bad] = 0
        on = np.flatnonzero(live)
        hctx = env._hctx.copy()
        info = core.step_active(act, picks, live, *buf)
        plays = [i for i in on if act[i] == A["PLAY"] and info["hand_played"][i] >= 0]
        if plays:
            for i, v in zip(plays, declared(hctx[plays], info["hand_played"][plays], picks[plays]), strict=True):
                acts[i][-1][0] = int(v)
        over = (info["terminated"] | info["truncated"]).astype(bool)
        for i in on:
            if info["illegal"][i]:
                stop(i, False, f"illegal: {ACTIONS[act[i]]}")
                bad.append(i)
            elif over[i]:
                mine = [x for x in core.recorded_scripts([int(i)])[0].splitlines()[1:] if x.strip() and x != "endless"]
                same = mine[: len(lines[i])] == lines[i]
                stop(i, bool(info["won"][i]), "same script" if same else "other script")
                if keep is not None and not same:
                    keep.append((mine, lines[i]))
                bad.append(i)
        start(np.array(bad, int))
    env.close()
    return out, why


if __name__ == "__main__":
    torch.set_num_threads(1)
    source, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rows = [json.loads(x) for x in itertools.islice(gzip.open(source, "rt"), first, first + count)]
    t, odd = time.perf_counter(), []
    out, why = convert(rows, keep=odd)
    print(f"{len(rows)} games, {sum(len(x[2]) for x in out)} decisions, {time.perf_counter() - t:.0f}s;", dict(why))
    print(f"won {100 * np.mean([x[0] for x in out]):.2f}%")
    for mine, theirs in odd[:3]:
        k = next((j for j, (a, b) in enumerate(zip(mine, theirs, strict=False)) if a != b), min(len(mine), len(theirs)))
        print("first difference at", k, "of", len(theirs), "ours:", mine[max(0, k - 2):k + 6], "theirs:", theirs[max(0, k - 2):k + 6])
    print(collections.Counter(ACTIONS[a] for x in out for a in x[2][:, 0]).most_common(30))
    np.savez_compressed(sys.argv[4], k=np.array([r["k"] for r in rows]), won=np.array([x[0] for x in out]),
                        good=np.array([x[1] == "same script" for x in out]), n=np.array([len(x[2]) for x in out]),
                        acts=np.concatenate([x[2] for x in out]))
