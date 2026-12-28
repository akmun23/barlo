"""Finds actions in recorded games that were pointless when they were made. RESEARCH ONLY.

Only what was already certain at that moment counts. If anything new came to light before the matter was settled (a reroll, a pack, a
hand, a new blind), the action may have been a sensible gamble and is not listed, however it turned out.
  identity  jokers "moved" into the order they already had
  undone    jokers moved, and moved back to the old order, with nothing but buying and selling in between
  resale    something bought and sold again in the same shop, with nothing but other buying and selling in between
A resale is played again without the two actions, in the same engine with the same luck. The whole state of the game (every joker with
its counters, the tags, the luck, the deck) must be the same right after the sale and again when the shop is left; only the money may
differ, and never to the advantage of the resale. So buying to feed a Campfire, for a tag or for a free slot is not listed,
nor is losing money on purpose with a Vagabond, which works at $4 or less.

Only `identity` puts the blame on one decision. The other two prove that a pair was for nothing, not which half was the mistake: the
joker may have been a good buy and the sale wrong. So they may be taken out of a game, but no single one of them may be punished.
"""

import argparse
import collections
import json
import time
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import sha

from barlo.eval import research_options

NAMES = exact.CANONICAL_ACTIONS
VERB = [n.rstrip("0123456789").rstrip("_") for n in NAMES]
ZONE = {
    "buy": "shop_jokers",
    "buy_use": "shop_jokers",
    "sell_joker": "jokers",
    "sell_cons": "consumables",
    "use": "consumables",
    "open": "shop_booster",
    "redeem": "shop_vouchers",
    "pick": "pack_cards",
}
SCHEMA = "proven-nonsense-v4"
NOTHING_NEW = {"BUY", "SELL_JOKER", "SELL_CONS", "REORDER_JOKERS"}  # after these the player knows no more than before


def scripts(env, tapes):
    """The physical steps of every action of several recorded games, played side by side."""
    core, n = env._core, len(tapes)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    live, seeds = np.zeros(env.n, np.uint8), np.zeros(env.n, np.uint64)
    for i, g in enumerate(tapes):
        env.set_deck(i, g["deck"], 8)
        live[i], seeds[i] = 1, g["seed"]
    core.reset_active(seeds, live, *buf)
    head = [s.splitlines() for s in core.recorded_scripts(list(range(n)))]
    done, out, t = [len(h) for h in head], [[] for _ in tapes], 0
    while live.any():
        on = np.flatnonzero(live)
        act, picks = np.full(env.n, -1, np.int32), np.full((env.n, exact.WIDTH), -1, np.int32)
        for i in on:
            act[i], picks[i] = tapes[i]["moves"][t][0], tapes[i]["moves"][t][1:]
        info = core.step_active(act, picks, live, *buf)
        for i, s in zip(on, core.recorded_scripts(on.tolist()), strict=True):
            lines = s.splitlines()
            out[i].append(lines[done[i] :])
            done[i] = len(lines)
            if info["illegal"][i]:
                raise RuntimeError("a recorded move is not allowed here")
        t += 1
        for i in on:
            if t == len(tapes[i]["moves"]):
                if not info["terminated"][i]:
                    raise RuntimeError("a game did not end where it should")
                live[i] = 0
    return [h[0] for h in head], out


def physical(line):
    verb, *parts = line.split()
    if verb in ("play", "discard"):
        return f"{verb} {sum(1 << int(i) for i in parts)}"
    if verb in ("use", "buy_use", "pick"):
        return f"{verb} {parts[0]} {sum(1 << int(i) for i in parts[1:])}"
    return "sell_consumable " + parts[0] if verb == "sell_cons" else line


def state(game):
    return json.loads(game.state_json())


def translate(line, was, now):
    """The same step on the same card, wherever that card lies now; None if it is not there."""
    verb, *parts = line.split()
    zone = ZONE.get(verb)
    if zone is None:
        return line
    card = was[zone][int(parts[0])]["sort_id"]
    at = [i for i, c in enumerate(now[zone]) if c["sort_id"] == card]
    return " ".join([verb, str(at[0]), *parts[1:]]) if len(at) == 1 else None


def order(game, wanted):
    """Moves the jokers into the wanted order."""
    for i, card in enumerate(wanted):
        ids = [c["sort_id"] for c in state(game)["jokers"]]
        if ids[i] != card:
            game.step_observed(f"move_joker {ids.index(card)} {i}")


def without(before, steps, skip, was, card):
    """The game `before`, gone on with `steps` but without the actions in `skip`, that bought and sold `card`; None if a later step is
    then impossible. `was(t, k)`: the recorded state before step k of action t."""
    game = before.clone()
    for t, lines in steps:
        if t in skip:
            continue
        for k, line in enumerate(lines):
            if line.startswith(("dbg_", "move_joker")):
                continue
            there = translate(line, was(t, k), state(game))
            if there is None:
                return None
            try:
                game.step_observed(physical(there))
            except RuntimeError:
                return None
        if any(line.startswith("move_joker") for line in lines):
            order(game, [c["sort_id"] for c in was(t + 1, 0)["jokers"] if c["sort_id"] != card])
    return game


def differing(here, there, spare=()):
    return ",".join(sorted(k for k in here if here[k] != there[k] and k not in spare))


def resale(a, t, end, card, games, lines, was):
    """Whether buying `card` in action a and selling it in action t was for nothing: (money lost, None) or (None, why not)."""
    skip = (a, t)
    sold = without(games[a], [(k, lines[k]) for k in range(a, t + 1)], skip, was, card)
    if sold is None:
        return None, "a step in between needs it"
    here, there = was(t + 1, 0), state(sold)
    lost = there["dollars"] - here["dollars"]
    there["shop_jokers"] = [c for c in there["shop_jokers"] if c["sort_id"] != card]  # it still lies in the shop
    if lost < 0:
        return None, "it earned money"
    if lost and any(c["key"] == "j_vagabond" for c in here["jokers"]):
        return None, "less money can help a Vagabond"
    if diff := differing(
        here, there, ("dollars", "used_jokers")
    ):  # what lies in the shop cannot be offered twice: until it is left
        return None, "it changed " + diff
    left = without(sold, [(k, lines[k]) for k in range(t + 1, end + 1)], (), was, card)
    if left is None:
        return None, "a later step needs it"
    here, there = was(end + 1, 0), state(left)
    if there["dollars"] < here["dollars"]:
        return None, "it earned money"
    if lost and any(c["key"] == "j_vagabond" for c in here["jokers"]):  # it was bought later in this shop
        return None, "less money can help a Vagabond"
    if diff := differing(here, there, ("dollars",)):
        return None, "it changed " + diff
    return lost, None


def examine(head, lines, moves):
    """[(action, kind, the action that settled it, money lost)], and how often what was looked at but not listed."""
    _, seed, _, deck, *_ = head.split()
    game, n = antezero_sim.Game(seed, deck, 8), len(moves)
    verbs = [VERB[m[0]] for m in moves]
    games, cache = [], {}
    for t in range(n):
        games.append(game.clone())
        for line in lines[t]:
            if not line.startswith("dbg_"):
                game.step_observed(physical(line))
    games.append(game)

    def was(t, k):
        if (t, k) not in cache:
            g = games[t].clone()
            for line in lines[t][:k]:
                if not line.startswith("dbg_"):
                    g.step_observed(physical(line))
            cache[t, k] = state(g)
        return cache[t, k]

    def ids(t):
        return [c["sort_id"] for c in was(t, 0)["jokers"]]

    found, why, bought = [], collections.Counter(), {}
    for t in range(n):
        if verbs[t] not in NOTHING_NEW:
            bought.clear()
        slot = int(NAMES[moves[t][0]].rsplit("_", 1)[1]) if verbs[t] in ("BUY", "SELL_JOKER", "SELL_CONS") else None
        if verbs[t] == "BUY":
            bought[was(t, 0)["shop_jokers"][slot]["sort_id"]] = t
        elif slot is not None and bought:
            card = was(t, 0)["jokers" if verbs[t] == "SELL_JOKER" else "consumables"][slot]["sort_id"]
            if card in bought:
                a, end = bought.pop(card), next((c for c in range(t, n) if verbs[c] == "END_SHOP"), None)
                lost, reason = (
                    resale(a, t, end, card, games, lines, was) if end is not None else (None, "the shop was not left")
                )
                if reason is None:
                    found.append((a, "resale", t, lost))
                else:
                    why["resale: " + reason] += 1
        elif verbs[t] == "REORDER_JOKERS":
            if ids(t) == ids(t + 1):
                found.append((t, "identity", t, 0))
                continue
            u = t + 1
            while (
                u < n and verbs[u] in NOTHING_NEW and verbs[u] != "REORDER_JOKERS"
            ):  # with a third move no two of them are a pair
                u += 1
            if u < n and verbs[u] == "REORDER_JOKERS" and ids(u + 1) == ids(t):
                found.append((t, "undone", u, 0))
            else:
                why["reorder: kept"] += 1
    return sorted(found), why


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--games", type=int, help="only the first so many games")
    args = p.parse_args()
    with np.load(args.source) as z:
        head, index, won, n, moves = json.loads(str(z["head"])), z["index"], z["won"], z["n"], z["moves"]
    native = exact.native_binary_sha(antezero_sim)
    if head["native"] != native or head["stake"] != 8:
        raise ValueError("the games were recorded with another engine")
    off, begin = np.r_[0, np.cumsum(n)], time.monotonic()
    rows, counts, failed = [], collections.Counter(), []
    total = min(len(index), args.games or len(index))
    env = BalatroVecEnv(16, threads=1, **exact.exact_options({**research_options(), "record": True}))
    try:
        for s in range(0, total, 16):
            tapes = [
                dict(
                    seed=head["first"] + int(index[i]),
                    deck=DECKS[(head["first"] + int(index[i])) % len(DECKS)],
                    moves=moves[off[i] : off[i + 1]],
                )
                for i in range(s, min(s + 16, total))
            ]
            for j, (h, lines) in enumerate(zip(*scripts(env, tapes), strict=True)):
                try:
                    found, why = examine(h, lines, tapes[j]["moves"])
                except (RuntimeError, ValueError, KeyError, IndexError) as e:
                    failed.append((s + j, repr(e)[:200]))
                    continue
                counts.update(why)
                counts.update(kind for _, kind, *_ in found)
                rows.append(dict(row=s + j, won=bool(won[s + j]), found=found))
    finally:
        env.close()
    counts["moves"] = int(off[total])
    out = dict(
        schema=SCHEMA,
        native=native,
        source=str(args.source),
        source_sha=sha(args.source),
        games=total,
        counts=counts,
        failed=failed,
        rows=rows,
        complete=True,
        seconds=round(time.monotonic() - begin, 1),
    )
    part = args.out.with_suffix(".part")
    part.write_text(json.dumps(out, separators=(",", ":")))
    part.replace(args.out)
    print(args.source, total, "games,", len(failed), "failed,", out["seconds"], "s", dict(counts), flush=True)


if __name__ == "__main__":
    main()
