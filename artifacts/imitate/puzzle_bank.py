"""Collect decisions about every item of the game, at every ante. RESEARCH ONLY.

Positions come from legal games only, so each can be replayed and its hidden
cards redrawn. In half of the games the model plays alone. In the others it is
made to go after a few items: it buys, picks, redeems, opens or skips for them,
rerolls while it can afford to and does not sell them. That only decides which
positions are reached, for instance builds the model would never try itself. No
such move is a lesson: `label_batch.py --bank` finds the better move by playing
all of them out.

A cell is one item in one role at one ante, such as `play:j_baron@6`: holding
Baron while choosing a hand in ante 6. Every decision of every game with more
than one legal move is kept, whatever cells it is about. `ordered` puts the
cells least covered so far first, so labelling can go on for as long as wanted.
"""
import argparse
import collections
import gzip
import heapq
import json
import time
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import label_batch as lb
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, IDS, BalatroVecEnv
from label_journal import sha

NAME = {k: {v + 1: n for n, v in d.items()} for k, d in IDS.items()}
VOUCHERS = antezero_sim.balatro_voucher_keys()
GROUPS = {name: (at, rows, cols) for name, at, rows, cols in antezero_sim.balatro_obs_layout()[0]}
PHASE = {state: kind for kind, states in lb.PHASES.items() for state in states}
ZONES = {"BUY": "shop", "BUY_USE": "shop", "REDEEM": "vouchers", "OPEN": "boosters", "PICK": "pack"}
SLOTS = {a: (ZONES[n.rsplit("_", 1)[0]], int(n.rsplit("_", 1)[1])) for a, n in enumerate(lb.NAMES) if n.rsplit("_", 1)[0] in ZONES}
SELL = {a: int(n.rsplit("_", 1)[1]) for a, n in enumerate(lb.NAMES) if n.startswith("SELL_JOKER_")}
USE = {a: int(n.rsplit("_", 1)[1]) for a, n in enumerate(lb.NAMES) if n.startswith("USE_CONS_")}
SKIP, REROLL, LEAVE = (lb.NAMES.index(n) for n in ("SKIP_BLIND", "REROLL", "END_SHOP"))
#: Items that only work together; a game goes after all of one line.
BUILDS = [("j_" + " j_".join(line.split())).split() for line in """baron mime shoot_the_moon raised_fist
blueprint brainstorm hologram dna certificate
photograph hanging_chad pareidolia sock_and_buskin smiley scary_face
steel_joker mime drivers_license vampire midas_mask golden ticket
four_fingers shortcut runner crazy order tribe
smeared flower_pot seeing_double blackboard ancient bloodstone
fibonacci hack walkie_talkie even_steven odd_todd scholar wee
constellation astronomer satellite fortune_teller cartomancer hallucination
ride_the_bus green_joker trousers square supernova card_sharp
campfire swashbuckler egg gift madness ceremonial
baseball cavendish gros_michel abstract stencil riff_raff
lucky_cat oops business reserved_parking space 8_ball
bull bootstraps to_the_moon rocket golden cloud_9
castle hit_the_road yorick mail faceless trading burnt merry_andy drunkard
stone marble erosion glass hiker obelisk
acrobat dusk selzer hanging_chad loyalty_card mystic_summit burglar""".splitlines()]


def pack_kind(key):
    """`p_arcana_mega`: variants of a pack differ only in their picture."""
    return key.rsplit("_", 1)[0]


def shown(obs, zone):
    """(slot, item key, row) of every face-up card of a zone."""
    at, rows, cols = GROUPS[zone]
    table = obs[at : at + rows * cols].reshape(rows, cols)
    return [(k, NAME["center"][int(r[1])], r) for k, r in enumerate(table) if r[0] and not r[7]]


def cells(obs, deck):
    """What this decision is about, or nothing in a phase without real choices."""
    kind = PHASE.get(int(obs[:10].argmax()))
    if kind is None:
        return set()
    out = {f"{kind}:{deck}"}
    out |= {f"{kind}:{key}" for _, key, _ in shown(obs, "jokers")}
    out |= {f"held in {kind}:{key}" for _, key, _ in shown(obs, "consumables")}
    if kind == "shop":
        out |= {f"offered:{key}" for zone in ("shop", "vouchers") for _, key, _ in shown(obs, zone) if key[:2] in ("j_", "c_", "v_") and key != "c_base"}
        out |= {f"offered:{pack_kind(key)}" for _, key, _ in shown(obs, "boosters")}
        at = GROUPS["round_ctx"][0] + 46
        out |= {f"redeemed:{key}" for key, yes in zip(VOUCHERS, obs[at : at + len(VOUCHERS)], strict=True) if yes}
    if kind == "pack":
        out |= {f"in pack:{key}" for _, key, _ in shown(obs, "pack") if key != "c_base"}
    if kind == "blind":
        out.add(f"next:{NAME['blind'][int(obs[27])]}")
        tag = int(obs[GROUPS["blind_tags"][0] + int(obs[26]) - 1]) if 1 <= obs[26] <= 2 else 0
        if tag:
            out.add(f"offered:{NAME['tag'][tag]}")
    if kind == "play":
        if obs[18]:
            out.add(f"against:{NAME['blind'][int(obs[17])]}")
        for _, key, row in shown(obs, "hand"):
            out |= {f"in hand:{name}" for name in (key, f"edition {int(row[4])}", f"seal {int(row[5])}") if name not in ("c_base", "edition 0", "seal 0")}
    ante = int(obs[10])
    return {f"{cell}@{ante}" for cell in out} if 1 <= ante <= 8 else set()


def everything():
    """Every item in every role it has, without the ante."""
    # The shop never sells a legendary Joker, and The Soul and Black Hole are used straight from the pack.
    never = {f"offered:j_{k}" for k in "caino triboulet yorick chicot perkeo".split()}
    never |= {f"held in {kind}:c_{k}" for kind in ("play", "shop") for k in ("soul", "black_hole")}
    centers = [c[0] for c in antezero_sim.centers()]
    jokers, cards = ([c for c in centers if c.startswith(p)] for p in ("j_", "c_"))
    cards = [c for c in cards if c != "c_base"]
    out = {f"{role}:{k}" for role in ("play", "shop", "offered") for k in jokers}
    out |= {f"{role}:{k}" for role in ("held in play", "held in shop", "in pack") for k in cards}
    out |= {f"{role}:{v}" for role in ("offered", "redeemed") for v in VOUCHERS}
    out |= {f"offered:{pack_kind(c)}" for c in centers if c.startswith("p_")}
    out |= {f"in hand:{c}" for c in centers if c.startswith("m_")}
    out |= {f"in hand:edition {k}" for k in range(1, 4)} | {f"in hand:seal {k}" for k in range(1, 5)}
    out |= {f"offered:{t}" for t in IDS["tag"]}
    out |= {f"against:{b}" for b in IDS["blind"] if b not in ("bl_small", "bl_big")}
    return (out | {f"{kind}:{deck}" for kind in ("play", "shop", "blind") for deck in DECKS}) - never


def wishes(rng, short):
    """Items for one game to go after: a build that works together and items still short."""
    pool = sorted({cell.split(":")[1] for cell in short})
    drawn = [pool[k] for k in rng.permutation(len(pool))[:12]]
    return {*BUILDS[rng.integers(len(BUILDS))], *drawn, "c_soul"}


def pursue(obs, mask, spec, wish, move, rng):
    """The move that gets the game closer to a wished item, else the model's own."""
    phase, money = PHASE.get(int(obs[:10].argmax())), float(obs[12])
    if phase == "blind":
        tag = int(obs[GROUPS["blind_tags"][0] + int(obs[26]) - 1]) if 1 <= obs[26] <= 2 else 0
        return SKIP if tag and mask[SKIP] and NAME["tag"][tag] in wish else move
    owned = {k: key for k, key, _ in shown(obs, "jokers")}
    if phase in ("shop", "pack"):
        for a, (zone, slot) in SLOTS.items():
            if zone == "shop" and lb.NAMES[a].startswith("BUY_USE"):
                continue
            key = next((key for k, key, _ in shown(obs, zone) if k == slot), "")
            named = pack_kind(key) if key.startswith("p_") else key
            if named not in wish:
                continue
            if mask[a]:
                selector = lb.VMAP[a]
                if selector < 0 or spec[selector][0] <= 0:
                    return a
            elif key.startswith("j_"):
                spare = [s for s, k in SELL.items() if mask[s] and owned.get(k, key) not in wish]
                row = next(r for k, _, r in shown(obs, zone) if k == slot)
                if spare and len(owned) >= obs[21] and (phase == "pack" or money >= row[9]):
                    return spare[0]
        if phase == "shop" and mask[REROLL] and money - obs[23] >= 8 and rng.random() < .6:
            return REROLL
    held = {k: key for k, key, _ in shown(obs, "consumables")}
    if mask[LEAVE] and (owned.get(SELL.get(move)) in wish or held.get(USE.get(move)) in wish):
        return LEAVE
    return move


@torch.no_grad()
def collect(model, dev, games, base, write, lanes=128):
    """Calls `write` with every finished game: its script and all decisions in it. Returns the count of every cell."""
    env = BalatroVecEnv(lanes, threads=6, **exact.exact_options({**mh.options(), "record": True}))
    core, seen = env._core, exact.Buffers(env._core, lanes)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    rng, have, every = np.random.default_rng(base), collections.Counter(), everything()
    live, queue, game, wish = np.zeros(lanes, np.uint8), iter(range(games)), [None] * lanes, [None] * lanes
    ended = 0

    def finish(lane):
        nonlocal ended
        live[lane] = 0
        ended += 1
        if game[lane]["decisions"]:
            write(game[lane])
        if ended % 100 == 0:
            print(f"  {ended} games, {sum(have[f'{c}@{x}'] > 0 for c in every for x in range(1, 9))} cells", flush=True)

    while True:
        fresh = np.zeros(lanes, np.uint8)
        for lane, g in zip(np.flatnonzero(live == 0), queue):
            deck = DECKS[g % len(DECKS)]
            env.set_deck(int(lane), deck, 8)
            few = sorted(every, key=lambda c: (sum(have[f"{c}@{a}"] for a in range(1, 9)), c))[:len(every) // 4]
            fresh[lane], wish[lane] = 1, wishes(rng, few) if g // len(DECKS) % 2 else None
            game[lane] = dict(seed=base + g, deck=deck, pursued=wish[lane] is not None, script="", decisions=[])
        if fresh.any():
            core.reset_active(np.asarray([g["seed"] if g else 0 for g in game], np.uint64), fresh, *buf)
            live |= fresh
        if not live.any():
            env.close()
            return have
        on = np.flatnonzero(live)
        b = [z[on] for z in buf]
        try:
            packet = seen.rows(live, on)
        except exact.UnsupportedPublicEvidence as e:
            for lane in {i for i, _ in e.details}:
                finish(lane)
            continue
        a, p = lb.numpy_moves(exact.actor(model, dev, *b, packet))
        scripts = core.recorded_scripts(on.tolist())
        prints = core.policy_fingerprints(on.astype(np.int64), *buf)
        for j, i in enumerate(on):
            now = cells(b[0][j], game[i]["deck"])
            if now and b[2][j].sum() >= 2:
                if not scripts[j].startswith(game[i]["script"]):
                    raise RuntimeError("a game's record changed its past")
                have.update(now)
                game[i]["script"] = scripts[j]
                game[i]["decisions"].append(dict(length=len(scripts[j]), cells=sorted(now), **lb.root_at(b, a, p, packet, prints, j)))
            if wish[i] is not None:
                move = pursue(b[0][j], b[2][j], b[3][j], wish[i], int(a[j]), rng)
                if move != a[j]:
                    a[j], p[j] = move, -1
        act, picks = np.full(lanes, -1, np.int32), np.full_like(env._cards, -1)
        act[on], picks[on] = a, p
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError(f"illegal move {[lb.NAMES[act[i]] for i in on if info['illegal'][i]]}")
        for lane in np.flatnonzero((info["terminated"] | info["truncated"]).astype(bool) & (live == 1)):
            finish(lane)


def read(path):
    """(header, all decisions) of a bank, each decision ready to be replayed."""
    with gzip.open(path, "rt") as f:
        head, *games = map(json.loads, f)
    return head, [dict(d, script=g["script"][:d["length"]], kind=PHASE[d["state"]], **{k: g[k] for k in ("seed", "deck", "pursued")})
                  for g in games for d in g["decisions"]]


def ordered(roots):
    """All decisions, each time the one whose cells were covered least by those before it."""
    parts, done = [r["cells"] for r in roots], collections.Counter()
    worth = lambda i: sum(1 / (1 + done[c]) ** 2 for c in parts[i])  # noqa: E731
    heap = [(-float(len(cs)), i) for i, cs in enumerate(parts)]
    heapq.heapify(heap)
    while heap:
        _, i = heapq.heappop(heap)
        now = worth(i)
        if heap and now < -heap[0][0]:
            heapq.heappush(heap, (-now, i))
            continue
        done.update(parts[i])
        yield roots[i]


def report(have):
    """Lines naming what the bank holds and lacks."""
    every, at = everything(), collections.Counter()
    for cell, n in have.items():
        if n and cell.split("@")[0] in every:
            at[cell.split("@")[0]] += 1
    never = sorted(c for c in every if not at[c])
    return [f"{len(every) - len(never)} of {len(every)} item roles seen, {sum(at.values())} of {8 * len(every)} with ante",
            f"never seen: {never}", f"roles by number of antes seen: {dict(sorted(collections.Counter(at[c] for c in every).items()))}"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=600)
    p.add_argument("--seed-base", type=int, default=94_100_000_000)
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.monotonic()
    native = sha(next(Path(antezero_sim.__file__).parent.glob("*.so")))
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    model = exact.load_successor(args.model, probe.groups, antezero_sim, exact.native_receipt_fields(native), dev)[0].eval()
    probe.close()
    kept = 0

    with gzip.open(args.out, "wt") as f:
        def write(game):
            nonlocal kept
            kept += len(game["decisions"])
            f.write(json.dumps(game) + "\n")

        f.write(json.dumps(dict(native=native, model=sha(args.model), stake=8, seed_base=args.seed_base, games=args.games)) + "\n")
        have = collect(model, dev, args.games, args.seed_base, write)
    print(f"{kept} decisions from {args.games} games, {time.monotonic() - t0:.0f}s", *report(have), sep="\n")


if __name__ == "__main__":
    main()
