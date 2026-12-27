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
import itertools
import json
import sys
import tempfile
import time
import zlib
from pathlib import Path

import antezero_sim
import label_batch as lb
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, IDS, BalatroVecEnv
from computed import sha
from short_contract import SOURCE_SCHEMA, check_header, check_source

from barlo.eval import research_options

NAME = {k: {v + 1: n for n, v in d.items()} for k, d in IDS.items()}
VOUCHERS = antezero_sim.balatro_voucher_keys()
GROUPS = {name: (at, rows, cols) for name, at, rows, cols in antezero_sim.balatro_obs_layout()[0]}
PHASE = {state: kind for kind, states in lb.PHASES.items() for state in states}
ZONES = {"BUY": "shop", "BUY_USE": "shop", "REDEEM": "vouchers", "OPEN": "boosters", "PICK": "pack"}
SLOTS = {a: (ZONES[n.rsplit("_", 1)[0]], int(n.rsplit("_", 1)[1])) for a, n in enumerate(lb.NAMES) if n.rsplit("_", 1)[0] in ZONES}
SELL = {a: int(n.rsplit("_", 1)[1]) for a, n in enumerate(lb.NAMES) if n.startswith("SELL_JOKER_")}
USE = {a: int(n.rsplit("_", 1)[1]) for a, n in enumerate(lb.NAMES) if n.startswith("USE_CONS_")}
PLAY, DISCARD, SKIP, REROLL, LEAVE = (lb.NAMES.index(n) for n in ("PLAY", "DISCARD", "SKIP_BLIND", "REROLL", "END_SHOP"))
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


#: Vouchers that are only sold once the first of the pair is redeemed.
FIRST = dict(p.split(":") for p in """overstock_plus:overstock_norm liquidation:clearance_sale glow_up:hone reroll_glut:reroll_surplus
omen_globe:crystal_ball observatory:telescope nacho_tong:grabber recyclomancy:wasteful tarot_tycoon:tarot_merchant
planet_tycoon:planet_merchant money_tree:seed_money antimatter:blank illusion:magic_trick petroglyph:hieroglyph
retcon:directors_cut palette:paint_brush""".split())
#: Planets that are only offered once their hand was played: copies of each card needed of one rank, then of another.
SECRET = {"c_planet_x": (5, 0, False), "c_ceres": (3, 2, True), "c_eris": (5, 0, True)}
#: What turns a deck into copies of few cards.
COPIES = "c_ouija c_sigil c_cryptid c_death c_strength c_hanged_man j_dna j_certificate p_spectral_normal p_spectral_jumbo p_spectral_mega p_arcana_mega".split()
SPECTRAL = "c_familiar c_grim c_incantation c_talisman c_aura c_wraith c_sigil c_ouija c_ectoplasm c_immolate c_ankh c_deja_vu c_hex c_trance c_medium c_cryptid".split()


def aim(role, turn):
    """(deck, wishes) of a game that tries to bring about one role, such as `held in play:c_sigil`."""
    where, item = role.split(":")
    wish, deck = {item, "c_soul"}, DECKS[turn % len(DECKS)]
    if item[2:] in FIRST:
        wish.add("v_" + FIRST[item[2:]])
    if item in SPECTRAL and where.startswith("held"):
        deck = "b_ghost"  # the only deck whose shop sells them; packs make you use them at once
        wish |= {"j_sixth_sense", "j_seance"}
    if item in SECRET:
        deck = ("b_erratic", "b_checkered", "b_abandoned")[turn % 3]
        wish |= {*COPIES, "p_celestial_normal", "p_celestial_jumbo", "p_celestial_mega"}
    return deck, wish


def secret_hand(obs, planet, rng):
    """(action, cards) that plays the hand `planet` needs, or now and then throws away what does not lead there."""
    if NAME["blind"].get(int(obs[17])) == "bl_final_bell":  # it chooses a card itself
        return None
    three, two, flush = SECRET[planet]
    hand = [(slot, int(r[2]), int(r[3])) for slot, key, r in shown(obs, "hand") if key != "m_stone"]
    groups = collections.defaultdict(list)
    for slot, rank, suit in hand:
        groups[rank, suit if flush else 0].append(slot)
    for (rank, suit), cards in groups.items():
        if len(cards) >= three:
            rest = next((c[:two] for (other, s), c in groups.items() if s == suit and other != rank and len(c) >= two), None) if two else []
            if rest is not None:
                return PLAY, cards[:three] + rest
    if obs[14] > 0 and groups and rng.random() < .5:
        best = max(groups.values(), key=len)
        return DISCARD, [slot for slot, *_ in hand if slot not in best][:5]
    return None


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
def collect(model, dev, games, base, write, lanes=128, roles=()):
    """Calls `write` with every finished game: its script and all decisions in it. Returns the count of every cell.

    With `roles`, every game goes after one of them instead of what is seen least.
    """
    env = BalatroVecEnv(lanes, threads=lb.HARVEST_THREADS, **exact.exact_options({**research_options(), "record": True}))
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
            deck, wanted = aim(roles[g % len(roles)], g // len(roles)) if roles else (DECKS[g % len(DECKS)], None)
            env.set_deck(int(lane), deck, 8)
            few = sorted(every, key=lambda c: (sum(have[f"{c}@{a}"] for a in range(1, 9)), c))[:len(every) // 4]
            fresh[lane], wish[lane] = 1, wanted or (wishes(rng, few) if g // len(DECKS) % 2 else None)
            game[lane] = dict(seed=base + g, deck=deck, pursued=wish[lane] is not None, script="", decisions=[])
        if fresh.any():
            core.reset_active(np.asarray([g["seed"] if g else 0 for g in game], np.uint64), fresh, *buf)
            live |= fresh
        if not live.any():
            env.close()
            return have
        try:
            on, b, packet, result = seen.decide(model, dev, buf, live)
        except exact.UnsupportedPublicEvidence as e:
            for lane in {i for i, _ in e.details}:
                finish(lane)
            continue
        a, p = lb.numpy_moves(result)
        choices = np.flatnonzero(b[2].sum(1) >= 2)
        lanes_to_record = on[choices]
        scripts = core.recorded_scripts(lanes_to_record.tolist())
        prints = core.policy_fingerprints(lanes_to_record, *buf)
        for j, i, script, fingerprint in zip(choices, lanes_to_record, scripts, prints, strict=True):
            now = cells(b[0][j], game[i]["deck"])
            if not now:
                continue
            if not script.startswith(game[i]["script"]):
                raise RuntimeError("a game's record changed its past")
            have.update(now)
            game[i]["script"] = script
            game[i]["decisions"].append(dict(
                length=len(script), cells=sorted(now), **lb.root_at(b, a, p, packet, fingerprint, j)))
        for j, i in enumerate(on):
            if wish[i] is not None:
                move = pursue(b[0][j], b[2][j], b[3][j], wish[i], int(a[j]), rng)
                if move != a[j]:
                    a[j], p[j] = move, -1
                planet = next((c for c in SECRET if c in wish[i]), None) if roles else None
                if planet and PHASE.get(int(b[0][j, :10].argmax())) == "play" and b[4][j][29] >= 5:
                    if (forced := secret_hand(b[0][j], planet, rng)) and b[2][j][forced[0]] and forced[1]:
                        a[j], p[j] = forced[0], exact.pad_macro(*forced)
        act, picks = np.full(lanes, -1, np.int32), np.full_like(env._cards, -1)
        act[on], picks[on] = a, p
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError(f"illegal move {[lb.NAMES[act[i]] for i in on if info['illegal'][i]]}")
        for lane in np.flatnonzero((info["terminated"] | info["truncated"]).astype(bool) & (live == 1)):
            finish(lane)


def read(path):
    """Read the header now and stream decisions one game at a time."""
    with gzip.open(path, "rt") as f:
        head = json.loads(next(f))

    def rows():
        with gzip.open(path, "rt") as f:
            next(f)
            for game in map(json.loads, f):
                meta = {k: game[k] for k in ("seed", "deck", "pursued")}
                for d in game["decisions"]:
                    yield dict(d, script=game["script"][:d["length"]], kind=PHASE[d["state"]], **meta)

    return head, rows()


def qualified_sources(paths, expected):
    """Strict label provenance: current actor receipt, registered source and digest."""
    from seed_ledger import load, portable_path

    ledger = load()
    out, all_groups, selected_all = {}, set(), set()
    forbidden = set(ledger["history"])
    forbidden_groups = set(ledger["lineages"])
    for path in paths:
        head, _ = read(path)
        check_header(head, {k: expected[k] for k in ("native", "stake")})
        source_model = head.get("model", "")
        if len(source_model) != 64 or set(source_model) - set("0123456789abcdef"):
            raise ValueError(f"{path}: absent source policy identity")
        # Older position banks lack actor metadata. Their root fingerprint,
        # phase, hctx and zone counts must pass the current actor replay before
        # a current incumbent is selected. Their historical action is not a label.
        if "source_schema" in head or "actor_receipt" in head:
            check_header(head, dict(source_schema=SOURCE_SCHEMA, actor_receipt=expected["actor_receipt"]))
        name = portable_path(path)
        registered = ledger["banks"].get(name)
        if registered is None or sorted(registered["seeds"]) != list(range(head["seed_base"], head["seed_base"] + head["games"])):
            raise ValueError(f"{path}: absent source seed reservation")
        groups = registered["groups"]
        if forbidden.intersection(registered["seeds"]) or forbidden_groups.intersection(groups.values()):
            raise ValueError(f"{path}: source overlaps pre-existing training/held lineage")
        if set(map(int, groups)) != set(registered["seeds"]) or len(set(groups.values())) != len(groups) or all_groups.intersection(groups.values()):
            raise ValueError(f"{path}: duplicated source lineage")
        all_groups.update(groups.values())
        selected = head.get("selected_lineages", sorted(groups.values()))
        if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(groups.values()):
            raise ValueError(f"{path}: selected lineage subset differs from reservation")
        selected_all.update(selected)
        out[name] = dict(path=name, sha=sha(path), header=head, groups=groups, selected=frozenset(selected))
    return out, sorted(selected_all)


def decisions(paths, expected, sources=None):
    """Validate all banks before opening an output or consuming the first row."""
    from seed_ledger import portable_path

    def proven(rows, source):
        for root in rows:
            proof = check_source(root, source, source["groups"])
            if proof["lineage"] not in source["selected"]:
                raise ValueError("source root outside declared selected lineage subset")
            yield dict(root, **proof)

    streams = []
    for path in paths:
        head, rows = read(path)
        check_header(head, expected)
        if sources is not None:
            rows = proven(rows, sources[portable_path(path)])
        streams.append(rows)
    return itertools.chain.from_iterable(streams)


def indexed(roots, spool):
    """Keep long scripts and decision payloads on scratch disk for random access."""
    for root in roots:
        offset = spool.tell()
        packed = zlib.compress(json.dumps(root, separators=(",", ":")).encode(), 1)
        spool.write(len(packed).to_bytes(4, "little") + packed)
        yield offset, root


def at_offset(spool, offset):
    spool.seek(offset)
    return json.loads(zlib.decompress(spool.read(int.from_bytes(spool.read(4), "little"))))


def ordered(roots):
    """All decisions, each time the one whose cells were covered least by those before it."""
    with tempfile.TemporaryFile() as spool:
        parts, done = [], collections.Counter()
        for offset, root in indexed(roots, spool):
            parts.append((offset, tuple(map(sys.intern, root["cells"]))))
        heap = [(-float(len(cs)), i) for i, (_, cs) in enumerate(parts)]
        heapq.heapify(heap)
        while heap:
            _, i = heapq.heappop(heap)
            offset, cells = parts[i]
            now = sum(1 / (1 + done[c]) ** 2 for c in cells)
            if heap and now < -heap[0][0]:
                heapq.heappush(heap, (-now, i))
                continue
            done.update(cells)
            yield at_offset(spool, offset)


def in_turns(paths, expected, kinds, sources=None, predicate=None):
    """The kinds take turns, least covered scoped source items first."""
    def turn(kind):
        return ordered(q for q in decisions(paths, expected, sources) if q["kind"] == kind and (predicate is None or predicate(q)))

    return (q for turns in itertools.zip_longest(*map(turn, kinds)) for q in turns if q is not None)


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
    p.add_argument("--rare", type=Path, nargs="+", help="go after the roles seen at the fewest antes in these banks")
    p.add_argument("--fewest", type=int, default=2, help="with --rare: roles seen at no more antes than this")
    p.add_argument("--seed-base", type=int, default=94_100_000_000)
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.monotonic()
    native = exact.native_binary_sha(antezero_sim)
    probe = BalatroVecEnv(1, threads=1, **research_options())
    model = exact.load_successor(args.model, probe.groups, antezero_sim, exact.native_receipt_fields(native), dev)[0].eval()
    probe.close()
    kept, roles = 0, []
    if args.rare:
        antes = collections.defaultdict(set)
        for q in (q for path in args.rare for q in read(path)[1]):
            for role, ante in (c.split("@") for c in q["cells"]):
                antes[role].add(ante)
        roles = sorted(role for role in everything() if len(antes[role]) <= args.fewest)
        print(f"going after {roles}", flush=True)

    from seed_ledger import reserve

    if args.out.exists():
        raise FileExistsError(args.out)
    reserve(args.seed_base, args.seed_base + args.games, {}, str(args.out.resolve()), bank_output=True)
    with gzip.open(args.out, "wt") as f:
        def write(game):
            nonlocal kept
            kept += len(game["decisions"])
            f.write(json.dumps(game) + "\n")

        f.write(json.dumps(dict(native=native, model=sha(args.model), stake=8, source_schema=SOURCE_SCHEMA, actor_receipt=exact.native_receipt_fields(native), seed_base=args.seed_base, games=args.games)) + "\n")
        have = collect(model, dev, args.games, args.seed_base, write, roles=roles)
    print(f"{kept} decisions from {args.games} games, {time.monotonic() - t0:.0f}s", *report(have), sep="\n")


if __name__ == "__main__":
    main()
