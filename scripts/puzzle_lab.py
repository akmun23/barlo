#!/usr/bin/env python3
"""Puzzles from every stage of real Gold games, graded by native consequences.

RESEARCH ONLY: needs the research simulator build (artifacts/lab), which can
restart inside a round with the hidden cards redealt and load edited positions.

  harvest  frozen General plays whole games; positions are kept evenly over
           ante x decision family, never by whether the game was won
  edit     swaps one joker, consumable or boss into real positions, covering every card
  offer    puts a joker for sale in real shops: each one alone, and as the last piece of a build
  measure  plays alternatives to the end of the game and compares which cheap
           consequence (progress, strength, money, critic) predicts it best
  grade    labels every sensible action of each position against the others, spending
           its worlds where the game is still open and another move looks better

A consequence is always measured in worlds whose hidden cards and random
streams are redealt, shared by all alternatives of one position.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import antezero_sim
import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, StartPool
from puzzle_active import run_active
from puzzle_candidate_compute import encoded_candidate_batches, root_encodings, select_alternatives
from puzzle_order_compute import better_order
from puzzle_rollout_compute import greedy_rollout
from puzzle_snapshots import build_points

HARVEST_BASE = mh.SEED_BLOCKS["train"] + 6_000_000
LAB_WORLDS = 80_000_000_000
SHOP, BLIND, ANTE, ROUND, DOLLARS, SHARE = mh.SHOP, mh.BLIND_SELECT, mh.ANTE, mh.ROUND, mh.DOLLARS, mh.SHARE_COL
HANDSEL, PACK = 1, 4
PLAY, DISCARD = ACTIONS.index("PLAY"), ACTIONS.index("DISCARD")
LANE = 96
MILES = 26  # shop arrivals kept per branch: ante 1-8 has 24 blinds


def family(obs, action):
    """The decision type of a position, from what the policy was about to do."""
    name = ACTIONS[action]
    if obs[BLIND] == 1:
        return "blind"
    if obs[HANDSEL] == 1:
        return "discard" if name == "DISCARD" else "play" if name.startswith("PLAY") else "use"
    if obs[PACK] == 1:
        return "pack"
    return "shop" if obs[SHOP] == 1 else "other"


def harvest(args):
    """Whole games of the frozen policy; a reservoir per (ante, family) keeps positions."""
    base, rng, results = HARVEST_BASE + args.offset, np.random.default_rng(args.seed), {}
    todo = [(DECKS[g % 15], base + g // 15) for g in range(args.games)]
    cells, seen = {}, {}
    for t in mh.whole_games(todo, args.slots, args.device, results, amp=True, logp=True, record=True, features=False):
        kept = {}
        for j, g in enumerate(t.game.tolist()):
            fam = family(t.obs[j], t.action[j])
            if t.mask[j].sum() > 1 and fam != "other" and ACTIONS[t.action[j]] != "REORDER_JOKERS":
                key = (min(8, max(1, int(t.obs[j, ANTE]))), fam)
                seen[key] = seen.get(key, 0) + 1
                cell = cells.setdefault(key, [])
                slot = len(cell) if len(cell) < args.per_cell else int(rng.integers(seen[key]))
                if slot < args.per_cell:
                    kept[j] = {"game": g, "deck": todo[g][0], "seed": todo[g][1], "step": int(t.step[j]),
                               "ante": key[0], "family": fam, "script": "", "greedy": int(t.action[j]),
                               "picks": [int(c) for c in t.picks[j] if c >= 0],
                               "reorder_locked": bool(t.reorder_locked[j]),
                               "p_greedy": round(float(np.exp(t.lp[j, t.action[j]])), 4)}
                    cell[slot:slot + 1] = [kept[j]]
        for rec, script in zip(kept.values(), t.script(np.array([*kept], int)), strict=True):
            rec["script"] = script
    rows = [r for k in sorted(cells) for r in cells[k]]
    with gzip.open(args.out, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"games": args.games, "positions": len(rows), "source_games": len({r["game"] for r in rows}),
                      "seen": {f"{k[0]}-{k[1]}": v for k, v in sorted(seen.items())}}))


class Lab:
    """Positions, their legal alternatives, and batched native continuations of the frozen policy."""

    def __init__(self, critic, max_lanes=14, device="cuda"):
        self.opts = mh.options()
        probe = BalatroVecEnv(1, threads=1, **self.opts)
        self.net = mh.Frozen(probe.groups, device)
        probe.close()
        self.critic = mh.load_critic(critic, device)
        self.pool, self.points, self.view = StartPool(), [], []
        self.envs, self.max_lanes, self.cache, self.encoded = {}, max_lanes, {}, 0

    def add(self, recs):
        """Load positions; their exact inputs become `view`."""
        return self.add_points(build_points(self.pool, recs, edited))

    def add_points(self, points):
        """Encode a batch of already materialized native checkpoints."""
        first = len(self.points)
        self.points.extend(points)
        for s in range(first, len(self.points), 256):
            ids = self.points[s:s + 256]
            env = BalatroVecEnv(len(ids), threads=8, **self.opts)
            for i, p in enumerate(ids):
                env.set_start(i, self.pool, p, reseed=False)
            o, info = env.reset(np.arange(len(ids), dtype=np.uint64) + LAB_WORLDS)
            for i in range(len(ids)):
                self.view.append(tuple(z[i].copy() for z in (env.obs_buffer, o["selection"], info["action_mask"],
                                                             info["sel_spec"], info["hand_ctx"])))
            env.close()
        return range(first, len(self.points))

    def choose(self, roots, actions):
        """The policy's own card picks (and targets) for a given action at each root."""
        return encoded_candidate_batches(self.net, self.view, list(zip(roots, actions, strict=True)))

    def legal(self, jobs):
        """Whether the native game accepts each (root, action, picks)."""
        ok = np.zeros(len(jobs), bool)
        for s in range(0, len(jobs), 512):
            part = jobs[s:s + 512]
            env = BalatroVecEnv(len(part), threads=8, **self.opts)
            act, picks = np.array([j[1] for j in part], np.int32), np.full((len(part), 5), -1, np.int32)
            for i, j in enumerate(part):
                env.set_start(i, self.pool, self.points[j[0]], reseed=True)
                picks[i, :len(j[2])] = j[2]
            env.reset(np.arange(len(part), dtype=np.uint64) + LAB_WORLDS)
            legal = env._masks[np.arange(len(part)), act].astype(bool)
            info = env.step(act, picks)[-1]
            ok[s:s + 512] = legal & (info["illegal"] == 0)
            env.close()
        return ok

    def policy(self, core, buffers, on):
        """Cache on all actor input bits; gather only new unique rows."""
        keys = core.policy_fingerprints(on.astype(np.int64, copy=False), *buffers)
        if len(self.cache) > 400_000:
            self.cache.clear()
        new = {k: i for k, i in zip(keys, on, strict=True) if k not in self.cache}
        if new:
            ix = np.fromiter(new.values(), dtype=np.int64, count=len(new))
            obs, sel, mask, spec, hctx = (z[ix] for z in buffers)
            a, pk, win = greedy_rollout(self.net, self.critic, obs, sel, mask.view(bool), spec, hctx,
                                        shop=SHOP, amp=True)
            self.cache.update(zip(new, zip(a, pk, win, strict=True), strict=True))
            self.encoded += len(ix)
        a, pk, win = zip(*(self.cache[k] for k in keys), strict=True)
        return np.array(a, np.int32), np.array(pk, np.int32), np.array(win)

    def run(self, jobs, horizon):
        """Step only live branches; refill the next independent world immediately."""
        with torch.autocast("cuda", torch.bfloat16, enabled=self.net.dev.type == "cuda"):
            return run_active(self, jobs, horizon, env_factory=BalatroVecEnv, lanes=LANE,
                              worlds=LAB_WORLDS, miles=MILES, handsel=HANDSEL,
                              round_col=ROUND, shop=SHOP, dollars=DOLLARS, share=SHARE)


def load_positions(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


RANKS = "23456789TJQKA"


def native(state, seed="LAB"):
    """A native game in this state with everything the player cannot see redealt."""
    g = antezero_sim.Game("LAB", "b_red", 8, False)
    g.load_state(state)
    g.resample_hidden(seed)
    return g


# Jokers that make each other work, and cards that make them work. A build is a question ("is the last piece
# worth its price here?"), never an answer: the grades decide, and they may say no.
KINGS = [f"inject_card {k % 4} 13 5 0 2" for k in range(4)]  # steel, red seal
BUILDS = (
    ("baron mime", KINGS), ("baron blueprint", KINGS), ("baron brainstorm", KINGS), ("mime steel_joker", KINGS),
    ("baron mime", []), ("photograph hanging_chad", []), ("photograph sock_and_buskin", []), ("photograph blueprint", []),
    ("pareidolia photograph", []), ("pareidolia smiley", []), ("triboulet sock_and_buskin", []), ("blueprint hologram", []),
    ("hologram dna", []), ("hologram certificate", []), ("hologram marble", []), ("blueprint brainstorm", []),
    ("blueprint cavendish", []), ("brainstorm duo", []), ("duo jolly", []), ("duo trousers", []), ("trio wily", []),
    ("tribe droll", []), ("tribe smeared", []), ("tribe four_fingers", []), ("order shortcut", []), ("order runner", []),
    ("constellation astronomer", []), ("constellation satellite", []), ("vampire midas_mask", []), ("bloodstone oops", []),
    ("lucky_cat oops", []), ("hack wee", []), ("hack fibonacci", []), ("dusk acrobat", []), ("raised_fist mime", []),
    ("shoot_the_moon mime", []), ("fortune_teller cartomancer", []), ("bull bootstraps", []), ("rocket to_the_moon", []),
)


def joker_card(key, cache={}):  # noqa: B006 - the native template of each joker, made once
    if not cache:
        pool = StartPool()
        blank = antezero_sim.Game("LAB", "b_red", 8, False).state_json()
        names = [c[0] for c in antezero_sim.centers() if c[0].startswith("j_")]
        for j, name in enumerate(names):
            cache[name] = json.loads(pool._p.state_json(pool._p.add_state(blank, [f"inject_joker {j} 0 0"])))["jokers"][-1]
    return json.loads(json.dumps(cache[key]))


def put_on_sale(d, key):
    """The first joker for sale becomes this one, at the price this shop would ask."""
    slot = next(i for i, c in enumerate(d["shop_jokers"]) if c["key"].startswith("j_"))
    card, old = joker_card(key), d["shop_jokers"][slot]
    cost = max(1, int((card["base_cost"] + .5) * (100 - d["discount_percent"]) / 100))
    d["shop_jokers"][slot] = card | {"added_to_deck": False, "sort_id": old["sort_id"], "cost": cost, "sell_cost": max(1, cost // 2),
                                     "ability": card["ability"] | {"hands_played_at_create": old["ability"]["hands_played_at_create"]}}


def edited(state, edit):
    """The state after an edit's native sales, boss and offer; its injected cards are added by the start pool."""
    if edit["sell"]:
        g = antezero_sim.Game("LAB", "b_red", 8, False)
        g.load_state(state)
        for code in edit["sell"]:
            g.step(code)
        state = g.state_json()
    if edit["boss"] or edit.get("offer"):
        d = json.loads(state)
        if edit["boss"]:
            d["blind_choices"]["Boss"] = edit["boss"]
        if edit.get("offer"):
            put_on_sale(d, edit["offer"])
        state = json.dumps(d)
    return state


def edit(args):
    """Twins of real positions with one joker, consumable or boss swapped in, rotating so each card is covered."""
    rng = np.random.default_rng(args.seed)
    keys = [c[0] for c in antezero_sim.centers()]
    jokers = [k for k in keys if k.startswith("j_")]
    cons = [k for k in keys if k.startswith("c_")]
    sets = [(0, i) for i in range(22)] + [(1, i) for i in range(12)] + [(2, i) for i in range(18)]
    recs = load_positions(args.positions)
    recs = [recs[i] for i in rng.permutation(len(recs))]
    states = StartPool()
    turn, out, skipped = Counter(), [], 0
    order = {"joker": rng.permutation(len(jokers)), "cons": rng.permutation(len(cons))}
    bosses = None
    for r in recs:
        if len(out) >= args.count:
            break
        lines = sum(1 for ln in r["script"].splitlines() if ln.strip()) - 1
        d = json.loads(states._p.state_json(states.add(r["script"], lines)))
        bosses = bosses or [b for b in sorted(d["bosses_used"])]
        kind = ("boss" if rng.random() < .5 else "joker") if r["family"] == "blind" else "joker" if rng.random() < .6 else "cons"
        e = {"sell": [], "inject": [], "boss": None}
        if kind == "boss":
            pool = [b for b in bosses if b.startswith("bl_final") == (d["ante"] % 8 == 0) and b != d["blind_choices"]["Boss"]]
            e["boss"] = focus = pool[turn[kind, d["ante"] % 8 == 0] % len(pool)]
            turn[kind, d["ante"] % 8 == 0] += 1
        else:
            held, limit = (d["jokers"], d["joker_limit"]) if kind == "joker" else (d["consumables"], d["consumable_limit"])
            j = int(order[kind][turn[kind] % len(order[kind])])
            focus = (jokers if kind == "joker" else cons)[j]
            if focus in [h["key"] for h in held] or not limit:
                skipped += 1
                continue
            if len(held) >= limit:
                free = [i for i, h in enumerate(held) if not h["ability"].get("eternal")]
                if not free:
                    skipped += 1
                    continue
                e["sell"] = [f"sell_{'joker' if kind == 'joker' else 'consumable'} {rng.choice(free)}"]
            foil = int(rng.integers(1, 4)) if kind == "joker" and rng.random() < .1 else 0
            e["inject"] = [f"inject_joker {j} {foil} 0" if kind == "joker" else f"inject_cons {sets[j][0]} {sets[j][1]} 0"]
            turn[kind] += 1
        out.append({k: v for k, v in r.items() if k not in ("greedy", "picks", "p_greedy", "reorder_locked")} | {"edit": e, "focus": focus})
    write_edits(args, out, skipped)


def write_edits(args, out, skipped):
    """Edited positions with the policy's own move in each, which the grades compare against."""
    lab, rows = Lab(args.critic, device=args.device), []
    for s in range(0, len(out), 512):
        part = out[s:s + 512]
        lab.pool, lab.points, lab.view = StartPool(), [], []
        lab.add(part)
        a, pk, _, lp = lab.net.act(*(np.stack(z) for z in zip(*lab.view, strict=True)), amp=False, logp=True)
        for i, r in enumerate(part):
            fam = family(lab.view[i][0], a[i])
            if lab.view[i][2].sum() > 1 and fam != "other" and ACTIONS[a[i]] != "REORDER_JOKERS":
                rows.append(r | {"family": fam, "greedy": int(a[i]), "picks": [int(c) for c in pk[i] if c >= 0],
                                 "reorder_locked": False,
                                 "p_greedy": round(float(np.exp(lp[i, a[i]])), 4)})
    with gzip.open(args.out, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps({"edited": len(rows), "skipped": skipped, "cards": len({r["focus"] for r in rows}),
                      "families": Counter(r["family"] for r in rows)}))


def offer(args):
    """Shops of real games with one joker swapped for sale: by turns any joker alone, and the last piece of a build."""
    rng = np.random.default_rng(args.seed)
    keys = [c[0] for c in antezero_sim.centers() if c[0].startswith("j_")]
    number = {k: i for i, k in enumerate(keys)}
    single = [k for k in keys if joker_card(k)["base_cost"] < 20]  # legendaries are never for sale
    pieces = [(f"j_{p}", [f"j_{q}" for q in names.split() if q != p], cards)
              for names, cards in BUILDS for p in names.split() if f"j_{p}" in single]
    todo = {0: [(k, [], []) for k in single], 1: pieces}
    todo = {k: [v[i] for i in rng.permutation(len(v))] for k, v in todo.items()}
    recs = [r for r in load_positions(args.positions) if r["family"] in ("shop", "use")]
    states, turn, out, skipped = StartPool(), [0, 0], [], 0
    while len(out) < args.count and skipped < 40 * args.count:
        r = recs[int(rng.integers(len(recs)))]
        lines = sum(1 for ln in r["script"].splitlines() if ln.strip()) - 1
        d = json.loads(states._p.state_json(states.add(r["script"], lines)))
        kind = int(rng.random() < args.builds)
        focus, own, cards = todo[kind][turn[kind] % len(todo[kind])]
        held = [j["key"] for j in d["jokers"]]
        need = [k for k in own if k not in held]
        free = [i for i, j in enumerate(d["jokers"]) if j["key"] not in own and not j["ability"].get("eternal")]
        extra = max(0, len(held) + len(need) + 1 - d["joker_limit"])  # leave room for the offer
        cost = int((joker_card(focus)["base_cost"] + .5) * (100 - d["discount_percent"]) / 100)
        if (focus in held or extra > len(free) or d["dollars"] < cost or r["family"] == "use" and not d["shop_open"]
                or not any(c["key"].startswith("j_") for c in d["shop_jokers"] or [])):
            skipped += 1
            continue
        sell = sorted(rng.choice(free, extra, replace=False).tolist(), reverse=True) if extra else []
        e = {"sell": [f"sell_joker {i}" for i in sell], "boss": None, "offer": focus,
             "inject": [f"inject_joker {number[k]} 0 0" for k in need] + cards}
        turn[kind] += 1
        out.append({k: v for k, v in r.items() if k not in ("greedy", "picks", "p_greedy", "reorder_locked")} | {"edit": e, "focus": focus})
    write_edits(args, out, skipped)


def mask_of(cards):
    return sum(1 << c for c in cards)


def exact_plays(worlds):
    """Every legal play scored in native batches over the same redealt worlds."""
    out = {}
    for g in worlds:
        for mask, gain, won in g.exact_play_outcomes():
            n, p, k = out.get(mask, (0.0, 0, 0))
            out[mask] = (n + gain, p + won, k + 1)
    return {tuple(i for i in range(24) if mask >> i & 1): (n / k, p / k)
            for mask, (n, p, k) in out.items()}


def hand_candidates(rec, state, mask):
    """Plays and discards worth comparing: the policy's own line as it plays it, and one move per other idea.

    A play is a sequence, because cards score in the order they are picked. A discard is a set.
    Cards that a boss forces are always included, first, and never listed in the picks.
    """
    d = json.loads(state)
    cards = d["hand"]
    forced = tuple(i for i, c in enumerate(cards) if c["highlighted"] and c["ability"]["forced_selection"])
    up = [c["facing"] == "front" for c in cards]
    rank = [RANKS.index(c["card"][2]) if u else -1 for c, u in zip(cards, up, strict=True)]
    suit = [c["card"][0] if u else "?" for c, u in zip(cards, up, strict=True)]
    own, plays_own = tuple(rec["picks"]), ACTIONS[rec["greedy"]].startswith("PLAY")
    rows = [(rec["greedy"], own, "policy")]
    if mask[PLAY]:
        worlds = [native(state, f"LAB{k}") for k in range(3)]
        plays, need = exact_plays(worlds), max(1.0, d["blind"]["chips"] - d["chips"])
        ranked = sorted(plays, key=lambda c: (-plays[c][1], -plays[c][0], len(c)))
        kept = set()
        for c in ranked:  # the best few plays with really different scores
            key = (round(plays[c][1], 1), round(np.log1p(plays[c][0]), 1))
            if key in kept or len(kept) == 4:
                continue
            kept.add(key)
            c = tuple(i for i in c if i not in forced)
            if not (plays_own and c == tuple(sorted(own))):
                rows.append((PLAY, better_order(worlds, c, need, forced), "best score" if len(kept) == 1 else "other play"))
        if plays_own and (best := better_order(worlds, own, need, forced)) != own:
            rows.append((PLAY, best, "better card order"))
    if mask[DISCARD]:
        idx = sorted(range(len(cards)), key=lambda i: rank[i])
        ideas = {}
        main = Counter(s for s in suit if s != "?").most_common(1)
        if main and main[0][1] >= 3:
            ideas["draw to flush"] = [i for i in idx if suit[i] != main[0][0]]
        count = Counter(r for r in rank if r >= 0)
        if count and max(count.values()) >= 2:
            ideas["keep the sets"] = [i for i in idx if count[rank[i]] < 2]
        have = set(rank) - {-1}
        run = max(range(9), key=lambda lo: len(have & set(range(lo, lo + 5))))
        if len(have & set(range(run, run + 5))) >= 3:
            first = {}
            for i in idx:
                first.setdefault(rank[i], i)
            keep = {first[r] for r in range(run, run + 5) if r in first}
            ideas["draw to straight"] = [i for i in idx if i not in keep]
        ideas["throw low cards"] = idx
        seen = {tuple(sorted(own))} if rec["greedy"] == DISCARD else set()
        for name, toss in ideas.items():
            c = tuple(sorted([i for i in toss if i not in forced][:5 - len(forced)]))
            if c and c not in seen:
                seen.add(c)
                rows.append((DISCARD, c, name))
    return rows


def pick_alternative(lab, r, rec, rng):
    """One alternative: usually the policy's next choice, otherwise any legal action (including blunders)."""
    obs, _, mask, spec, _ = lab.view[r]
    if rec["family"] in ("play", "discard"):
        if rng.random() < 0.5:
            other = DISCARD if ACTIONS[rec["greedy"]].startswith("PLAY") else PLAY
            if mask[other]:
                return other, None
        cards = np.flatnonzero(obs[108:108 + 936].reshape(24, 39)[:, 0])
        verb = rec["greedy"] if rec["greedy"] in (PLAY, DISCARD) else PLAY
        return verb, tuple(sorted(int(c) for c in rng.choice(cards, min(5, len(cards)), replace=False)))
    legal = [a for a in np.flatnonzero(mask) if a != rec["greedy"] and ACTIONS[a] != "REORDER_JOKERS"
             and not ACTIONS[a].startswith("JOKER_")]
    return (int(rng.choice(legal)), None) if legal else None


def measure(args):
    recs, rng = load_positions(args.positions), np.random.default_rng(args.seed)
    order = rng.permutation(len(recs))
    lab = Lab(args.critic, device=args.device)
    by = {}
    for i in order:  # even over ante x family
        by.setdefault((recs[i]["ante"], recs[i]["family"]), []).append(recs[i])
    chosen = [r for t in zip(*(v + [None] * args.roots for v in by.values()), strict=False) for r in t if r][:args.roots]
    lab.add(chosen)
    alts = [pick_alternative(lab, r, rec, rng) for r, rec in enumerate(chosen)]
    ok = [r for r, a in enumerate(alts) if a]
    need = [r for r in ok if alts[r][1] is None]
    for r, p in zip(need, lab.choose(need, [alts[r][0] for r in need]), strict=True):
        alts[r] = (alts[r][0], p)
    same = [r for r in ok if (chosen[r]["greedy"], tuple(chosen[r]["picks"])) == (alts[r][0], tuple(alts[r][1]))]
    ok = [r for r in ok if r not in same]
    fine = lab.legal([(r, *alts[r]) for r in ok])
    print(json.dumps({"illegal_alternatives_dropped": int((~fine).sum()),
                      "e.g.": [ACTIONS[alts[r][0]] for r, f in zip(ok, fine, strict=True) if not f][:8]}), flush=True)
    ok = [r for r, f in zip(ok, fine, strict=True) if f]
    W = args.worlds
    jobs = [(r, a, p, r * 1000 + w) for r in ok for a, p in ((chosen[r]["greedy"], chosen[r]["picks"]), alts[r])
            for w in range(W)]
    t0 = time.perf_counter()
    res = lab.run(jobs, MILES)
    if res["illegal"].any():
        raise RuntimeError("illegal branch action")
    print(json.dumps({"roots": len(ok), "branches": len(jobs), "encoded": lab.encoded,
                      "seconds": round(time.perf_counter() - t0, 1)}))
    meta = [{k: chosen[r][k] for k in ("game", "deck", "ante", "family", "greedy", "p_greedy")}
            | {"alt": ACTIONS[alts[r][0]], "g": ACTIONS[chosen[r]["greedy"]]} for r in ok]
    np.savez_compressed(args.out, meta=json.dumps(meta),
                        **{k: v.reshape(len(ok), 2, W, *v.shape[1:]) for k, v in res.items()})


def candidates(lab, roots, recs, limit=12):
    """Every sensible action at each root as [(action, picks, reason)], the policy's own first."""
    # Grading uses bounded batches; retain the immutable root embeddings for the alternatives.
    views = [lab.view[r] for r in roots]
    encodings = []
    logits = []
    for start in range(0, len(views), 512):
        part = views[start:start + 512]
        lp, enc = root_encodings(lab.net, part)
        encodings.append(enc)
        logits.append(lp)
    lp = np.concatenate(logits)
    out, ask = [], []
    for j, r in enumerate(roots):
        obs, mask, rec = lab.view[r][0], lab.view[r][2], recs[j]
        cand = [(rec["greedy"], tuple(rec["picks"]), "policy")]
        if obs[HANDSEL] == 1:
            cand = hand_candidates(rec, lab.pool._p.state_json(lab.points[r]), mask)
        out.append(cand)
        # Free joker moves only repeat the position, so they are not graded as alternatives.
        rest = [int(a) for a in np.argsort(-lp[j], kind="stable") if mask[a] and a != rec["greedy"]
                and ACTIONS[a] != "REORDER_JOKERS" and not ACTIONS[a].startswith(("JOKER_", "PLAY", "DISCARD"))]
        ask += [(j, a) for a in rest[:max(0, limit - len(cand))]]
    for i, enc in enumerate(encodings):
        start = i * 512
        local = [(j, a) for j, a in ask if start <= j < start + 512]
        picks = select_alternatives(lab.net, views[start:start + 512], [(j - start, a) for j, a in local], enc)
        for (j, a), p in zip(local, picks, strict=True):
            out[j].append((a, p, "legal option"))
    jobs = [(r, a, p) for r, c in zip(roots, out, strict=True) for a, p, _ in c]
    ok = iter(lab.legal(jobs))
    return [[x for x in c if next(ok)] for c in out]


def outcome(res, n, at):
    """Per-branch value after one more blind: 1 for a won game, 0 for a lost one, else the critic."""
    s = slice(at, at + n)
    dead = (res["cleared"][s] < 1) & (res["won"][s] == 0)
    value = np.where(res["won"][s] == 1, 1.0, np.where(dead, 0.0, np.nan_to_num(res["value"][s, 0])))
    return np.stack([value, ~dead, np.where(dead, np.nan, res["cash"][s, 0]), np.where(dead, np.nan, res["power"][s, 0])])


def grade(args):
    """Every candidate on common redealt worlds; more worlds where a move looks better; a fresh final test.

    A move can only matter while the game is open, so a position whose own move nearly always wins or
    loses is left out. Where nothing looks better after the first worlds the grades stay rough.
    """
    recs = load_positions(args.positions)[args.start::args.stride][:args.limit]
    lab, done, t0 = Lab(args.critic, device=args.device), [], time.perf_counter()
    plan = ((1, 8), (99, 8), (4, 16), (2, 32))  # (candidates kept including the policy, worlds); the first two share worlds
    # Build the selected shard in one native pass per recorded trajectory. Keep
    # the pool alive across grading batches; the actual row order and paired
    # world seed schedule below are unchanged.
    points = build_points(lab.pool, recs, edited)
    with gzip.open(args.out, "wt") as f:
        for s in range(0, len(recs), args.batch):
            part = recs[s:s + args.batch]
            lab.points, lab.view = [], []
            lab.cache.clear()
            roots = list(lab.add_points(points[s:s + args.batch]))
            cand = candidates(lab, roots, part)
            keep = [[0] if len(c) > 1 and c[0][2] == "policy" else [] for c in cand]
            runs = [{} for _ in part]  # candidate -> [stage arrays]
            graded = [[] for _ in part]
            first = 0
            for stage, (top, worlds) in enumerate(plan):
                if stage == 1:
                    keep = [list(range(1, len(c))) if k and args.open[0] <= runs[j][0][0][0].mean() <= args.open[1] else []
                            for j, (k, c) in enumerate(zip(keep, cand, strict=True))]
                elif stage:
                    for j, k in enumerate(keep):
                        mean = {c: np.concatenate(runs[j][c], 1)[0].mean() for c in k}
                        best = sorted((c for c in k if c and mean[c] - mean[0] >= args.promising), key=lambda c: -mean[c])
                        keep[j] = [0, *best[:top - 1]] if best else []
                jobs = [(roots[j], *cand[j][c][:2], (s + j) * 1000 + first + w)
                        for j, k in enumerate(keep) for c in k for w in range(worlds)]
                res, at = lab.run(jobs, 1), 0
                for j, k in enumerate(keep):
                    for c in k:
                        if res["illegal"][at:at + worlds].any():
                            runs[j].pop(c, None)
                        else:
                            runs[j][c] = runs[j].get(c, []) + [outcome(res, worlds, at)]
                        at += worlds
                    keep[j] = [c for c in ([0, *k] if stage == 1 and k else k) if c in runs[j]] if 0 in runs[j] else []
                    if stage == 1:
                        graded[j] = keep[j]
                first += worlds if stage else 0
            for j, rec in enumerate(part):
                if len(graded[j]) < 2 or 0 not in runs[j] or len(runs[j]) < 2:
                    continue  # no valid paired reference/alternative survived every sampled world
                row = {k: v for k, v in rec.items() if k not in ("greedy", "picks")} | {"actions": []}
                for c, (a, p, why) in enumerate(cand[j]):
                    if c not in runs[j]:
                        continue
                    x = np.concatenate(runs[j][c], 1)
                    d = x - np.concatenate(runs[j][0], 1)[:, :x.shape[1]]
                    item = {"action": ACTIONS[a], "picks": [int(i) for i in p], "why": why, "worlds": x.shape[1],
                            "value": round(float(x[0].mean()), 4), "gain": round(float(d[0].mean()), 4),
                            "se": round(float(d[0].std(ddof=1) / np.sqrt(x.shape[1])), 4),
                            "clear": round(float(x[1].mean()), 3),
                            "cash": None if np.isnan(x[2]).all() else round(float(np.nanmean(x[2])), 1),
                            "strength": None if np.isnan(x[3]).all() else round(float(np.nanmean(x[3])), 2)}
                    if c and len(runs[j][c]) == len(plan) - 1:  # chosen on earlier worlds, tested on fresh ones
                        t = runs[j][c][-1][0] - runs[j][0][-1][0]
                        item["test"] = [round(float(t.mean()), 4), round(float(t.std(ddof=1) / np.sqrt(len(t))), 4)]
                    row["actions"].append(item)
                f.write(json.dumps(row) + "\n")
                done.append(row)
            good = sum(any(a.get("test", [0])[0] >= .03 for a in r["actions"]) for r in done)
            print(f"{time.perf_counter() - t0:.0f}s positions {min(s + args.batch, len(recs))}/{len(recs)} open {len(done)} "
                  f"with a clearly better move {good} encoded {lab.encoded}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harvest")
    h.add_argument("--games", type=int, default=300)
    h.add_argument("--offset", type=int, default=0)
    h.add_argument("--slots", type=int, default=256)
    h.add_argument("--per-cell", type=int, default=40)
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("measure")
    m.add_argument("--positions", type=Path, required=True)
    m.add_argument("--critic", type=Path, default=mh.ROOT / "artifacts/multihorizon/critic.pt")
    m.add_argument("--roots", type=int, default=240)
    m.add_argument("--worlds", type=int, default=64)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("grade")
    g.add_argument("--positions", type=Path, required=True)
    g.add_argument("--critic", type=Path, default=mh.ROOT / "artifacts/multihorizon/critic.pt")
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--stride", type=int, default=1)
    g.add_argument("--limit", type=int, default=10**9)
    g.add_argument("--batch", type=int, default=96)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--open", type=float, nargs=2, default=(.1, .9), help="win chance of the own move that keeps a position")
    g.add_argument("--promising", type=float, default=.02, help="lead after the first worlds that earns more of them")
    e = sub.add_parser("edit")
    e.add_argument("--positions", type=Path, required=True)
    e.add_argument("--critic", type=Path, default=mh.ROOT / "artifacts/multihorizon/critic.pt")
    e.add_argument("--count", type=int, default=2000)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", type=Path, required=True)
    o = sub.add_parser("offer")
    o.add_argument("--positions", type=Path, required=True)
    o.add_argument("--critic", type=Path, default=mh.ROOT / "artifacts/multihorizon/critic.pt")
    o.add_argument("--count", type=int, default=2000)
    o.add_argument("--builds", type=float, default=.5, help="share that offers the last piece of a build")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    {"harvest": harvest, "measure": measure, "grade": grade, "edit": edit, "offer": offer}[args.cmd](args)


if __name__ == "__main__":
    main()
