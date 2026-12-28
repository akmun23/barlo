"""Puzzle candidates from every part of the game: which move is better than the strongest model's own, over many redraws of what is hidden?

The model plays new Gold games on all decks. In half of them it is made to buy jokers and vouchers it hardly ever takes, so that these are met
too. Of each game the positions seen least so far (deck and ante, blind, jokers held and offered, consumables, hand type, last hands...)
are searched like in lookahead.py: choose in 16 worlds, hold in 32 others, and hold once more in 64 others. Nothing here is a label yet:
label checks (real wins, exact effect, no empty move) come after. usage: scout.py OUT PART PARTS cpu|cuda GAMES_PER_ROUND"""

import collections
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import search_base as L
import successor_mechanic_candidates as M

lb, exact = L.lb, L.exact
L.KEEP = True  # also positions where the model's own move is clearly best
SCHEMA, BASE, SEEDS, PICK, LOST, EXTRA = "scout-v3", 355_000_000_000, 100_000, 4, 4, 64
KIND = {0: "blind", 1: "play", 3: "shop", 4: "pack", 5: "pack", 6: "pack", 7: "pack", 8: "pack"}
RARE = set(
    """j_ceremonial j_diet_cola j_troubadour j_ring_master j_dna j_luchador j_seance j_red_card j_order j_bloodstone j_baron j_idol j_wee
j_hack j_flower_pot j_devious j_crazy j_obelisk j_madness j_vampire j_hit_the_road j_campfire j_mime j_steel_joker j_glass j_stone j_castle j_burnt
j_trading j_erosion j_matador j_throwback j_superposition j_sixth_sense j_marble j_8_ball j_loyalty_card j_dusk j_selzer j_certificate
j_merry_andy j_drunkard j_vagabond j_cartomancer j_riff_raff j_hologram j_lucky_cat j_onyx_agate j_arrowhead j_rough_gem j_trousers j_ancient
j_tribe j_family j_duo j_trio j_square j_runner j_ride_the_bus j_blackboard j_shoot_the_moon j_reserved_parking j_mail j_faceless j_hiker""".split()
)
VOUCHERS = {
    "v_illusion",
    "v_magic_trick",
    "v_planet_merchant",
    "v_planet_tycoon",
    "v_antimatter",
    "v_observatory",
    "v_telescope",
    "v_tarot_merchant",
    "v_tarot_tycoon",
    "v_petroglyph",
    "v_hieroglyph",
    "v_retcon",
    "v_directors_cut",
    "v_glow_up",
    "v_hone",
    "v_omen_globe",
    "v_crystal_ball",
}
BLINDS = {v + 1: k for k, v in M.IDS["blind"].items()}


def facts(obs, a, picks, deck):
    """What this position is about, from what the player sees."""
    state, ante = int(obs[:10].argmax()), int(obs[10])
    kind, name = KIND[state], exact.CANONICAL_ACTIONS[a]
    out = [f"deck:{deck}|{kind}|{ante}", f"move:{M.family(name)}|{ante}"]
    seen = lambda zone: [M.INV["center"].get(int(r[1]), "?") for r in M.group(obs, zone) if r[0] and not r[7]]  # noqa: E731
    out += [f"held:{k}|{kind}" for k in seen("jokers")] + [f"have:{k}|{kind}" for k in seen("consumables")]
    if kind == "play":
        out += [f"blind:{BLINDS.get(int(obs[17]))}|{ante}", f"blind:{BLINDS.get(int(obs[17]))}"]
        if name.startswith("PLAY_"):
            out += [f"hand:{name}", f"hand:{name}|{ante}"]
    if kind == "shop":
        out += [f"offer:{k}" for z in ("shop", "vouchers", "boosters") for k in seen(z)]
    if kind == "pack":
        out += [f"pack:{k}" for k in seen("pack")]
    if kind == "blind":
        out += [f"next:{int(obs[26])}|{int(obs[27])}"]
    return sorted(set(out))


class Scout(L.Ahead):
    def choices(self, model, dev):
        out = {}
        for i, root in enumerate(self.rows):
            if self.ids[i] < 0:
                out[i] = "cannot be replayed"
                continue
            on, b, packet = self.input_rows(self.reset([(i, 0)], False))
            if not all(self.verify(on, [i])):
                raise ValueError("replayed decision differs from the game")
            self.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            own = root["action"], tuple(root["picks"])
            root["hctx"], root["zone_counts"] = b[4][0].tolist(), packet.zone_counts[0].tolist()
            try:
                every = lb.successor_candidate_arms(
                    root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], lb.VMAP, packet, 0
                )
            except lb.CandidateTargetShortage as e:
                out[i] = str(e)
                continue
            classes = collections.defaultdict(set)
            for a, p in every:
                if lb.NAMES[a].startswith("PLAY_"):
                    classes[sum(1 << x for x in p)].add(lb.NAMES[a])
            others = lb.spread(own, every, packet, 3, np.random.default_rng(L.world(root, 0)), classes)
            still = tuple(range(int(packet.zone_counts[0, 1]))), tuple(range(int(packet.zone_counts[0, 0])))
            # an order that changes nothing is never a choice
            others = [
                (a, p)
                for a, p in others
                if not (a == exact.JOKER_ACTION and p == still[0] or a == exact.HAND_ACTION and p == still[1])
            ]
            others = [
                (a, p) for a, p in others if a != exact.HAND_ACTION
            ]  # the order of played cards is part of the play itself
            if root["kind"] == "play":  # the strongest plays by the exact preview, always among the choices
                best = sorted(
                    (k for k, m in enumerate(packet.plays[0]) if m > 0),
                    key=lambda k: (-packet.values[0, k, 1], -packet.values[0, k, 0]),
                )[:1]
                root["best_clear"] = float(packet.values[0, best[0], 1]) if best else None
                root["best_share"] = float(packet.values[0, best[0], 0]) if best else None
                mine = [k for k, m in enumerate(packet.plays[0]) if m > 0 and int(m) == sum(1 << x for x in own[1])]
                root["own_clear"] = (
                    float(packet.values[0, mine[0], 1]) if mine and lb.NAMES[own[0]].startswith("PLAY") else None
                )
            out[i] = [own, *others] if others else "nothing else to do"
        return out


@torch.no_grad()
def positions(model, dev, games, seen, rng, low=1, top=9):
    """The least seen positions of these games; `games` = [(seed, deck, made to try rare things)]"""
    n = len(games)
    env = L.BalatroVecEnv(n, threads=1, **exact.exact_options({**L.research_options(), "record": True}))
    core = env._core
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    see = exact.Buffers(core, n)
    live = np.ones(n, np.uint8)
    for i, g in enumerate(games):
        env.set_deck(i, g[1], 8)
    core.reset_active(np.array([g[0] for g in games], np.uint64), live, *buf)
    best, won, forced = [[] for _ in games], [None] * n, [set() for _ in games]
    done = [set() for _ in games]  # at most two forced purchases a game: it must stay a real game
    late = [collections.deque(maxlen=70) for _ in games]  # what came before a loss
    try:
        while live.any():
            try:
                on, b, packet, result = see.decide(model, dev, buf, live)
            except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                for i in {int(x[0]) for x in e.details}:
                    live[i] = 0
                continue
            a, p = lb.numpy_moves(result)
            a, p = a.copy(), p.copy()
            want = []
            for j, i in enumerate(on):
                state = int(b[0][j, :10].argmax())
                picks = [int(x) for x in p[j] if x >= 0]
                if state not in KIND or b[2][j].sum() < 2 or b[0][j, 10] < low:
                    continue
                idle = a[j] in L.ORDER and picks == list(range(len(picks)))
                if not idle and a[j] != exact.HAND_ACTION:
                    f = facts(b[0][j], int(a[j]), picks, games[i][1])
                    w = sum(1 / (1 + seen[k]) for k in f)
                    last = KIND[state] == "play" and float(b[0][j, 13]) <= 1
                    s = -np.log(rng.random() + 1e-300) / (
                        w * (2 if last else 1)
                    )  # smallest stay: a fair draw with these weights
                    want.append((j, i, s, f, state, picks))
                if games[i][2] and state == 3:  # try what is hardly ever bought
                    for k in np.flatnonzero(b[2][j]):
                        name = lb.NAMES[k]
                        if name.startswith(("BUY_", "REDEEM_")) and not name.startswith("BUY_USE"):
                            item = M.public_build_item(b[0][j], int(k))[0]
                            if (item in RARE or item in VOUCHERS) and (item, int(b[0][j, 10])) not in forced[i]:
                                forced[i].add((item, int(b[0][j, 10])))
                                if rng.random() < 0.4 and len(done[i]) < 2:
                                    done[i].add(item)
                                    a[j], p[j] = k, -1
                                    break
            if want:
                prints, scripts = core.policy_fingerprints(on, *buf), core.recorded_scripts([int(w[1]) for w in want])
                own_a, own_p = lb.numpy_moves(result)
                for (j, i, s, f, state, picks), script in zip(want, scripts, strict=True):
                    root = dict(
                        deck=games[i][1],
                        seed=games[i][0],
                        tried=games[i][2],
                        at=L._count(script),
                        ante=int(b[0][j, 10]),
                        state=state,
                        kind=KIND[state],
                        cash=float(b[0][j, 12]),
                        blind=int(b[0][j, 17]),
                        action=int(own_a[j]),
                        picks=[int(x) for x in own_p[j] if x >= 0],
                        script=script,
                        fingerprint=[int(v) for v in prints[j]],
                        facts=f,
                    )
                    late[i].append((s, root))
                    best[i] = sorted([*best[i], (s, root)], key=lambda x: x[0])[:PICK]
            if top < 9:
                live[on[b[0][:, 10] > top]] = 0
                stay = live[on] > 0
                on, a, p = on[stay], a[stay], p[stay]
                if not len(on):
                    break
            acts, picks = np.full(n, -1, np.int32), np.full((n, exact.WIDTH), -1, np.int32)
            acts[on], picks[on] = a, p
            info = core.step_active(acts, picks, live, *buf)
            if info["illegal"][on].any():
                raise RuntimeError("illegal move in the game")
            for i in on:
                if any(info[k][i] for k in L.BAD):
                    live[i] = 0
            for i, (w, _) in exact.successor_terminal_status(info, live):
                won[i] = bool(w)
                live[i] = 0
    finally:
        env.close()
    for i, w in enumerate(won):
        if w is False:
            have = {r["at"] for _, r in best[i]}
            best[i] += sorted([x for x in late[i] if x[1]["at"] not in have], key=lambda x: x[0])[:LOST]
    roots = [dict(r, game_won=won[i]) for i, v in enumerate(best) for _, r in v]
    for r in roots:
        seen.update(r["facts"])
    return roots


def main():
    out, part, parts, dev, n = (
        pathlib.Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4],
        int(sys.argv[5]),
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = Scout(320, rec, 5) if dev == "cuda" else Scout(96, rec)
    if dev == "cuda":
        a.encoder = lb.HalfPrecision
    else:
        from cpu_encoder import encoder

        a.encoder = encoder(model, "bf16", 1)
    a.corrected(model)
    focus = (
        sys.argv[6] if len(sys.argv) > 6 else None
    )  # DECK or DECK:FROM-TO, one weak spot (weak_spots.py) on seeds of its own; antes 1-3 if not said
    spot = (
        (focus.split(":")[0], *(map(int, focus.split(":")[1].split("-")) if ":" in focus else (1, 3)))
        if focus
        else None
    )
    head = json.loads(
        json.dumps(
            dict(
                schema=SCHEMA,
                native=rec["native"],
                model=L.MODEL_SHA,
                base=BASE,
                worlds=L.WORLDS,
                screen=L.SCREEN,
                confirm=L.CONFIRM,
                extra=EXTRA,
                part=[part, parts],
                games=n,
                **(dict(focus=focus) if focus else {}),
            )
        )
    )
    seen, first = collections.Counter(), 0
    if out.exists():
        lines = out.read_text().splitlines()
        assert json.loads(lines[0]) == head
        for x in lines[1:]:
            r = json.loads(x)
            if "round" in r:
                first = r["round"] + 1
            else:
                seen.update(r["root"]["facts"])
    else:
        out.write_text(json.dumps(head) + "\n")
    begin, total = time.monotonic(), 0
    for turn in range(first, SEEDS * 15 // (n * parts)):
        ids = [(turn * parts + part) * n + k for k in range(n)]
        # deck, seed and trying rare things vary independently
        games = [(BASE + g // 15, L.DECKS[g % 15], bool((g // 15) % 2)) for g in ids]
        if focus:
            games = [(BASE + 50_000 + g, spot[0], bool(g % 2)) for g in ids]
        roots = positions(
            model, dev, games, seen, np.random.default_rng([turn, part, 7]), *(spot[1:] if spot else (1, 9))
        )
        size = 32 if dev == "cuda" else 8
        for s in range(0, len(roots), size):
            chunk = roots[s : s + size]
            rows = L.search(a, model, dev, chunk)
            sure = [i for i, r in enumerate(rows) if r.get("better") or r.get("keep")]
            if sure:  # the third, last look
                mv = {i: ((rows[i]["root"]["action"], tuple(rows[i]["root"]["picks"])), rows[i]["rival"]) for i in sure}
                got = a.outcomes(model, dev, [(i, m, 200 + w) for i in sure for m in mv[i] for w in range(EXTRA)])
                for i in sure:
                    x, y = ([got[i, m, 200 + w] for w in range(EXTRA)] for m in mv[i])
                    g, e, k = L.gain(x, y)
                    sign = 1 if rows[i].get("better") else -1
                    rows[i].update(
                        third=[x, y],
                        third_gain=round(g, 4),
                        third_error=round(e, 4),
                        proven=bool(k >= EXTRA - 2 and sign * g >= 0.015 and sign * g > 2.5 * e),
                    )
            with out.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            total += len(rows)
        with out.open("a") as f:
            f.write(json.dumps(dict(round=turn)) + "\n")
        print(turn, total, round(time.monotonic() - begin), "s", flush=True)


if __name__ == "__main__":
    main()
