"""Audit genuine own recorded decisions against verified teacher labels.

Read one SQLite snapshot, reconstruct public native observations only, reject
fingerprint mismatches, and distinguish plans/confirmation from broad visits.
No policy inference, hidden identities, original RNG, or GPU is used.
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import zlib

import antezero_sim as sim
import numpy as np
from antezero_agent.env import ACTIONS, IDS
from own_terminal_teacher import BASE, Native

COUNTER = collections.Counter
INV = {k: {v + 1: n for n, v in d.items()} for k, d in IDS.items()}
GROUPS = {name: (off, rows, cols) for name, off, rows, cols in sim.balatro_obs_layout()[0]}
SETS = {
    "scaling_play": "j_ride_the_bus j_green_joker j_supernova j_runner j_square j_wee j_trousers j_obelisk j_vampire j_hiker j_dna j_lucky_cat",
    "scaling_discard": "j_green_joker j_ride_the_bus j_castle j_yorick j_ramen j_burnt j_hit_the_road",
    "scaling_shop": "j_constellation j_red_card j_hologram j_campfire j_flash j_madness j_caino j_glass j_fortune_teller",
    "copy": "j_blueprint j_brainstorm",
    "retrigger": "j_mime j_hack j_dusk j_selzer j_sock_and_buskin j_hanging_chad",
    "order": "j_blueprint j_brainstorm j_cavendish j_photograph j_baron j_mime j_shoot_the_moon j_blackboard j_stencil j_card_sharp",
    "economy": "j_egg j_delayed_grat j_business j_todo_list j_rocket j_cloud_9 j_gift j_reserved_parking j_mail j_to_the_moon j_golden j_ticket j_rough_gem j_matador j_satellite j_trading j_vagabond",
    "held": "j_baron j_mime j_shoot_the_moon j_blackboard j_raised_fist j_reserved_parking",
}
SETS = {k: set(v.split()) for k, v in SETS.items()}
TARGET = {
    "scaling_play": {"PLAY"},
    "scaling_discard": {"PLAY", "DISCARD"},
    "scaling_shop": {"BUY", "BUY_USE", "USE_CONS", "SELL_JOKER", "SELL_CONS", "REROLL", "SKIP_PACK", "SKIP"},
    "copy": {"REORDER"},
    "retrigger": {"PLAY", "REORDER"},
    "order": {"REORDER"},
    "economy": {"PLAY", "DISCARD", "SELL_JOKER", "SELL_CONS", "BUY", "BUY_USE", "SKIP", "END_SHOP"},
    "held": {"PLAY", "DISCARD"},
    "hidden_hand": {"PLAY", "DISCARD"},
    "hidden_joker": {"PLAY", "REORDER", "SELL_JOKER"},
    "planet": {"BUY", "BUY_USE", "USE_CONS", "SELL_CONS", "PICK"},
    "tarot": {"BUY", "BUY_USE", "USE_CONS", "SELL_CONS", "PICK"},
    "spectral": {"BUY", "BUY_USE", "USE_CONS", "SELL_CONS", "PICK"},
    "skip_tag": {"SELECT", "SKIP"},
    "active_boss": {"PLAY", "DISCARD"},
}
PLANETS = set(
    "c_" + x for x in "mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris".split()
)
SPECTRALS = set(
    "c_" + x
    for x in "ankh aura black_hole cryptid deja_vu ectoplasm familiar grim hex immolate incantation medium ouija sigil soul talisman trance wraith".split()
)
SOURCES = (
    "own_blind_teacher",
    "own_blind_teacher_extended",
    "own_boss_teacher",
    "own_action_teacher",
    "early_strategic_teacher",
    "strategic_value_teacher",
    "coverage_teacher",
    "consumable_terminal_teacher",
    "skip_terminal_teacher",
    "backtrack_teacher",
    "strategic_pairs",
)
PLANS = ("consumable_terminal_teacher.plan", "skip_terminal_teacher.plan")


def family(name):
    for prefix in (
        "SELL_JOKER",
        "SELL_CONS",
        "BUY_USE",
        "USE_CONS",
        "REORDER",
        "JOKER_FRONT",
        "JOKER_BACK",
        "PLAY",
        "DISCARD",
        "SELECT",
        "SKIP_PACK",
        "SKIP",
        "BUY",
        "REROLL",
        "REDEEM",
        "OPEN",
        "PICK",
        "END_SHOP",
    ):
        if name.startswith(prefix):
            return "REORDER" if prefix in ("JOKER_FRONT", "JOKER_BACK") else prefix
    return name


def snapshot(n, seed):
    rng = np.random.default_rng(seed)
    buckets = collections.defaultdict(list)
    totals = COUNTER()
    with sqlite3.connect(f"file:{BASE / 'overnight_coverage.sqlite3'}?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        groups = db.execute("SELECT run,count(*) FROM games GROUP BY run").fetchall()
        if len(groups) != 1:
            raise RuntimeError(f"multiple source runs: {groups}")
        run, count = groups[0]
        for (blob,) in db.execute("SELECT payload FROM games WHERE run=?", (run,)):
            ep = json.loads(zlib.decompress(blob))
            if not ep["outcome"]["terminated"] or ep["outcome"]["truncated"]:
                continue
            totals["eligible_games"] += 1
            for row in ep["roots"]:
                totals["recorded_roots"] += 1
                totals.update(f"legal:{f}" for f in row["opportunities"])
                totals.update([f"chosen:{family(ACTIONS[row['action']])}"])
                # Reservoir at most 5 roots in a deck/ante/phase/outcome bucket.
                key = row["deck"], row["ante"], row["family"], ep["outcome"]["won"]
                m = f"bucket:{key}"
                totals[m] += 1
                if len(buckets[key]) < 5:
                    buckets[key].append(row)
                else:
                    at = int(rng.integers(totals[m]))
                    if at < 5:
                        buckets[key][at] = row
    keys = list(buckets)
    rng.shuffle(keys)
    used, out = set(), []
    for _ in range(5):
        for key in keys:
            for r in buckets[key]:
                if (r["deck"], r["seed"]) not in used:
                    used.add((r["deck"], r["seed"]))
                    out.append(r)
                    break
            if len(out) == n:
                return json.loads(run), count, totals, out
    return json.loads(run), count, totals, out


def group(obs, name):
    offset, rows, cols = GROUPS[name]
    return obs[offset : offset + rows * cols].reshape(rows, cols)


def visible(obs, name):
    return [INV["center"].get(int(r[1]), "unknown") for r in group(obs, name) if r[0] and not r[7]]


def named_actions(obs, mask):
    return {family(ACTIONS[i]) for i in np.flatnonzero(mask)}


def details(obs, mask):
    owned = set(visible(obs, "jokers"))
    shop = set(visible(obs, "shop")) | set(visible(obs, "pack"))
    offered = {k for k in shop if k.startswith("j_")}
    cons = {k for k in set(visible(obs, "consumables")) | shop if k.startswith("c_") and k != "c_base"}
    legal = named_actions(obs, mask)
    tags = set()
    if "SKIP" in legal and int(obs[26]) in (1, 2):
        tags.add(INV["tag"].get(int(obs[7864 + int(obs[26]) - 1]), "unknown"))
    boss = INV["blind"].get(int(obs[17]), "none") if obs[18] else None
    h = {k for k, ids in SETS.items() if owned & ids}
    h.update(
        k
        for k, yes in (
            ("hidden_hand", any(r[0] and r[7] for r in group(obs, "hand"))),
            ("hidden_joker", any(r[0] and r[7] for r in group(obs, "jokers"))),
            ("planet", bool(cons & PLANETS)),
            ("tarot", bool(cons - PLANETS - SPECTRALS)),
            ("spectral", bool(cons & SPECTRALS)),
            ("skip_tag", bool(tags)),
            ("active_boss", bool(boss)),
        )
        if yes
    )
    return dict(
        owned=owned,
        offered=offered,
        consumables=cons,
        tags=tags,
        boss=boss,
        upcoming=INV["blind"].get(int(obs[27]), "none"),
        legal=legal,
        mechanics={m for m in h if TARGET[m] & legal},
    )


def action(arm):
    return (arm, ()) if isinstance(arm, int) else (int(arm[0]), tuple(arm[1]))


def touched_item(obs, act):
    name = ACTIONS[act]
    for prefix, zone in (
        ("BUY_USE_", "shop"),
        ("BUY_", "shop"),
        ("SELL_JOKER_", "jokers"),
        ("SELL_CONS_", "consumables"),
        ("USE_CONS_", "consumables"),
        ("PICK_", "pack"),
        ("REDEEM_", "vouchers"),
    ):
        if name.startswith(prefix):
            slot = int(name[len(prefix) :])
            rows = group(obs, zone)
            if slot < len(rows) and rows[slot, 0] and not rows[slot, 7]:
                return INV["center"].get(int(rows[slot, 1]))
    return None


def labels():
    out = []
    for stem in SOURCES + PLANS:
        path = BASE / f"{stem}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for record in data.get("roots", []) if isinstance(data, dict) else data:
            root = record.get("root", record)
            if "fingerprint" not in root or "script" not in root:
                continue
            is_plan = stem in PLANS
            aa = record.get("confirmation_actions", record.get("actions", []))
            if stem == "skip_terminal_teacher.plan":
                aa = [ACTIONS.index("SELECT_BLIND"), ACTIONS.index("SKIP_BLIND")]
            if is_plan:
                arms = aa
            else:
                conf = record.get("confirmation")
                if not conf or len(conf) != len(aa):
                    continue
                arms = [
                    a for a, v in zip(aa, conf, strict=True) if isinstance(v, list) and any(x is not None for x in v)
                ]
            if arms:
                out.append((stem, root, arms, is_plan))
    return out


def replay(rows, slots):
    native = Native(rows, slots)
    try:
        for i in range(0, len(rows), slots):
            inds = [j for j in range(i, min(i + slots, len(rows))) if native.ids[j] >= 0]
            if not inds:
                continue
            active = native.reset([(j, 0) for j in inds], False)
            on = np.flatnonzero(active)
            for lane, j, good in zip(on, inds, native.verify(on, inds), strict=True):
                if good:
                    yield j, native.buf[0][lane], native.buf[2][lane]
    finally:
        native.close()


def tally_state(counters, d):
    for k in ("owned", "offered", "consumables", "tags", "legal", "mechanics"):
        counters[k].update(d[k])
    if d["boss"]:
        counters["boss"].update([d["boss"]])
    counters["upcoming"].update([d["upcoming"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=600)
    p.add_argument("--slots", type=int, default=48)
    args = p.parse_args()
    run, games, total, roots = snapshot(args.roots, 20261226)
    reports = labels()
    opportunities, confirmed, planned = (collections.defaultdict(COUNTER) for _ in range(3))
    by_source, verified, candidate = COUNTER(), COUNTER(), []
    for j, obs, mask in replay(roots, args.slots):
        verified["sample"] += 1
        d = details(obs, mask)
        tally_state(opportunities, d)
        candidate.append((roots[j], d))
    for j, obs, mask in replay([r for _, r, _, _ in reports], args.slots):
        stem, _, arms, plan = reports[j]
        verified[stem] += 1
        d = details(obs, mask)
        counts = planned if plan else confirmed
        tally_state(counts, d)
        chosen = set()
        for arm in arms:
            a, ptr = action(arm)
            if not mask[a]:
                continue
            f = family(ACTIONS[a])
            chosen.add(f)
            counts["arms"].update([f])
            target = touched_item(obs, a)
            if target:
                counts["targeted_items"].update([target])
            if ptr:
                counts["pointer"].update([f"{f}:{len(ptr)}"])
            if f == "REORDER":
                counts["order_kind"].update(["explicit_reorder"])
        counts["label_mechanics"].update(m for m in d["mechanics"] if TARGET[m] & chosen)
        by_source[stem] += 1
    # Greedy curriculum, one state per independent source game, prioritizing
    # underrepresented mechanic/action intersections and all deck/ante strata.
    seen, curriculum, selected = set(), [], COUNTER()
    for _ in range(min(120, len(candidate))):
        available = [(r, d) for r, d in candidate if (r["deck"], r["seed"]) not in seen and d["mechanics"]]
        if not available:
            break
        r, d = min(
            available,
            key=lambda x: (
                min(confirmed["label_mechanics"][m] + selected[m] for m in x[1]["mechanics"]),
                selected[(x[0]["deck"], x[0]["ante"])],
                x[0]["seed"],
            ),
        )
        targets = sorted(d["mechanics"], key=lambda m: confirmed["label_mechanics"][m] + selected[m])
        focus = targets[0]
        seen.add((r["deck"], r["seed"]))
        selected[focus] += 1
        selected[(r["deck"], r["ante"])] += 1
        curriculum.append(dict(root=r, focus=focus, actions=sorted(TARGET[focus] & d["legal"])))
    result = dict(
        source_run=run,
        completed_games=games,
        observed_totals={k: v for k, v in total.items() if not k.startswith("bucket:")},
        requested_sample=len(roots),
        requested_report_roots=COUNTER(s for s, *_ in reports),
        verified=verified,
        opportunities=opportunities,
        confirmed=confirmed,
        planned=planned,
        by_source=by_source,
        curriculum_counts={k: v for k, v in selected.items() if isinstance(k, str)},
        curriculum=curriculum,
    )
    path = BASE / "mechanic_coverage_audit.json"
    path.write_text(json.dumps(result, indent=2))
    print("verified", verified)
    print("actual mechanics", opportunities["mechanics"])
    print("confirmed action intersections", confirmed["label_mechanics"])
    print("plans", planned["label_mechanics"])
    print("curriculum", result["curriculum_counts"])


if __name__ == "__main__":
    main()
