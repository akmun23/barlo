"""Own natural final-blind rescue nominations; full terminal teacher reused."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
from pathlib import Path

import antezero_sim as sim
import mechanic_terminal_teacher as mech
import numpy as np
import torch
from antezero_agent.env import ACTIONS
from capacity_budget import budget_policy, step_public
from computed import load_policy
from label_journal import sha
from own_action_teacher import allowed
from own_terminal_teacher import BASE, MODEL, Native, worlds
from own_unified_preferences import seed_group
from train_blind_preferences import canonical, macro

STEM = "last_blind_rescue_teacher"
PLAN = BASE / f"{STEM}.plan.json"
SOURCE = BASE / "overnight_coverage.jsonl.gz"
STAGES = (8430, 8431)
V8 = "9f66efff043f38844f8f8c009b3bce8c9e888c8df2abdd65be89510eeaa3ebfe"
PLAY, DISCARD = ACTIONS.index("PLAY"), ACTIONS.index("DISCARD")
WEAK = ("b_black", "b_nebula", "b_plasma", "b_painted")


def prior():
    seeds, fps = set(), set()
    for path in [*BASE.glob("*.plan.json"), *BASE.glob("*teacher*.json"), BASE / "strategic_racing.json"]:
        if path == PLAN or not path.is_file():
            continue
        doc = json.loads(path.read_text())
        rows = doc.get("roots", []) if isinstance(doc, dict) else doc
        for e in rows:
            if not isinstance(e, dict):
                continue
            r = e.get("root", e)
            if "fingerprint" in r and "script" in r:
                seeds.update((seed_group(r), str(r["seed"])))
                fps.add(tuple(r["fingerprint"]))
    return seeds, fps


def source():
    used, fps = prior()
    buckets = collections.defaultdict(list)
    for line in gzip.open(SOURCE, "rt"):
        ep = json.loads(line)
        if not ep["outcome"]["terminated"] or ep["outcome"]["won"] or ep["outcome"]["truncated"]:
            continue
        # Keep the disjoint odd reserve, except released Nebula seeds not
        # in its finalized shop plan. Never overlap canonical lineages.
        if int(ep["seed"]) % 2 == 0 and ep["deck"] != "b_nebula":
            continue
        roots = [
            r
            for r in ep["roots"]
            if r["family"] == "hand"
            and r["ante"] == ep["outcome"]["ante"]
            and (ACTIONS[r["action"]].startswith("PLAY") or r["action"] == DISCARD)
            and seed_group(r) not in used
            and str(r["seed"]) not in used
            and tuple(r["fingerprint"]) not in fps
        ]
        if roots:
            # Final recorded hand opportunity, not hidden future score/hand.
            root = max(roots, key=lambda r: len(r["script"]))
            buckets[root["deck"], root["ante"]].append(root)
    rows = []
    rng = np.random.default_rng(8430)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets, key=lambda k: (k[0] not in WEAK, k[1] > 4, k))
    while keys:
        for key in list(keys):
            if buckets[key]:
                rows.append(buckets[key].pop())
            else:
                keys.remove(key)
    return rows


def candidate_arms(root, plays, values, mask, spec, vmap):
    base = macro(root["action"], root["picks"])
    if not allowed(*base, mask, spec, vmap):
        return []
    ranked = sorted((k for k, m in enumerate(plays) if m > 0), key=lambda k: (values[k, 1], values[k, 0]), reverse=True)
    if not ranked:
        return []

    def action(k):
        return macro(PLAY, [i for i in range(24) if int(plays[k]) & (1 << i)])

    best = [action(k) for k in ranked[:2]]
    worst = action(ranked[-1])
    arms = [base, *best, worst]
    # Preserve a good visible hand subset and discard the complement. Native
    # legal selection bits prevent inventing cards or targets.
    if mask[DISCARD]:
        bits = int(spec[vmap[DISCARD], 2])
        for k in ranked[:2]:
            picks = [i for i in range(24) if bits & (1 << i) and not int(plays[k]) & (1 << i)][:5]
            if picks:
                arms.append(macro(DISCARD, picks))
    unique = {}
    for a in arms:
        if allowed(*a, mask, spec, vmap):
            unique.setdefault(canonical(a), a)
    return list(unique.values())


def successor_candidate_arms(root, obs, plays, values, mask, spec, vmap, packet=None, packet_row=0):
    """Dormant complete-legal successor round nomination, no historical plan changes.

    Material sales and short Psychic plays can beat an immediate score-only
    shortlist. Include all visible opportunities with fixed public structure;
    unknown face-down sales are candidates, never inferred identities.
    Caller must use the separately qualified successor schema and retain all
    these arms in independent terminal confirmation (not a top-three score cut).
    """
    from mechanic_coverage_audit import INV, group
    from own_action_teacher import successor_legal_shape

    base = macro(root["action"], root["picks"])
    if not successor_legal_shape(*base, mask, spec, vmap):
        return []
    arms = candidate_arms(root, plays, values, mask, spec, vmap) or [base]
    arms.extend(mech.successor_reorder_arms(mask,spec,vmap,packet,packet_row))
    scalar = group(obs, "scalars")[0]
    if scalar[18] and not scalar[19]:
        for i, card in enumerate(group(obs, "jokers")):
            if card[0] and (card[7] or (not card[6] and INV["center"].get(int(card[1])) == "j_luchador")):
                arms.append(macro(ACTIONS.index(f"SELL_JOKER_{i}"), ()))
        if INV["blind"].get(int(scalar[17])) == "bl_psychic":
            # Matador's debuffed-hand payout and partial cycling are both
            # material even though these plays score zero immediately.
            if mask[PLAY]:
                bits = int(spec[vmap[PLAY], 2])
                arms.extend(macro(PLAY, (i,)) for i in range(24) if bits & (1 << i))
                for m in plays[:2]:
                    cards = [i for i in range(24) if int(m) > 0 and int(m) & (1 << i)]
                    arms.extend(macro(PLAY, cards[:k]) for k in range(2, min(len(cards), 5)))
    return list(dict.fromkeys(a for a in arms if successor_legal_shape(*a, mask, spec, vmap)))


def probe(g, arm, world):
    # Independent public-root redeals; no original hidden future read.
    h = g.clone()
    h.resample_hidden(world)
    old = h.blinds_cleared
    target = max(1.0, h.blind_chips)
    total = h.chips
    try:
        for code in mech.commands(arm, 0):
            if code is None:
                return None
            step_public(h, code)
        total = max(total, h.chips)
        steps = 0
        while h.phase == "round" and not h.is_terminal() and h.blinds_cleared == old:
            move = budget_policy(h)
            if move is None:
                return None
            step_public(h, move)
            total = max(total, h.chips)
            steps += 1
            if steps > 12:
                return None
        clear = bool(h.blinds_cleared > old or h.run_won)
        return [clear, max(1.0, total / target) if clear else total / target]
    except (ValueError, RuntimeError):
        return None


def nomination_world(seed, index):
    """Keep old short worlds; domain-hash long public identities to leave RNG-key room."""
    identity = f"LAST-BLIND-NOM-{seed}-{index}"
    raw = identity.encode("utf-8")
    # Native stream names are concatenated with the seed in a 63-byte Key.
    # At most 32 seed bytes leaves 31 for stream names (V19 targets need 23).
    if len(raw) <= 32:
        return identity
    return "RB" + hashlib.blake2b(raw, digest_size=12, person=b"barlo-rescue-v1").hexdigest()


def nominate(g, arms, seed):
    probe_worlds = [nomination_world(seed, k) for k in range(2)]
    vals = [[probe(g, a, world) for world in probe_worlds] for a in arms]
    if any(v is None for v in vals[0]):
        return None

    def score(v):
        return (sum(x[0] for x in v), float(np.mean([min(x[1], 1.0) for x in v])))

    good = [i for i in range(1, len(arms)) if all(v is not None for v in vals[i])]
    if not good:
        return None
    best, worst = max(good, key=lambda i: score(vals[i])), min(good, key=lambda i: score(vals[i]))
    before, after = score(vals[0]), score(vals[best])
    positive = after[0] > before[0] or after[1] > before[1] + 0.15
    # Keep one adverse comparator; if no better proxy exists, retain as an
    # explicitly nominated control rather than an invented positive.
    ids = list(dict.fromkeys([0, best, worst]))
    evidence = dict(
        proxy_positive=positive, proxy_before=before, proxy_best=after, proxy_worlds=2, proxies=[vals[i] for i in ids]
    )
    if any(w.startswith("RB") for w in probe_worlds):
        evidence["proxy_seeds"] = probe_worlds
    return [arms[i] for i in ids], evidence


def plan():
    if sha(next(Path(sim.__file__).parent.glob("*.so"))) != V8:
        raise RuntimeError("requires exact V8 wheel")
    torch.set_num_threads(2)
    rows = source()
    vmap = None
    possible = []
    checked = collections.Counter()
    for start in range(0, min(len(rows), 480), 32):
        batch = rows[start : start + 32]
        native = Native(batch, 32)
        try:
            if vmap is None:
                model, _ = load_policy(str(MODEL), native.env.groups, "cpu")
                vmap = model.sel_vmap.cpu().numpy().copy()
                del model
            inds = [i for i in range(len(batch)) if native.ids[i] >= 0]
            if not inds:
                continue
            on, b, c = native.input_rows(native.reset([(i, 0) for i in inds], False))
            for lane, i, ok in zip(on, inds, native.verify(on, inds), strict=True):
                checked["replayed"] += 1
                if not ok:
                    checked["fingerprint_mismatch"] += 1
                    continue
                arms = candidate_arms(batch[i], c[2][lane], c[3][lane], b[2][lane], b[3][lane], vmap)
                if len(arms) < 2:
                    continue
                q = nominate(mech.visible_game(native, i), arms, seed_group(batch[i]))
                if q is not None:
                    cs, ev = q
                    possible.append(
                        dict(
                            root=dict(batch[i], focus="rescue_positive" if ev["proxy_positive"] else "rescue_control"),
                            actions=cs,
                            evidence=ev,
                        )
                    )
                    checked["positive" if ev["proxy_positive"] else "control"] += 1
        finally:
            native.close()
        if checked["positive"] >= 100 and checked["control"] >= 35:
            break
    selected = []
    used = set()
    bydeck = collections.Counter()
    byante = collections.Counter()
    for positive, quota in ((True, 88), (False, 24)):
        bank = [x for x in possible if x["evidence"]["proxy_positive"] == positive]
        while bank and sum(x["evidence"]["proxy_positive"] == positive for x in selected) < quota:
            j = min(
                range(len(bank)),
                key=lambda i: (
                    bydeck[bank[i]["root"]["deck"]],
                    byante[bank[i]["root"]["ante"]],
                    bank[i]["root"]["deck"] not in WEAK,
                    bank[i]["root"]["ante"] > 4,
                    -(bank[i]["evidence"]["proxy_best"][0] - bank[i]["evidence"]["proxy_before"][0]) if positive else 0,
                ),
            )
            e = bank.pop(j)
            r = e["root"]
            seed = seed_group(r)
            if seed in used:
                continue
            used.add(seed)
            selected.append(e)
            bydeck[r["deck"]] += 1
            byante[r["ante"]] += 1
    native = Native([e["root"] for e in selected], 32)
    try:
        good = mech.actor_check(native, {i: e["actions"] for i, e in enumerate(selected)})
        out = [e for i, e in enumerate(selected) if all((i, a) in good for a in e["actions"])]
    finally:
        native.close()
    report = dict(
        source_path=SOURCE.name,
        source_sha=sha(SOURCE),
        model_sha=sha(MODEL),
        ranker_sha=sha(mech.RANKER),
        wheel_sha=V8,
        stages=STAGES,
        source_candidates=len(rows),
        checked=checked,
        roots=out,
    )
    mech.atomic(PLAN, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "roots"}
            | dict(
                roots=len(out),
                arms=sum(len(e["actions"]) for e in out),
                positive=sum(e["evidence"]["proxy_positive"] for e in out),
                decks=collections.Counter(e["root"]["deck"] for e in out),
                antes=collections.Counter(e["root"]["ante"] for e in out),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    if not PLAN.exists():
        plan()
    else:
        if json.loads(PLAN.read_text())["ranker_sha"] != sha(mech.RANKER):
            raise RuntimeError("immutable rescue plan ranker changed")
        mech.PLAN, mech.STEM = PLAN, STEM
        mech.worlds = lambda i, stage, n: worlds(i, stage + 160, n)
        mech.main()
