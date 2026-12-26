"""Dormant public-root nominations only. Keep all arms for independent comparison.

Incomplete by design: no legacy Joker moves, exhaustive play/discard subsets,
factorial orders, multi-step lines or inferred hidden identities. Large target
sets sample feature contrasts, not every combination. Hold means taking an
existing alternative without consuming/selling that slot now, not a new verb.
"""

from collections import defaultdict

import numpy as np
import successor_actor as s
import torch
from last_blind_rescue_teacher import successor_candidate_arms as rescue
from mechanic_coverage_audit import INV, SETS, family, group
from mechanic_terminal_teacher import successor_reorder_arms
from nebula_loss_shop_teacher import ACTIONS, BUILD_ZONES, build_selections, public_build_item
from own_action_teacher import successor_legal_shape

NAMES = s.CANONICAL_ACTIONS
PLAY, DISCARD = map(NAMES.index, ("PLAY", "DISCARD"))
DECLARED = tuple(i for i, name in enumerate(NAMES) if name.startswith("PLAY_"))
VMAP = tuple(v for _, v in s.NATIVE_SELECTOR_MAP)


def _key(row):
    return INV["center"].get(int(row[1])) if row[0] and not row[7] else None


def _features(row):
    if not row[0] or row[7]:
        return ()
    # Enhancement, edition, seal, debuff, rank and suit. No hidden tie breaks.
    return (_key(row) or "", *map(int, row[[4, 5, 6, 2, 3]]))


def _front(cards, prefix):
    return prefix + tuple(i for i in cards if i not in prefix)


def _contrasts(cards, hand, lo, hi, locked):
    """Each size, both ends of rank/suit and modifier groups, every singleton."""
    fixed = tuple(i for i in cards if i in locked)
    free = tuple(i for i in cards if i not in locked)
    features = {i: _features(hand[i]) for i in free}
    for size in range(max(lo, len(fixed)), min(hi, len(cards)) + 1):
        need = size - len(fixed)
        if need == 1:
            for i in free:
                yield fixed + (i,)
        else:
            for offset in (0, 4, 5):
                order = sorted(free, key=lambda i: features[i][offset:] + features[i][:offset])
                for seq in (order, order[::-1]):
                    yield fixed + tuple(seq[:need])


def _pointer_orders(a, orders, spec, ctx):
    """Batch one verb through the actor's actual prefix and STOP masks."""
    vi = VMAP[a]
    if vi < 0 or spec[vi, 1] < 0:
        # Non-selection macros have no pointer. Never index selector -1:
        # the last selector is the independent full-hand reorder gate.
        yield from (p for p in orders if not p)
        return
    lo, hi, bits = map(int, spec[vi])
    n = len(orders)
    eligible = ((bits >> torch.arange(s.WIDTH)) & 1).bool().expand(n, -1)
    required = eligible & torch.tensor([(int(c) & 512) != 0 for c in ctx[: s.WIDTH]])
    if a in (s.HAND_ACTION, s.JOKER_ACTION):
        required.zero_()
    masker = declared = None
    if family(NAMES[a]) == "PLAY":
        target = len(s.NATIVE_HAND_NAMES) if a == PLAY else DECLARED.index(a)
        host = np.tile(ctx, (n, 1))
        declared = torch.arange(n)
        masker = s.hs.HandMasker(
            torch.from_numpy(host).long(), torch.full((n,), target), boss=True, ctx_host=host
        )
    chosen = torch.zeros_like(eligible)
    done = torch.zeros(n, dtype=torch.bool)
    valid = ~done
    for k in range(max(map(len, orders)) + 1):
        allowed = s.allowed(chosen, done, lo, hi, eligible, required, masker, declared)
        pick = torch.tensor([p[k] if k < len(p) else s.WIDTH for p in orders])
        valid &= allowed[torch.arange(n), pick]
        done |= pick == s.WIDTH
        chosen[~done, pick[~done]] = True
    yield from (p for p, ok in zip(orders, valid.tolist(), strict=True) if ok)


def successor_candidate_arms(root, obs, plays, values, mask, spec, vmap, packet=None, packet_row=0):
    """Teacher API. Requires recorded native hctx and zone_counts or packet counts."""
    if tuple(vmap) != VMAP or tuple(ACTIONS) != NAMES[: len(ACTIONS)]:
        raise ValueError("successor action/selector mismatch")
    counts = packet.zone_counts[packet_row] if packet is not None else root["zone_counts"]
    s.validate_specs(mask[None], spec[None], np.asarray([counts]))
    ctx = np.asarray(root["hctx"])
    if ctx.shape != (32,) or ctx.dtype.kind not in "iu" or not np.array_equal(ctx, ctx.astype(np.int32)):
        raise ValueError("invalid native hctx")
    ctx = ctx.astype(np.int32)
    base = root["action"], tuple(root["picks"])
    s.pad_macro(*base)
    if not successor_legal_shape(*base, mask, spec, vmap):
        return []
    hand = group(obs, "hand")
    jokers = group(obs, "jokers")
    locked = {i for i in range(s.WIDTH) if ctx[i] & 512}
    proposals = defaultdict(dict)

    def add(a, p):
        if successor_legal_shape(a, p, mask, spec, vmap):
            proposals[a][tuple(p)] = None

    add(*base)
    if (mask[PLAY] or mask[DISCARD]) and base[0] not in (s.HAND_ACTION, s.JOKER_ACTION):
        for arm in rescue(root, obs, plays, values, mask, spec, vmap, packet, packet_row):
            add(*arm)
    else:
        for arm in successor_reorder_arms(mask, spec, vmap, packet, packet_row):
            add(*arm)

    inherited = set(proposals.get(PLAY, ()))
    if family(NAMES[base[0]]) == "PLAY":
        inherited.add(base[1])
    public_sets = tuple(dict.fromkeys(int(m) for m in plays if m > 0))
    for a in map(int, np.flatnonzero(mask)):
        name = NAMES[a]
        verb = family(name)
        if name.startswith(("JOKER_FRONT_", "JOKER_BACK_", "JOKER_RIGHT_")):
            continue
        lo, hi, bits = map(int, spec[vmap[a]]) if vmap[a] >= 0 else (0, -1, 0)
        cards = tuple(i for i in range(s.WIDTH) if bits >> i & 1)
        if a == s.JOKER_ACTION:
            for i in cards:
                key = _key(jokers[i])
                if key in SETS["copy"] and not jokers[i, 6]:
                    for j in cards:
                        if i != j:
                            add(a, _front(cards, (i, j) if key == "j_blueprint" else (j,)))
        elif a == s.HAND_ACTION:
            for i in cards:
                add(a, _front(cards, (i,)))
            order = tuple(sorted(cards, key=lambda i: _features(hand[i])))
            add(a, order)
            add(a, order[::-1])
        elif verb in ("PLAY", "DISCARD"):
            if verb == "PLAY":
                for p in sorted(inherited):
                    add(a, p)
            for p in _contrasts(cards, hand, lo, hi, locked):
                add(a, p)
            # Keep each public play as a possible Burnt discard, including
            # low-score types. Declarations get their own STOP check below.
            for m in public_sets:
                add(a, tuple(i for i in cards if m >> i & 1 or i in locked))
            if a == DISCARD:
                ranks = defaultdict(list)
                for i in cards:
                    if hand[i, 0] and not hand[i, 7] and hand[i, 2]:
                        ranks[hand[i, 2]].append(i)
                for same in ranks.values():
                    for n in range(2, min(len(same), hi) + 1):
                        add(a, tuple(same[:n]))
        elif verb in BUILD_ZONES:
            item, _ = public_build_item(obs, a)
            if hi < 0 or len(cards) <= 5:
                targets = build_selections(a, item, mask, spec, vmap, successor_legal_shape)
            else:
                targets = _contrasts(cards, hand, lo, hi, locked)
            for p in targets:
                add(a, p)
                if item == "c_death":
                    add(a, p[::-1])
            if item == "c_death" and len(cards) > 5:
                # Compare every source against both modifier extremes, both ways.
                order = sorted(cards, key=lambda i: _features(hand[i]))
                for i in cards:
                    for j in (order[0], order[-1], *sorted(locked & set(cards))):
                        add(a, (i, j))
                        add(a, (j, i))
        else:
            add(a, ())

    out = {}
    for a, orders in proposals.items():
        valid = list(_pointer_orders(a, orders, spec, ctx))
        if family(NAMES[a]) == "PLAY":
            # Bound order expansion independently of preview score. Keep
            # all original sets, expand one per size plus rescue/incumbent.
            selected = {}
            for p in valid:
                selected.setdefault(len(p), p)
            seeds = list(selected.values())
            seeds.extend(p for p in valid if p in inherited)
            variants = dict.fromkeys(q for p in seeds for q in (p[::-1], *(_front(p, (i,)) for i in p)))
            if variants:
                valid.extend(_pointer_orders(a, variants, spec, ctx))
        # Discard and undirected targets resolve to bitsets. Preserve the
        # first valid representative (incumbent first), never fold Death.
        if a == DISCARD or (family(NAMES[a]) in BUILD_ZONES and public_build_item(obs, a)[0] != "c_death"):
            unique = {}
            for p in valid:
                unique.setdefault(frozenset(p), p)
            valid = unique.values()
        out.update(((a, p), None) for p in valid)
    return list(out) if base in out else []


def candidate_evidence(obs, arm):
    """Visible facts only. Neither applicability nor terminal benefit is proven."""
    a, picks = arm
    name = NAMES[a]
    item = public_build_item(obs, a)[0] if family(name) in BUILD_ZONES else None
    jokers = group(obs, "jokers")
    active = {key for row in jokers if (key := _key(row)) and not row[6]}
    return dict(
        action=name,
        item=item,
        engines=sorted(active),
        discard_engines=sorted(active & (SETS["scaling_discard"] | {"j_trading", "j_mail"})),
        visible_consumables=[_key(row) for row in group(obs, "consumables") if row[0]],
        mechanics=sorted(k for k, keys in SETS.items() if active & keys),
        targets=[_features(group(obs, "hand")[i]) for i in picks] if a != s.JOKER_ACTION else [],
        joker_order=[_key(jokers[i]) for i in picks] if a == s.JOKER_ACTION else [],
    )
