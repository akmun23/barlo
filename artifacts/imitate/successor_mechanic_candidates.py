"""Public alternatives to the recorded move for label_batch.

Incomplete by design: no legacy Joker moves, exhaustive play/discard subsets,
factorial orders, multi-step lines or inferred hidden identities. Ordinary
consumable target subsets are exhaustive within an explicit root budget;
oversized catalogs raise a shortage rather than silently pruning choices.
Hold means taking an existing alternative without consuming/selling that slot now.
"""

from collections import defaultdict
from itertools import combinations
from math import comb

import antezero_sim as sim
import numpy as np
import successor_actor as s
import torch
from antezero_agent.env import ACTIONS, IDS
from computed import allowed, canonical, macro

NAMES = s.CANONICAL_ACTIONS
PLAY, DISCARD = map(NAMES.index, ("PLAY", "DISCARD"))
DECLARED = tuple(i for i, name in enumerate(NAMES) if name.startswith("PLAY_"))
VMAP = tuple(v for _, v in s.NATIVE_SELECTOR_MAP)


INV = {k: {v + 1: n for n, v in d.items()} for k, d in IDS.items()}
GROUPS = {name: (off, rows, cols) for name, off, rows, cols in sim.balatro_obs_layout()[0]}


def family(name):
    if name.startswith("PLAY_"):
        return "PLAY"
    verb, _, slot = name.rpartition("_")
    return verb if slot.isdigit() else name


def group(obs, name):
    offset, rows, cols = GROUPS[name]
    return obs[offset : offset + rows * cols].reshape(rows, cols)


BUILD_ZONES = {
    "BUY": "shop",
    "BUY_USE": "shop",
    "SELL_JOKER": "jokers",
    "SELL_CONS": "consumables",
    "USE_CONS": "consumables",
    "REDEEM": "vouchers",
    "OPEN": "boosters",
    "PICK": "pack",
}


def public_build_item(obs, action):
    """Identity from the public flat slot, never a hidden sampled card."""
    name = NAMES[action]
    verb = family(name)
    zone = BUILD_ZONES.get(verb)
    if zone is None:
        return None, None
    row = group(obs, zone)[int(name.rsplit("_", 1)[1])]
    key = INV["center"].get(int(row[1]), "unknown") if row[0] and not row[7] else "unknown"
    return key, row


def successor_legal_shape(a, picks, mask, spec, vmap):
    """Full-width candidate shape; actual ordered prefix/STOP proven at preflight."""
    if not mask[a]:
        return False
    try:
        s.pad_macro(a, picks)
    except ValueError:
        return False
    vi = vmap[a]
    if vi < 0 or spec[vi, 1] < 0:
        return not picks
    lo, hi, bits = map(int, spec[vi])
    return lo <= len(picks) <= hi and all(bits & (1 << p) for p in picks)


def successor_reorder_arms(mask, spec, vmap, packet=None, row=0):
    """Complete *orders*, bounded material proposals, never a five-slot prefix."""
    out = []
    for a, v in ((s.JOKER_ACTION, s.JOKER_SELECTOR), (s.HAND_ACTION, s.HAND_SELECTOR)):
        if not mask[a]:
            continue
        lo, hi, bits = map(int, spec[vmap[a]])
        cards = tuple(i for i in range(s.WIDTH) if bits & (1 << i))
        if not 2 <= len(cards) == lo == hi:
            raise ValueError("successor reorder is not a full row specification")
        proposals = [cards, cards[::-1]]
        for k in range(len(cards) - 1):
            order = list(cards)
            order[k], order[k + 1] = order[k + 1], order[k]
            proposals.append(tuple(order))
        if packet is not None:
            for k in np.flatnonzero(packet.order_valid[row] & (packet.order_selector[row] == v)):
                proposals.append(tuple(int(x) for x in packet.order_picks[row, k] if x >= 0))
        out.extend((a, p) for p in dict.fromkeys(proposals) if successor_legal_shape(a, p, mask, spec, vmap))
    return out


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


def round_arms(root, obs, plays, values, mask, spec, vmap, packet=None, packet_row=0):
    """Include public boss counters and short Psychic plays."""
    base = macro(root["action"], root["picks"])
    if not successor_legal_shape(*base, mask, spec, vmap):
        return []
    arms = candidate_arms(root, plays, values, mask, spec, vmap) or [base]
    arms.extend(successor_reorder_arms(mask, spec, vmap, packet, packet_row))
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


COPY_JOKERS = frozenset(("j_blueprint", "j_brainstorm"))
# Passive/incompatible effects are public card rules, not a choice policy.
# Community reference: https://balatrojokers.com/article/1717770750/
COPY_INCOMPATIBLE = frozenset(
    """
j_astronomer j_chaos j_chicot j_cloud_9 j_credit_card j_delayed_grat j_drunkard
j_egg j_four_fingers j_gift j_golden j_invisible j_juggler j_merry_andy j_midas_mask
j_mr_bones j_oops j_pareidolia j_rocket j_satellite j_shortcut j_ring_master
j_sixth_sense j_smeared j_splash j_to_the_moon j_trading j_troubadour j_turtle_bean
""".split()
)


def copy_targets(keys, debuffed, order=None):
    """Resolve public copy chains by physical slot, including cycles/debuffs.

    Return original-slot target or None for a known ineffective copy. Unknown
    face-down identities are not inferred. A compatible target is not a claim
    that its effect triggers on the current action.
    """
    if len(keys) != len(debuffed) or any(k is None for k in keys):
        return None
    order = tuple(range(len(keys))) if order is None else tuple(order)
    if sorted(order) != list(range(len(keys))):
        raise ValueError("copy order must contain each physical joker once")
    positions = {x: i for i, x in enumerate(order)}
    result = {}
    for i, key in enumerate(keys):
        if key not in COPY_JOKERS or debuffed[i]:
            continue
        at, seen = i, set()
        while keys[at] in COPY_JOKERS:
            if at in seen or debuffed[at]:
                at = None
                break
            seen.add(at)
            pos = positions[at] + 1 if keys[at] == "j_blueprint" else 0
            if pos >= len(order):
                at = None
                break
            at = order[pos]
        if at is not None and (debuffed[at] or keys[at] in COPY_INCOMPATIBLE):
            at = None
        result[i] = at
    return result


def copy_orders(keys, debuffed):
    """All plausible public partner placements while retaining physical identity.

    This is a candidate catalogue, not a forced action or an Xmult priority.
    The rest of the row is preserved when a Blueprint moves. Include multiple
    copies chained to the same target, and Brainstorm's activation position.
    """
    current = copy_targets(keys, debuffed)
    if not current:
        return ()
    identity = tuple(range(len(keys)))
    targets = [i for i, k in enumerate(keys) if k not in COPY_JOKERS | COPY_INCOMPATIBLE and not debuffed[i]]
    bp = tuple(i for i in current if keys[i] == "j_blueprint")
    bs = tuple(i for i in current if keys[i] == "j_brainstorm")
    out = {}

    def add(order):
        order = tuple(order)
        if order != identity and any(x is not None for x in copy_targets(keys, debuffed, order).values()):
            out[order] = None

    for t in targets:
        for i in bp:
            add((i, t, *(x for x in identity if x not in (i, t))))
            rest = list(x for x in identity if x != i)
            rest.insert(rest.index(t), i)
            add(rest)
            rest = list(x for x in identity if x != t)
            rest.insert(rest.index(i) + 1, t)
            add(rest)
        for i in bs:
            add((t, *(x for x in identity if x != t)))
            add((t, *(x for x in identity if x not in (t, i)), i))
        rest = tuple(x for x in identity if x not in (*bp, *bs, t))
        if bp:
            chain = list(x for x in identity if x not in bp)
            at = chain.index(t)
            chain[at:at] = bp
            add(chain)
        if bs:
            add((*bp, t, *rest, *bs))
            add((t, *rest, *bp, *bs))
    return tuple(out)


def _key(row):
    return INV["center"].get(int(row[1])) if row[0] and not row[7] else None


def _features(row):
    if not row[0] or row[7]:
        return ()
    # Native exact public enhancement/edition/seal/debuff/pips, chip
    # contribution and displayed scoring modifiers. Preserve fractional chips.
    return (_key(row) or "", *map(int, row[[4, 5, 6, 2, 3]]), *map(float, row[[16, 14, 15, 24]]))


def _slot_features(hand, cards, packet, row):
    """Visible per-copy public history, never private times_played or a guess."""
    keys = {i: _features(hand[i]) for i in cards}
    if packet is not None and packet.history.shape[1:] == (s.CONTEXT_SIZE,):
        data = s.context_view(packet.history[row : row + 1], "copy_history")[0]
        for i in cards:
            if keys[i]:
                known = data[s.WIDTH + i] == 1
                keys[i] += (int(known), float(data[i]) if known else 0.0)
    return keys


def _front(cards, prefix):
    return prefix + tuple(i for i in cards if i not in prefix)


def _contrasts(cards, hand, lo, hi, locked, features=None):
    """Each size, both ends of rank/suit and modifier groups, every singleton."""
    fixed = tuple(i for i in cards if i in locked)
    free = tuple(i for i in cards if i not in locked)
    if features is None:
        features = {i: _features(hand[i]) for i in free}
    for size in range(max(lo, len(fixed)), min(hi, len(cards)) + 1):
        need = size - len(fixed)
        if need == 1:
            for i in free:
                yield fixed + (i,)
        else:
            for offset in (0, 4, 5, 6, 10):
                order = sorted(free, key=lambda i: features[i][offset:] + features[i][:offset])
                for seq in (order, order[::-1]):
                    yield fixed + tuple(seq[:need])


# Even a 24-card hand's ordinary max-three targets fit individually (2324
# distinct nonempty subsets). This diagnostic nomination budget guards
# unusually large candidate sets, not game legality. Such roots remain
# explicit shortages for future chunked/refined nomination, never partial
# catalogs disguised as complete or discarded as game losses.
MAX_EXACT_TARGETS_PER_ROOT = 8192
MAX_PHYSICAL_CHOICES_PER_ROOT = 8192


class CandidateTargetShortage(ValueError):
    """The clean target catalog is too large to nominate exhaustively."""

    def __init__(self, action, item, requested, limit, root, packet_row):
        self.action, self.item, self.requested, self.limit = action, item, requested, limit
        # Public root evidence only; retain the exact incumbent and actor
        # context for the caller's source/receipt shortage disposition.
        self.root = dict(
            action=int(root["action"]),
            picks=tuple(map(int, root["picks"])),
            ante=int(root["ante"]),
            hctx=tuple(map(int, root["hctx"])),
            zone_counts=tuple(map(int, root["zone_counts"])),
            packet_row=int(packet_row),
        )
        super().__init__(
            f"target catalog shortage: {action}:{item} needs {requested} root targets, limit {limit}; "
            f"ante {self.root['ante']} incumbent {self.root['action']}:{self.root['picks']} row {packet_row}"
        )


class CandidatePhysicalSlotShortage(CandidateTargetShortage):
    """At least this many physical play/discard proposals; no partial catalog."""

    def __init__(self, action, requested, root, packet_row):
        super().__init__(action, "physical-slot", requested, MAX_PHYSICAL_CHOICES_PER_ROOT, root, packet_row)
        self.lower_bound = True
        self.args = (str(self) + " (at least; catalog not exhausted)",)


def _pip_groups(cards, hand, locked):
    groups = defaultdict(list)
    for i in cards:
        h = hand[i]
        # Stone has no public rank/suit. Face-down cards are not assigned an
        # inferred pip. Physical alternatives already present remain intact.
        if i not in locked and _features(h) and h[2] in range(2, 15) and h[3] in range(1, 5):
            groups[int(h[2]), int(h[3])].append(i)
    return {i: tuple(g) for g in groups.values() if len(g) > 1 for i in g}


def _slot_substitutions(picks, groups):
    """All distinct physical same-pip subsets for this *nominated* set.

    Keep order positions of the original macro, fixed/locked cards and other
    pips. No factorial permutations. Recurse lazily for enormous groups so
    the caller can explicitly report a bounded-catalog shortage.
    """
    selected = defaultdict(list)
    for i in picks:
        if i in groups:
            selected[groups[i]].append(i)
    varying = [(g, tuple(sorted(chosen))) for g, chosen in selected.items() if len(g) > len(chosen)]
    if not varying:
        return

    def visit(k, mapping):
        if k == len(varying):
            yield tuple(mapping.get(i, i) for i in picks)
            return
        pool, old = varying[k]
        for new in combinations(pool, len(old)):
            mapping.update(zip(old, new, strict=True))
            yield from visit(k + 1, mapping)
            for i in old:
                del mapping[i]

    yield from visit(0, {})


def _exact_build_targets(cards, lo, hi, locked, item):
    """Distinct native target sets, with both source/target orders only for Death.

    Required locked positions are included exactly once. Pointer prefix/STOP
    verification follows this enumeration in _pointer_orders, not feature ranks.
    """
    fixed = tuple(i for i in cards if i in locked)
    free = tuple(i for i in cards if i not in locked)
    sizes = range(max(0, lo - len(fixed)), min(len(free), hi - len(fixed)) + 1)
    directed = item == "c_death"
    if directed and (lo, hi) != (2, 2):
        raise ValueError("ordered Death needs exactly two target slots")
    count = sum(comb(len(free), n) for n in sizes) * (2 if directed else 1)

    def options():
        for n in sizes:
            for picked in combinations(free, n):
                targets = tuple(sorted(fixed + picked))
                yield targets
                if directed:
                    yield targets[::-1]

    return count, options()


def _target_catalog(obs, mask, spec, vmap, locked, packet, root, packet_row):
    """Count the complete target catalog before allocating any proposals."""
    plans, total, overflow = {}, 0, None
    for a in map(int, np.flatnonzero(mask)):
        name, vi = NAMES[a], vmap[a]
        if family(name) not in BUILD_ZONES or vi < 0:
            continue
        lo, hi, bits = map(int, spec[vi])
        if hi < 0:
            continue
        if hi > s.LIMITS[0]:
            raise ValueError("target selector exceeds native ordinary pointer width")
        item, _ = public_build_item(obs, a)
        # A hidden/unknown item cannot be certified as undirected in a
        # clean packet; diagnostics remain public-only and never infer it.
        if packet is not None and hi > 0 and item == "unknown":
            raise ValueError("targeted item identity unavailable in clean packet")
        cards = tuple(i for i in range(s.WIDTH) if bits >> i & 1)
        count, targets = _exact_build_targets(cards, lo, hi, locked, item)
        plans[a] = targets
        total += count
        if total > MAX_EXACT_TARGETS_PER_ROOT and overflow is None:
            overflow = name, item
    if overflow is not None:
        raise CandidateTargetShortage(*overflow, total, MAX_EXACT_TARGETS_PER_ROOT, root, packet_row)
    return plans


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
        masker = s.hs.HandMasker(torch.from_numpy(host).long(), torch.full((n,), target), boss=True, ctx_host=host)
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
    """Requires recorded native hctx and zone_counts or packet counts."""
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
    target_catalog = _target_catalog(obs, mask, spec, vmap, locked, packet, dict(root, zone_counts=counts), packet_row)
    proposals = defaultdict(dict)
    physical_count = 0
    physical_seeds = defaultdict(dict)
    discard_masks = set()
    root_with_counts = dict(root, zone_counts=counts)

    def add(a, p):
        nonlocal physical_count
        p = tuple(p)
        if p in proposals.get(a, ()) or not successor_legal_shape(a, p, mask, spec, vmap):
            return
        if a == DISCARD:
            # Native discard is an unordered bitset. Keep the actual first
            # representative, count each physical mask only once.
            key = frozenset(p)
            if key in discard_masks:
                return
            discard_masks.add(key)
        if family(NAMES[a]) in ("PLAY", "DISCARD"):
            physical_count += 1
            if physical_count > MAX_PHYSICAL_CHOICES_PER_ROOT:
                raise CandidatePhysicalSlotShortage(NAMES[a], physical_count, root_with_counts, packet_row)
        proposals[a][p] = None

    add(*base)
    if (mask[PLAY] or mask[DISCARD]) and base[0] not in (s.HAND_ACTION, s.JOKER_ACTION):
        for arm in round_arms(root, obs, plays, values, mask, spec, vmap, packet, packet_row):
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
            keys = tuple(_key(jokers[i]) for i in cards)
            debuffed = tuple(bool(jokers[i, 6]) for i in cards)
            for order in copy_orders(keys, debuffed):
                add(a, tuple(cards[i] for i in order))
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
            features = _slot_features(hand, cards, packet, packet_row)
            for p in _contrasts(cards, hand, lo, hi, locked, features):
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
                        for subset in combinations(same, n):
                            add(a, tuple(sorted(set(subset) | (locked & set(cards)))))
            # Close only nominated sets under replacements of the same
            # visible pip, not the entire hand's factorial order space.
            groups = _pip_groups(cards, hand, locked)
            for p in tuple(proposals.get(a, ())):
                # Even a set containing every available copy needs its
                # order-sensitive front/reverse variants when copies differ.
                if verb == "PLAY" and any(i in groups for i in p):
                    physical_seeds[a][p] = None
                for replacement in _slot_substitutions(p, groups):
                    add(a, replacement)
                    if verb == "PLAY":
                        physical_seeds[a][replacement] = None
        elif verb in BUILD_ZONES:
            for p in target_catalog.get(a, ((),)):
                add(a, p)
        else:
            add(a, ())

    out = {}
    for a, orders in proposals.items():
        if not orders:
            continue
        valid = list(_pointer_orders(a, orders, spec, ctx))
        if family(NAMES[a]) == "PLAY":
            # Bound order expansion independently of preview score. Keep
            # all original sets, expand one per size plus rescue/incumbent
            # and each visible physical-slot substitute.
            selected = {}
            for p in valid:
                selected.setdefault(len(p), p)
            seeds = list(selected.values())
            seeds.extend(p for p in valid if p in inherited or p in physical_seeds[a])
            variants = {}
            for p in dict.fromkeys(seeds):
                for q in (p[::-1], *(_front(p, (i,)) for i in p)):
                    if q not in proposals[a] and q not in variants:
                        if physical_count + len(variants) + 1 > MAX_PHYSICAL_CHOICES_PER_ROOT:
                            raise CandidatePhysicalSlotShortage(
                                NAMES[a], physical_count + len(variants) + 1, root_with_counts, packet_row
                            )
                        variants[q] = None
            if variants:
                physical_count += len(variants)
                valid.extend(_pointer_orders(a, variants, spec, ctx))
        # Discard and undirected targets resolve to bitsets. Preserve the
        # incumbent macro if present; all other ordinary target sets are
        # canonical. Never fold ordered Death.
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
    return dict(
        action=name,
        item=item,
        targets=[_features(group(obs, "hand")[i]) for i in picks] if a != s.JOKER_ACTION else [],
        joker_order=[_key(jokers[i]) for i in picks] if a == s.JOKER_ACTION else [],
    )


def standard_pick_draw_deltas(obs, card):
    """Exact marginal draw probabilities from a *complete public* owned deck.

    Rank probabilities for at least 2/3/4/5 copies and suit probabilities
    for at least 4/5 matching cards. This is not a prediction of which hand
    the player chooses or its score. Stone cards have no ranked pips;
    suit eligibility uses the native public flags (including Wild/Smeared).
    """
    deck = group(obs, "deck")
    deck = deck[deck[:, 0] > 0]
    n = len(deck)
    if n != int(obs[29]) or n == 0 or card[7] or (deck[:, 7] > 0).any():
        return None
    h = max(0, int(obs[20]))
    cache = {}

    def prob(total, matches, count):
        draw = min(h, total)
        key = (total, matches, count)
        if key not in cache:
            denom = comb(total, draw)
            cache[key] = (
                sum(
                    comb(matches, i) * comb(total - matches, draw - i)
                    for i in range(max(count, draw - total + matches), min(draw, matches) + 1)
                )
                / denom
            )
        return cache[key]

    def delta(matched, added, thresholds):
        return [prob(n + 1, matched + added, k) - prob(n, matched, k) for k in thresholds]

    return {
        "rank_at_least_2_3_4_5": [
            delta(
                int(((deck[:, 29] > 0) & (deck[:, 2] == rank)).sum()),
                int(card[29] > 0 and card[2] == rank),
                (2, 3, 4, 5),
            )
            for rank in range(2, 15)
        ],
        "suit_at_least_4_5": [
            delta(int((deck[:, col] > 0).sum()), int(card[col] > 0), (4, 5)) for col in range(25, 29)
        ],
    }


def candidate_resource_facts(obs, arm, *, history=None):
    """Calculated direct resource effects, not strategic labels.

    Secondary triggers (e.g. selling Invisible Joker), hidden identity and
    chance outcomes still require native previews. These are optional research
    candidate inputs, not a change to the published policy observation ABI.
    """
    a, picks = arm
    verb = family(NAMES[a])
    key, row = public_build_item(obs, a)
    jokers = group(obs, "jokers")
    active = jokers[(jokers[:, 0] > 0) & (jokers[:, 6] == 0) & (jokers[:, 7] == 0)]
    held = int((jokers[:, 0] > 0).sum())
    facts = {
        "free_joker_slots": float(obs[21]) - held,
        "hand_size": float(obs[20]),
        "hands_left": float(obs[13]),
        "discards_left": float(obs[14]),
        "money": float(obs[12]),
    }
    visible = jokers[jokers[:, 0] > 0]
    names = tuple(_key(j) for j in visible)
    debuffed = tuple(bool(j[6]) for j in visible)
    copies = copy_targets(names, debuffed)
    effects = [k for k, off in zip(names, debuffed, strict=True) if k is not None and not off and k not in COPY_JOKERS]
    if copies is not None:
        effects.extend(names[i] for i in copies.values() if i is not None)
    free_cons = max(0.0, float(obs[22]) - int((group(obs, "consumables")[:, 0] > 0).sum()))
    cash_after = float(obs[12])
    cash_known = not (
        row is not None and key == "unknown" and verb in ("BUY", "BUY_USE", "OPEN", "REDEEM", "SELL_JOKER", "SELL_CONS")
    )
    if row is not None and key not in (None, "unknown"):
        if verb in ("BUY", "BUY_USE", "OPEN", "REDEEM"):
            cash_after -= float(row[9])
        elif verb in ("SELL_JOKER", "SELL_CONS"):
            cash_after += float(row[10])
    elif verb == "REROLL":
        cash_after -= float(obs[23])
    facts.update(free_consumable_slots=free_cons, direct_cash_after=cash_after if cash_known else None)
    rate, cap = float(obs[41]), float(obs[24])
    interest = lambda cash: rate * min(max(0.0, cash) // 5, cap / 5)  # noqa: E731
    rentals = int((visible[:, 13] > 0).sum())
    known_rent = not (visible[:, 7] > 0).any() and not (key == "unknown" and verb in ("BUY", "PICK", "SELL_JOKER"))
    if row is not None and key not in (None, "unknown") and key.startswith("j_"):
        rentals += (-1 if verb == "SELL_JOKER" else 1 if verb in ("BUY", "PICK") else 0) * int(row[13] > 0)
    # Vanilla Gold rental rate is $3 per owned rental even when debuffed.
    # This is conditional on keeping them through the round; no guess
    # at future income, Joker destruction, or actual round-clear success.
    rent = 3.0 * rentals if known_rent else None
    facts.update(
        available_credit_before=max(0.0, float(obs[12]) - float(obs[31])),
        available_credit_after=max(0.0, cash_after - float(obs[31])) if cash_known else None,
        debt_after=max(0.0, -cash_after) if cash_known else None,
        interest_before=interest(float(obs[12])),
        immediate_interest_after=interest(cash_after) if cash_known else None,
        immediate_interest_delta=interest(cash_after) - interest(float(obs[12])) if cash_known else None,
        nominal_rent_due=rent,
        cash_after_nominal_rent=cash_after - rent if rent is not None and cash_known else None,
        interest_after_nominal_rent=interest(cash_after - rent) if rent is not None and cash_known else None,
        recovery_needed_after_nominal_rent=max(0.0, rent - cash_after) if rent is not None and cash_known else None,
    )
    if history is not None:
        context = np.asarray(history, np.float32).reshape(1, -1)
        if context.shape[1] == s.CONTEXT_SIZE:
            resources = s.context_view(context, "resource_context")[0]
            facts["public_round_cashflow"] = {
                "base_hands": float(resources[0]),
                "base_discards": float(resources[1]),
                "money_per_unused_hand": float(resources[3]),
                "money_per_unused_discard": float(resources[4]),
                "conditional_partial_cashout": float(resources[5]),
                "pending_cashout": float(resources[6]),
            }
    if "j_vagabond" in effects:
        facts["vagabond"] = dict(
            known_copies=copies is not None,
            effects=effects.count("j_vagabond"),
            cash_deficit=max(0.0, float(obs[12]) - 4.0),
            direct_cash_deficit_after=max(0.0, cash_after - 4.0) if cash_known else None,
            preplay_eligible_tarots=min(effects.count("j_vagabond"), int(free_cons)) if obs[12] <= 4 else 0,
        )
    if verb == "OPEN" and "j_hallucination" in effects:
        facts["hallucination"] = dict(
            known_copies=copies is not None,
            effects=effects.count("j_hallucination"),
            room_before_open=free_cons,
            trigger_probability_each=min(1.0, max(0.0, float(obs[36]) / 2.0)) if free_cons else 0.0,
        )
    if key is not None and key != "unknown" and key.startswith("j_") and verb in ("BUY", "PICK", "SELL_JOKER"):
        sign = -1 if verb == "SELL_JOKER" else 1
        negative = row[4] == 4  # native Edition::Negative
        hand = {"j_juggler": 1.0, "j_merry_andy": -1.0, "j_stuntman": -2.0, "j_troubadour": 2.0}
        facts.update(
            joker_count_delta=sign,
            joker_limit_delta=sign * int(negative),
            direct_free_joker_slots_delta=sign * int(negative) - sign,
            eternal=bool(row[11]),
            # Direct ownership effects; debuffs and secondary triggers are
            # kept for actual native preview, not assumed active.
            nominal_hand_size_delta=sign * (float(row[22]) if key == "j_turtle_bean" else hand.get(key, 0.0)),
            nominal_base_hands_delta=-sign if key == "j_troubadour" else 0,
            nominal_base_discards_delta=sign * {"j_drunkard": 1, "j_merry_andy": 3}.get(key, 0),
        )
    if key in ("c_ouija", "c_ectoplasm") and verb in ("USE_CONS", "BUY_USE", "PICK"):
        if key == "c_ouija":
            facts["nominal_hand_size_delta"] = -1.0
        elif history is not None:
            # Ectoplasm penalty increments every time. Only trust a validated
            # public history sidecar, never assume the first use.
            h = np.asarray(history, np.float32).reshape(1, -1)
            if h.shape[1] == s.CONTEXT_SIZE and s.context_view(h, "source_availability")[0, 1]:
                facts["nominal_hand_size_delta"] = -float(s.context_view(h, "run_history")[0, 1])
    if verb == "DISCARD":
        losses = []
        for j in active:
            k = _key(j)
            if k == "j_green_joker":
                losses.append({"key": k, "mult_delta": -min(1.0, max(0.0, float(j[14])))})
            elif k == "j_ramen":
                x = float(j[15])
                after = x - 0.01 * len(picks)
                losses.append({"key": k, "xmult_delta": max(1.0, after) - x, "destroyed": after <= 1.0})
        facts["direct_discard_losses"] = losses
    if key is not None and key.startswith("p_") and verb == "OPEN":
        _, kind, size, _ = key.split("_", 3)
        normal = 2 if kind in ("buffoon", "spectral") else 3
        cost = float(row[9])
        after = float(obs[12]) - cost
        facts.update(
            pack_kind=kind,
            pack_size=normal if size == "normal" else normal + 2,
            pack_picks=2 if size == "mega" else 1,
            cost=cost,
            money_after=after,
            immediate_interest_delta=interest(after) - interest(float(obs[12])),
            remaining_affordable_packs=[
                i
                for i, other in enumerate(group(obs, "boosters"))
                if other[0] and i != int(NAMES[a].rsplit("_", 1)[1]) and after - float(other[9]) >= float(obs[31])
            ],
        )
    if verb == "PICK" and obs[7] and row is not None and row[0]:
        facts["standard_draw_deltas"] = standard_pick_draw_deltas(obs, row)
    return facts
