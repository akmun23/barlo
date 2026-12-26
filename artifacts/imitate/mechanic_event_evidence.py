"""One-step public event nominations for the integrated successor actor.

Capture each checked clone's flat balatro/obs.rs observations at the step
boundary. Supply the original derive_comparisons inputs and two captures to
event_comparisons. Bindings detect mixed records, they cannot authenticate
a caller. Empty means ambiguous/unsupported, never a negative training label.

Still required: replay the recorded script/fingerprint and packet, verify
candidate membership and checked steps on matched worlds (reject overflow,
illegal, unsupported and auto-reset lanes), pin named rule + candidate
fixtures, independently complete terminal comparisons and attest reader
weight. Never promote these rows or select training arms by sampled outcomes.

Gaps: no individual discard rows (Hiker needs a complete public census),
no general Red retrigger trace, no attribution of combined score/cash, hidden or
duplicate identities, delayed tag redemption, stacked tags, or multi-step
boss strategies. These need explicit public witnesses or native fixtures.
"""

import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np
from mechanic_coverage_audit import GROUPS, INV, SPECTRALS, family, group
from mechanic_evidence import NAMES, Comparison, _root_key, derive_comparisons, exact
from mechanic_requirements import ITEM_EFFECTS, PLANET_HANDS, RULES, Evidence, Stage, admit

_PHASES = "blind hand cashout shop tarot_pack planet_pack spectral_pack standard_pack buffoon_pack over".split()
_ZONES = "hand jokers consumables shop vouchers boosters pack deck tags".split()
_SIZE = max(o + n * w for o, n, w in GROUPS.values())
_HANDS = [h.title().replace(" ", "") for h in exact.NATIVE_HAND_NAMES]
# data/primitives.rs HandType::base, in HandType::ALL order
_GAINS = ((50, 3), (40, 4), (35, 3), (40, 4), (30, 3), (25, 2), (15, 2), (30, 3), (20, 2), (20, 1), (15, 1), (10, 1))
_ENHANCE = dict(
    zip(
        "magician empress heirophant lovers chariot justice devil tower".split(),
        "lucky mult bonus wild steel glass gold stone".split(),
        strict=True,
    )
)
_SEALS = {"c_talisman": 1, "c_deja_vu": 2, "c_trance": 3, "c_medium": 4}


class UnavailableEvent(ValueError):
    """Public observation is insufficient for this event (not invalid gameplay)."""


def _validate(obs):
    if obs.shape != (_SIZE,) or obs.dtype != np.float32 or not np.isfinite(obs).all():
        raise ValueError("expected finite public flat observation")
    if not np.array_equal(obs[:10], np.eye(10)[obs[:10].argmax()]):
        raise ValueError("invalid phase")
    for zone, n in zip(_ZONES, group(obs, "counts")[0]):
        rows = group(obs, zone)
        if not 0 <= n <= len(rows) or n != int(n) or not np.array_equal(rows[:, 0] > 0, np.arange(len(rows)) < n):
            raise ValueError("public occupancy mismatch")
        if np.any(rows[int(n) :]):
            raise ValueError("nonzero inactive public slot")
        if zone != "tags" and (np.any(rows[: int(n), 0] != 1) or np.any(rows[: int(n), 7])):
            raise UnavailableEvent("ambiguous or concealed public slots")
        ids = INV["tag" if zone == "tags" else "center"]
        if any(v not in ids for v in rows[: int(n), int(zone != "tags")]):
            raise ValueError("unrecognized public slot")
    for r in _rows(obs, "hand"):
        key = INV["center"][r[1]]
        valid = r[2] == r[3] == 0 if key == "m_stone" else r[2] in range(2, 15) and r[3] in range(1, 5)
        if key not in _PLAYING or not valid or r[5] not in range(5) or r[6] not in (0, 1):
            raise ValueError("invalid public card")
    return _PHASES[obs[:10].argmax()]


@dataclass(frozen=True)
class Step:
    arm: tuple[int, tuple[int, ...]]
    world: str
    after: bytes
    binding: bytes


def capture(root, before, arm, after, *, world):
    """Snapshot immediately, before the actor reuses its buffers."""
    a, picks = arm
    if type(a) is not int or type(picks) is not tuple or any(type(i) is not int for i in picks):
        raise ValueError("expected canonical ordered macro")
    exact.pad_macro(a, picks)
    if not isinstance(world, str) or not world or _validate(before) != root["family"] or before[10] != root["ante"]:
        raise ValueError("missing world or wrong root")
    _validate(after)
    if before[10] != after[10] or not np.array_equal(before[37:39], after[37:39]):
        raise UnavailableEvent("event crossed ante/deck/stake boundary")
    data = after.tobytes()
    binding = sha256(repr((_root_key(root), world, a, picks)).encode() + before.tobytes() + data)
    return Step((a, picks), world, data, binding.digest())


def _rows(obs, zone):
    rows = group(obs, zone)
    return rows[rows[:, 0] != 0]


def _keys(obs, zone):
    return [INV["center"].get(r[1]) for r in _rows(obs, zone)]


def _cards(obs, zone="hand"):
    # Enhancement, rank, suit, edition, seal, debuff and visible chip value.
    return [(INV["center"].get(r[1]), *r[2:7], r[16]) for r in _rows(obs, zone)]


def _upgrade(before, after, hand, amount=1):
    old = group(before, "hand_levels")
    expected = old.copy()
    for i in range(12) if hand == "*" else [_HANDS.index(hand)]:
        if old[i, 0] < 1 or old[i, 0] != int(old[i, 0]):
            return False
        expected[i, :3] += np.array((1, *_GAINS[i])) * amount
    return np.array_equal(expected, group(after, "hand_levels"))


def _target(before, after, item, picks):
    cards = _cards(before)
    if len(set(cards)) != len(cards) or any(not c[0] or c[5] or not c[1] for c in cards):
        return False
    if item == "c_hanged_man":
        cards = [c for i, c in enumerate(cards) if i not in picks]
    elif item == "c_cryptid":
        cards += [cards[picks[0]]] * 2
    elif item == "c_death":
        src, dst = picks
        cards[dst] = cards[src]
        # bal_env::apply_death_reorder moves a left source next to its target.
        if src < dst:
            cards.insert(src + 1, cards.pop(dst))
    else:
        for i in picks:
            key, rank, suit, edition, seal, debuff, chips = cards[i]
            if item in _SEALS and seal != _SEALS[item]:
                seal = _SEALS[item]
            elif item[2:] in _ENHANCE and key == "c_base":
                key = "m_" + _ENHANCE[item[2:]]
                if key == "m_bonus":
                    chips += 30
                if key == "m_stone":
                    chips += 50 - (11 if rank == 14 else min(rank, 10))
                    rank = suit = 0
            else:
                return False
            cards[i] = key, rank, suit, edition, seal, debuff, chips
    return (
        cards == _cards(after)
        and after[29] - before[29] == len(cards) - len(_cards(before))
        and np.array_equal(group(before, "deck"), group(after, "deck"))
    )


def _hiker(before, after, slot, gain):
    old = _cards(before) + _cards(before, "deck")
    new = _cards(after) + _cards(after, "deck")
    card = old[slot]
    if not after[2] or len(_rows(after, "hand")) or len(old) != before[29] or len(new) != after[29] or old.count(card) != 1:
        return False
    old[slot] = (*card[:-1], card[-1] + gain)
    return Counter(old) == Counter(new)


def event_comparisons(root, obs, mask, spec, hctx, counts, context, left, right):
    """Return registry Comparison tuples, at most NOMINATED, for one matched pair."""
    _validate(obs)
    if left.world != right.world or left.arm == right.arm or not np.array_equal(group(obs, "counts")[0, :9], counts):
        raise ValueError("unmatched event pair")
    steps = (left, right)
    outcomes = [np.frombuffer(s.after, np.float32) for s in steps]
    for s, out in zip(steps, outcomes):
        if capture(root, obs, s.arm, out, world=s.world) != s:
            raise ValueError("event provenance mismatch")
    base = root["action"], tuple(root["picks"])
    arms = tuple(dict.fromkeys((base, left.arm, right.arm)))
    # Reuse exact legal specs, context hash, slot table, ordered prefix and STOP checks.
    derive_comparisons(root, obs, mask, spec, hctx, counts, context, arms)
    phase = "pack" if root["family"].endswith("_pack") else root["family"]
    hand = _cards(obs)
    jokers = _keys(obs, "jokers")
    if any(i >= len(hand) for step in steps for i in step.arm[1] if step.arm[0] != exact.JOKER_ACTION):
        raise ValueError("absent target")
    result = {}

    for k in (0, 1):
        a, b = steps[k].arm, steps[1 - k].arm
        x, y = outcomes[k], outcomes[1 - k]
        name, other = NAMES[a[0]], NAMES[b[0]]
        verb, alt = family(name), family(other)
        p, q = a[1], b[1]
        item = root["public_items"].get(str(a[0]))

        def add(effect, key, targets=()):
            rule = RULES[effect]
            if phase in rule.phases:
                row = Evidence(
                    root["script"],
                    root["ante"],
                    phase,
                    effect,
                    key,
                    rule.contrast,
                    Stage.NOMINATED,
                    targets=targets,
                    planet_hand=PLANET_HANDS.get(key, ""),
                )
                admit(row)
                pair = Comparison(_root_key(root), a, b, row)
                result.setdefault((effect, key), pair)

        def grows(key, delta, col, control=0):
            if jokers.count(key) != 1:
                return False
            i = jokers.index(key)
            r = group(obs, "jokers")[i]
            for out, gain in ((x, delta), (y, control)):
                if _keys(out, "jokers") != jokers:
                    return False
                t = group(out, "jokers")[i]
                if r[6] or not np.array_equal(r[[4, 6, 11, 12, 13]], t[[4, 6, 11, 12, 13]]):
                    return False
                for j in (col, 22):
                    if r[j] != r[col] or abs(float(t[j]) - float(r[j]) - gain) > (1e-6 if gain == 0.1 else 0):
                        return False
            return True

        if verb in ("USE_CONS", "PICK", "BUY_USE") and item:
            if verb == "PICK" and (phase != "pack" or item in _keys(x, "pack")) or verb == "BUY_USE" and phase != "shop":
                continue
            if verb == "PICK" and a[0] == b[0] and item in _keys(y, "pack"):
                continue
            if verb == "USE_CONS":
                slots = _keys(obs, "consumables")
                i = int(name.split("_")[-1])
                if slots.count(item) != 1 or _keys(x, "consumables") != slots[:i] + slots[i + 1 :]:
                    continue
                if a[0] == b[0] and _keys(y, "consumables") != _keys(x, "consumables"):
                    continue
            if a[0] == b[0] and p and len(p) == len(q):
                for effect in ITEM_EFFECTS.get(item, ()):
                    if (
                        effect == "death"
                        and p == q[::-1]
                        and len(p) == 2
                        or RULES[effect].contrast == ("priority", "alternate")
                        and set(p) != set(q)
                    ):
                        if _target(obs, x, item, p) and _target(obs, y, item, q):
                            add(effect, item, (p, q))
            reserve = (
                other == "SKIP_PACK"
                if verb == "PICK"
                else other == name.replace("BUY_USE_", "BUY_")
                if verb == "BUY_USE"
                else other in ("END_SHOP", "DISCARD", "SKIP_PACK")
            )
            if verb == "BUY_USE" and (_keys(y, "consumables") != _keys(obs, "consumables") + [item] or item in _keys(x, "shop")):
                reserve = False
            if verb == "USE_CONS" and item not in _keys(y, "consumables"):
                reserve = False
            if (
                reserve
                and not p
                and (item in PLANET_HANDS or item == "c_black_hole")
                and _upgrade(obs, x, PLANET_HANDS.get(item, "*"))
                and np.array_equal(group(obs, "hand_levels"), group(y, "hand_levels"))
            ):
                add(item if item in RULES else "specialize", item)
                if item in PLANET_HANDS and grows("j_constellation", 0.1, 15):
                    add("consumable_scaling", "j_constellation")

        if phase == "hand" and verb in ("PLAY", "DISCARD") and alt in ("PLAY", "DISCARD"):
            _hand_events(obs, x, y, verb, alt, p, q, hand, jokers, grows, add)
        if name == "REROLL" and other == "END_SHOP" and grows("j_flash", 2, 14) and x[3] and y[0] and x[12] == obs[12] - obs[23]:
            add("reroll", "j_flash")
        if name == "SKIP_PACK" and alt == "PICK" and grows("j_red_card", 3, 14):
            add("pack_event", "j_red_card")
        if phase == "hand" and verb == "SELL_JOKER" and alt == "PLAY" and obs[18] == 1 and not obs[19] and x[1] and y[1]:
            boss = INV["blind"].get(obs[17])
            slot = int(name.split("_")[-1])
            sold = jokers.count(item) == 1 and _keys(x, "jokers") == jokers[:slot] + jokers[slot + 1 :] and _keys(y, "jokers") == jokers
            disabled = x[17] == obs[17] == y[17] and x[19] == 1 and not y[19] and y[34] == obs[34] + 1
            if sold and disabled and (boss == "bl_final_leaf" or item == "j_luchador" and not group(obs, "jokers")[slot, 6]):
                for effect in ITEM_EFFECTS.get(boss, ()):
                    if RULES[effect].contrast == ("counter", "exposed") and (
                        boss != "bl_final_leaf" or hand and all(c[5] for c in hand) and _cards(x) == [(*c[:5], 0, c[6]) for c in hand]
                    ):
                        add(effect, boss)
        if phase == "blind" and name in ("REROLL_BOSS", "SKIP_BLIND") and other == "SELECT_BLIND" and y[1]:
            _blind_events(obs, x, y, name, add)
    return tuple(result.values())


_PACK_PHASE = dict(zip("tag_charm tag_meteor tag_ethereal tag_standard tag_buffoon".split(), _PHASES[4:9], strict=True))
_PACK_SHAPE = {"tag_ethereal": (2, 1), "tag_buffoon": (4, 2)}
_TAROTS = RULES["consumable_use_timing"].items - SPECTRALS - PLANET_HANDS.keys()

_BOSSES = {k for k, v in ITEM_EFFECTS.items() if k.startswith("bl_") and v}

_PLAYING = {"c_base"} | {"m_" + k for k in _ENHANCE.values()}


def _hand_events(obs, x, y, verb, alt, p, q, hand, jokers, grows, add):
    if not p or not q or any(hand[i][5] or not hand[i][1] or hand.count(hand[i]) != 1 for i in p + q):
        return
    if any(
        not (out[1] or v == "PLAY" and out[2]) or out[34] - obs[34] != (v == "PLAY") or out[35] - obs[35] != (v == "DISCARD")
        for out, v in ((x, verb), (y, alt))
    ):
        return
    for out, picks in ((x, p), (y, q)):
        remaining = _cards(out)
        if out[1] and (
            any(hand[i] in remaining for i in picks) or Counter(c for i, c in enumerate(hand) if i not in picks) - Counter(remaining)
        ):
            return
    if (
        verb == "PLAY"
        and alt == "DISCARD"
        and grows("j_green_joker", 1, 14)
        and group(obs, "jokers")[jokers.index("j_green_joker"), 14] == 0
    ):
        add("scaling", "j_green_joker")
    if verb == "PLAY" and alt == "PLAY":
        if len(p) == 4 and len(q) != 4 and grows("j_square", 4, 22):
            add("scaling", "j_square")
        played = group(x, "hand_levels")[:, 3] - group(obs, "hand_levels")[:, 3]
        ranks = {hand[i][1] for i in p}
        straight = len(ranks) == 5 and (max(ranks) - min(ranks) == 4 or ranks == {14, 2, 3, 4, 5})
        if straight and len(q) < 4 and any(np.array_equal(played, np.eye(12)[i]) for i in (3, 7)) and grows("j_runner", 15, 18):
            add("scaling", "j_runner")
        if len(p) == len(q) == 1 and hand[p[0]] != hand[q[0]]:
            if hand[p[0]][0].startswith("m_") and hand[q[0]][0] == "c_base" and grows("j_vampire", 0.1, 15):
                add("scaling", "j_vampire")
            if jokers == ["j_hiker"] and grows("j_hiker", 0, 22) and not hand[q[0]][4] and _hiker(obs, y, q[0], 5):
                if hand[p[0]][4] == 2 and _hiker(obs, x, p[0], 10):
                    add("payoff_red", "Seal::Red")
                if not hand[p[0]][4] and _hiker(obs, x, p[0], 5):
                    add("scaling", "j_hiker")
            if (
                not jokers
                and not obs[18]
                and x[1]
                and y[1]
                and hand[p[0]][0] == hand[q[0]][0] == "c_base"
                and hand[p[0]][4] == 1
                and not hand[q[0]][4]
                and x[12] - obs[12] == 3
                and y[12] == obs[12]
            ):
                add("payoff_gold", "Seal::Gold")
    if not jokers and verb == alt == "PLAY" and x[2] and y[2] and len(p) == len(q) == 1:
        blue = [i for i, c in enumerate(hand) if c[4] == 3 and not c[5]]
        old, new = _keys(obs, "consumables"), _keys(x, "consumables")
        if (
            blue == list(q)
            and p != q
            and new == old + ["c_pluto"]
            and _keys(y, "consumables") == old
            and group(x, "hand_levels")[11, 3] == group(obs, "hand_levels")[11, 3] + 1
        ):
            add("payoff_blue", "Seal::Blue")
    if verb == "DISCARD" and alt == "PLAY":
        if grows("j_green_joker", -1, 14, 1) and group(obs, "jokers")[jokers.index("j_green_joker"), 14] >= 1:
            add("discard_event", "j_green_joker")
        if jokers == ["j_burnt"] and not obs[35] and grows("j_burnt", 0, 22) and len({hand[i][1] for i in p}) == 1:
            h = ("HighCard", "Pair", "ThreeOfAKind", "FourOfAKind")
            if (
                len(p) <= 4
                and _upgrade(obs, x, h[len(p) - 1])
                and np.array_equal(group(obs, "hand_levels")[:, :3], group(y, "hand_levels")[:, :3])
            ):
                add("discard_event", "j_burnt")
        if (
            jokers == ["j_trading"]
            and grows("j_trading", 0, 22)
            and not obs[35]
            and len(p) == 1
            and x[29] == obs[29] - 1
            and y[29] == obs[29]
            and x[12] == obs[12] + 3
            and y[12] == obs[12]
        ):
            add("discard_event", "j_trading")
    if not jokers and verb == alt == "DISCARD" and len(p) == len(q) == 1 and hand[p[0]][4] == 4 and not hand[q[0]][4]:
        old, new = _keys(obs, "consumables"), _keys(x, "consumables")
        if new[:-1] == old and new and new[-1] in _TAROTS and _keys(y, "consumables") == old:
            add("payoff_purple", "Seal::Purple")


def _blind_events(obs, x, y, name, add):
    boss = INV["blind"].get(obs[27])
    changed = x[0] and x[27] != obs[27] and INV["blind"].get(x[27]) in _BOSSES
    if boss not in _BOSSES:
        return
    if name == "REROLL_BOSS" and obs[26] == x[26] == 3 and changed and x[12] == obs[12] - 10 and y[17] == obs[27] and y[18] and not y[19]:
        for effect in ITEM_EFFECTS.get(boss, ()):
            if RULES[effect].contrast == ("counter", "exposed"):
                add(effect, boss)
    if (
        name == "SKIP_BLIND"
        and obs[26] in (1, 2)
        and INV["blind"].get(y[17]) == ("bl_small" if obs[26] == 1 else "bl_big")
        and x[26] == obs[26] + 1
        and x[33] == obs[33] + 1
        and y[33] == obs[33]
        and not len(_rows(obs, "tags"))
    ):
        tag = INV["tag"].get(group(obs, "blind_tags")[0, int(obs[26]) - 1])
        cash = {"tag_economy": min(40, obs[12]), "tag_skip": 5 * x[33], "tag_handy": obs[44]}.get(tag, 0)
        if x[0] and cash > 0 and x[12] - obs[12] == cash and y[12] == obs[12]:
            add("tag_history_cash", tag)
        if tag == "tag_boss" and x[12] == obs[12] and changed and y[27] == obs[27]:
            add("tag_boss_reroll", tag)
        if (
            tag == "tag_orbital"
            and x[0]
            and any(_upgrade(obs, x, h, 3) for h in _HANDS)
            and np.array_equal(group(obs, "hand_levels"), group(y, "hand_levels"))
        ):
            add("tag_hand_levels", tag)
        if tag in _PACK_PHASE and x[_PHASES.index(_PACK_PHASE[tag])] and (len(_rows(x, "pack")), x[30]) == _PACK_SHAPE.get(tag, (5, 2)):
            add("tag_pack", tag)


@dataclass(frozen=True)
class NativeEvents:
    comparisons: tuple[Comparison, ...]
    unavailable: tuple[tuple[tuple[tuple[int, tuple[int, ...]], ...], str], ...]
    world: str
    root_key: str
    actor_receipt_sha: str
    step_bindings: tuple[tuple[tuple[int, tuple[int, ...]], str], ...]
    purpose: str = "diagnostic-only; no terminal labels or learner weights"


def checked_native_events(native, root_index, arms, episode):
    """One public common-world checked step per arm; diagnostic, never terminal labels.

    Independently verify the existing source episode/root. No external
    before/after arrays or caller-selected luck can produce native evidence.
    Exact public root and full packet parity is required before every step.
    """
    from mechanic_evidence import verify_native_source

    root = verify_native_source(native, root_index, episode)
    return _checked_native_events(native, root_index, arms, root)


def event_world(root):
    seed = int.from_bytes(sha256(("successor-public-event-v1:" + _root_key(root)).encode()).digest()[:8], "little")
    return seed, f"successor-public-event-v1:{seed}"


def _checked_native_events(native, root_index, arms, root):
    arms = tuple(arms)
    if len(arms) < 2 or len(set(arms)) != len(arms) or arms[0] != (root["action"], tuple(root["picks"])):
        raise ValueError("event capture missing exact incumbent/arm identity")
    # Separate deterministic domain; not a discovery/confirmation task key.
    seed, world = event_world(root)
    steps, shortage = [], []
    first = None
    for start in range(0, len(arms), native.n):
        batch = arms[start : start + native.n]
        active = native.reset([(root_index, seed)] * len(batch), True)
        on, b, packet = native.verify_packet(active, [root_index] * len(batch))
        if first is None:
            first = (b[0][0].copy(), b[2][0].copy(), b[3][0].copy(), b[4][0].copy(), packet.zone_counts[0].copy(), packet.history[0].copy())
        done = dict(native.checked_step(active, *native.forced_arms(active, [(root_index, a) for a in batch]), packet))
        for lane, arm in zip(on, batch, strict=True):
            if int(lane) in done:
                shortage.append(((arm,), "terminal transition; no same-game post-step observation"))
                continue
            try:
                steps.append(capture(root, first[0], arm, native.buf[0][lane], world=world))
            except UnavailableEvent as exc:
                shortage.append(((arm,), str(exc)))
    pairs = {}
    for left, right in combinations(steps, 2):
        try:
            found = event_comparisons(root, *first, left, right)
            for pair in found:
                pairs[pair.identity] = pair
            if not found:
                shortage.append(((left.arm, right.arm), "no attributable public event; effect absent or ambiguous"))
        except UnavailableEvent as exc:
            shortage.append(((left.arm, right.arm), str(exc)))
    receipt_sha = sha256(json.dumps(native.receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return NativeEvents(tuple(pairs.values()), tuple(dict.fromkeys(shortage)), world, _root_key(root), receipt_sha,
                        tuple((step.arm, step.binding.hex()) for step in steps))
