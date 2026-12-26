"""Bound matched economy contrasts, diagnostic only (no terminal labels).

The native entry replays the exact source, uses the existing checked transition
core and one common public-world seed, then runs the prescribed suffix. Pure
capture/measure helpers check integrity, not authenticity. A mismatched hand,
auto-advanced cashout, illegal/terminal step or confounded cash is unavailable.
"""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np
from mechanic_coverage_audit import INV, family, group
from mechanic_economy_evidence import _BACKS, _history, _interest
from mechanic_event_evidence import Step, UnavailableEvent, _keys, _rows, _validate, capture, event_world
from mechanic_evidence import NAMES, Comparison, _root_key
from mechanic_requirements import RULES, Evidence, Stage, admit

CASH = (NAMES.index("CASH_OUT"), ())
SKIP = (NAMES.index("SKIP_BLIND"), ())
INCOME = {"j_to_the_moon", "j_cloud_9", "j_rocket", "j_satellite", "j_golden"}
PLAIN = {"j_joker", "j_jolly", "j_zany", "j_mad", "j_crazy", "j_droll"}


def _digest(arrays):
    h = sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _sha(s):
    return isinstance(s, str) and len(s) == 64 and not set(s) - set("0123456789abcdef")


def paths(root, arms):
    """No caller-suggested continuation choices: exactly one known common suffix."""
    arms = tuple(arms)
    base = root["action"], tuple(root["picks"])
    if len(arms) != 2 or arms[0] != base or len(set(arms)) != 2:
        raise ValueError("missing exact incumbent/economy alternate")
    hold = next((a for a in arms if family(NAMES[a[0]]) == "PLAY" or a == SKIP), None)
    sell = next((a for a in arms if NAMES[a[0]].startswith("SELL_JOKER_") and not a[1]), None)
    if hold is None or sell is None:
        raise UnavailableEvent("not a matched hold/sell economy choice")
    if hold == SKIP and root["family"] == "blind":
        return (hold,), (sell, hold)
    if family(NAMES[hold[0]]) == "PLAY" and root["family"] == "hand" and hold[1]:
        return (hold, CASH), (sell, hold, CASH)
    raise UnavailableEvent("unsupported economy phase or suffix")


@dataclass(frozen=True)
class BoundStep:
    before: bytes
    context: bytes
    packet_sha: str
    score: float
    disposition: str
    event: Step


def bind_step(root, branch, at, previous, before, context, packet_sha, arm, after, *, score, disposition, world):
    """Freeze a checked public transition and its exact pre-action packet identity."""
    phase, next_phase = _validate(before), _validate(after)
    if not _sha(packet_sha) or context.dtype != np.float32 or context.ndim != 1 or not np.isfinite(context).all():
        raise ValueError("invalid economy packet receipt")
    if (
        not isfinite(score)
        or score < 0
        or disposition not in ("action-choice", "deterministic-action", "deterministic-selection", "pointer-choice")
    ):
        raise ValueError("invalid checked action receipt")
    if family(NAMES[arm[0]]) != "PLAY" and score:
        raise ValueError("non-play score")
    prefix = dict(
        parent=_root_key(root),
        branch=branch,
        ordinal=at,
        previous=previous,
        family=phase,
        ante=int(before[10]),
        packet=packet_sha,
        context=sha256(context.tobytes()).hexdigest(),
        score=float(score),
        disposition=disposition,
    )
    if before[10] == after[10]:
        event = capture(prefix, before, arm, after, world=world)
    else:
        # Step.capture normally forbids crossing ante. The single allowed
        # exception is the same explicit boss-clearing PLAY in both branches.
        if (
            phase != "hand"
            or next_phase != "cashout"
            or before[18] != 1
            or after[10] != before[10] + 1
            or before[10] >= 8
            or after[44] != before[44] + 1
            or family(NAMES[arm[0]]) != "PLAY"
            or not score
            or not np.array_equal(before[37:39], after[37:39])
        ):
            raise UnavailableEvent("unmatched ante transition")
        from mechanic_evidence import exact

        exact.pad_macro(*arm)
        payload = after.tobytes()
        binding = sha256(repr((_root_key(prefix), world, *arm)).encode() + before.tobytes() + payload).digest()
        event = Step(arm, world, payload, binding)
    return BoundStep(before.tobytes(), context.tobytes(), packet_sha, float(score), disposition, event)


@dataclass(frozen=True)
class EconomyWitness:
    item: str
    kind: str
    root_key: str
    world: str
    actor_receipt_sha: str
    hold: tuple[BoundStep, ...]
    sold: tuple[BoundStep, ...]
    sale_price: float
    scores: tuple[float, float]
    final_cash: tuple[float, float]
    pre_settlement: tuple[float, float]
    interest: tuple[float, float]
    isolated_effect: float
    comparison: Comparison | None = None


def _decode(root, path, steps, world):
    if len(path) != len(steps) or not steps:
        raise UnavailableEvent("incomplete or auto-advanced suffix")
    after = []
    previous = ""
    for i, (a, s) in enumerate(zip(path, steps, strict=True)):
        o, x = np.frombuffer(s.before, np.float32), np.frombuffer(s.event.after, np.float32)
        ctx = np.frombuffer(s.context, np.float32)
        if s.event.arm != a or (i and steps[i - 1].event.after != s.before):
            raise ValueError("broken economy action chain")
        if (
            bind_step(
                root,
                path[0],
                i,
                previous,
                o,
                ctx,
                s.packet_sha,
                a,
                x,
                score=s.score,
                disposition=s.disposition,
                world=world,
            )
            != s
        ):
            raise ValueError("economy transition binding differs")
        after.append(x)
        previous = s.event.binding.hex()
    return np.frombuffer(steps[0].before, np.float32), after


def _held_tags(obs):
    return tuple(INV["tag"].get(row[0]) for row in _rows(obs, "tags"))


def measure(root, arms, hold_steps, sold_steps, actor_receipt_sha, *, world):
    """Pure bound-pair attribution. Never upgrades stage or trusts caller arrays."""
    if not _sha(actor_receipt_sha) or world != event_world(root)[1]:
        raise ValueError("economy actor/world receipt differs")
    hold_path, sale_path = paths(root, arms)
    o, ha = _decode(root, hold_path, hold_steps, world)
    _, sa = _decode(root, sale_path, sold_steps, world)
    if hold_steps[0].before != sold_steps[0].before or hold_steps[0].packet_sha != sold_steps[0].packet_sha:
        raise ValueError("economy branches differ at the verified root")
    sold, hp, sp = sa[0], ha[0], sa[1]
    slot = int(NAMES[sale_path[0][0]].rsplit("_", 1)[1])
    owned = _keys(o, "jokers")
    if slot >= len(owned) or owned.count(owned[slot]) != 1 or _keys(sold, "jokers") != owned[:slot] + owned[slot + 1 :]:
        raise UnavailableEvent("ambiguous sold Joker identity")
    item, row = owned[slot], _rows(o, "jokers")[slot]
    price = float(row[10])
    if (
        row[6]
        or row[11]
        or price < 0
        or sold[12] != o[12] + price
        or not np.array_equal(np.delete(_rows(o, "jokers"), slot, axis=0), _rows(sold, "jokers"))
    ):
        raise UnavailableEvent("sale effect, visible sticker or other Joker changed")
    if hp[10] != sp[10] or not np.array_equal(hp[37:39], sp[37:39]):
        raise UnavailableEvent("divergent post-action location")
    final = float(ha[-1][12]), float(sa[-1][12])
    key = _root_key(root)
    if hold_path[0] == SKIP:
        before_tags = _held_tags(o)
        visible_tag = INV["tag"].get(group(o, "blind_tags")[0, int(o[26]) - 1]) if o[26] in (1, 2) else None
        if (
            item != "j_diet_cola"
            or visible_tag != "tag_skip"
            or any(t != "tag_double" for t in before_tags)
            or _held_tags(sold) != before_tags + ("tag_double",)
            or not np.array_equal(group(o, "blind_tags"), group(sold, "blind_tags"))
            or not np.array_equal(o[[26, 27, 33, 44]], sold[[26, 27, 33, 44]])
            or _held_tags(hp)
            or _held_tags(sp)
            or _keys(hp, "jokers") != owned
            or _keys(sp, "jokers") != _keys(sold, "jokers")
            or not hp[0]
            or not sp[0]
            or hp[26] != sp[26]
            or hp[26] != o[26] + 1
            or hp[33] != sp[33]
            or hp[33] != o[33] + 1
            or hp[12] - o[12] != 5 * hp[33] * (len(before_tags) + 1)
            or sp[12] - sold[12] != 5 * sp[33] * (len(before_tags) + 2)
        ):
            raise UnavailableEvent("unattributable Double/Skip payout")
        row = Evidence(root["script"], root["ante"], "blind", "sale", item, RULES["sale"].contrast, Stage.NOMINATED)
        admit(row)
        comp = Comparison(key, sale_path[0], hold_path[0], row)
        return EconomyWitness(
            item,
            "double-skip",
            key,
            world,
            actor_receipt_sha,
            hold_steps,
            sold_steps,
            price,
            (0.0, 0.0),
            final,
            (float(o[12]), float(sold[12])),
            (0.0, 0.0),
            5 * hp[33],
            comp,
        )

    # Identical legal play, including same public ordered cards, all hand
    # levels, target and consumed resources. No hidden or inferred identity.
    if (
        not sold[1]
        or not hp[2]
        or not sp[2]
        or not ha[-1][3]
        or not sa[-1][3]
        or any(not np.array_equal(group(o, z), group(sold, z)) for z in ("hand", "deck", "hand_levels", "consumables"))
        or not np.array_equal(
            o[[10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 29, 33, 34, 35, 44]],
            sold[[10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 29, 33, 34, 35, 44]],
        )
        or not np.array_equal(
            hp[[10, 11, 13, 14, 16, 17, 18, 19, 20, 29, 33, 34, 35, 44]],
            sp[[10, 11, 13, 14, 16, 17, 18, 19, 20, 29, 33, 34, 35, 44]],
        )
        or hp[44] != o[44] + 1
        or sp[44] != o[44] + 1
        or _keys(hp, "jokers") != owned
        or _keys(sp, "jokers") != _keys(sold, "jokers")
        or not np.array_equal(np.delete(_rows(hp, "jokers"), slot, axis=0), _rows(sp, "jokers"))
        or _held_tags(hp) != _held_tags(sp)
        or any(not np.array_equal(group(hp, z), group(sp, z)) for z in ("hand", "deck", "hand_levels", "consumables"))
        or _held_tags(ha[-1]) != _held_tags(sa[-1])
        or _keys(ha[-1], "jokers") != owned
        or _keys(sa[-1], "jokers") != _keys(sold, "jokers")
        or not np.array_equal(ha[-1][[10, 11, 26, 29, 33, 44]], sa[-1][[10, 11, 26, 29, 33, 44]])
    ):
        raise UnavailableEvent("hand, score-control resources or other Joker effects diverged")
    held_score, sold_score = hold_steps[0].score, sold_steps[1].score
    if held_score < o[16] - o[15] or sold_score < o[16] - o[15]:
        raise UnavailableEvent("common play did not clear both blinds")
    if not 1 <= int(o[38]) <= len(_BACKS) or _BACKS[int(o[38]) - 1] == "b_challenge":
        raise UnavailableEvent("unsupported economy back")
    base_interest = tuple(_interest(t, t[12]) for t in (hp, sp))
    if _BACKS[int(o[38]) - 1] != "b_green" and None in base_interest:
        raise UnavailableEvent("base interest unavailable")
    interest = tuple(float(v or 0.0) for v in base_interest)
    pre = float(hp[12]), float(sp[12])
    payout_delta = final[0] - pre[0] - (final[1] - pre[1])
    effect = payout_delta - (interest[0] - interest[1])
    expected = 0.0
    extra_pre = 0.0
    held = _rows(hp, "jokers")[slot]
    if item in INCOME and not row[12] and not row[13]:
        if held_score != sold_score or held[6]:
            raise UnavailableEvent("income Joker changed scoring/debuff")
        kind = "income"
        if item == "j_to_the_moon":
            # Green Deck earns no interest, so there the Joker adds none.
            if hp[41] != sp[41] + (_BACKS[int(o[38]) - 1] != "b_green"):
                raise UnavailableEvent("interest multiplier not isolated")
        elif item == "j_rocket":
            expected = float(row[22] + 2 * o[18])
            if held[22] != expected:
                raise UnavailableEvent("Rocket boss payout not witnessed")
        elif item == "j_cloud_9":
            deck = _rows(hp, "deck")
            expected = float(np.count_nonzero(deck[:, 2] == 9))
            if len(deck) != hp[29] or held[22] != expected:
                raise UnavailableEvent("incomplete public Nine census")
        elif item == "j_satellite":
            ctx = np.frombuffer(hold_steps[-1].context, np.float32)
            flags = [_history(ctx, i) for i in range(2, 14)]
            if None in flags or any(v not in (0, 1) for v in flags):
                raise UnavailableEvent("planet-use history unavailable")
            expected = float(sum(flags))
            if held[22] != expected:
                raise UnavailableEvent("Satellite planet count not witnessed")
        else:
            expected = 4.0
    elif item in PLAIN and row[13]:
        kind = "rental"
        extra_pre = -3.0
        if (
            o[37] != 8
            or held[13] != 1
            or (row[12] > 1 and (held[12] != row[12] - 1 or (row[12] == 2 and held[6] != 1)))
        ):
            raise UnavailableEvent("rental/perishable lifecycle not witnessed")
        if hp[21] != o[21] or sold[21] != o[21] - int(row[4] == 4) or sp[21] != sold[21]:
            raise UnavailableEvent("compound Negative slot not witnessed")
    elif item in PLAIN and not row[12] and not row[13] and interest[0] != interest[1]:
        kind = "reserve-interest"
    else:
        raise UnavailableEvent("no supported isolated economy mechanism")
    if (
        pre[0] - pre[1] != -price + extra_pre
        or effect != expected
        or hp[24] != sp[24]
        or (item != "j_to_the_moon" and hp[41] != sp[41])
    ):
        raise UnavailableEvent("cashout effect is confounded or missing")
    # These hand-root roles have no matching current registry phase; keep
    # measured receipt only, not a forged shop-stage Comparison.
    if item == "j_to_the_moon":
        # Separate the contribution of the modifier at the held balance
        # from the real comparison, which also includes sale proceeds.
        base_interest = hp.copy()
        base_interest[41] = sp[41]
        isolated = interest[0] - float(_interest(base_interest, hp[12]) or 0.0)
    else:
        isolated = (
            interest[0] - interest[1] if kind == "reserve-interest" else extra_pre if kind == "rental" else expected
        )
    return EconomyWitness(
        item,
        kind,
        key,
        world,
        actor_receipt_sha,
        hold_steps,
        sold_steps,
        price,
        (held_score, sold_score),
        final,
        pre,
        interest,
        float(isolated),
    )


@dataclass(frozen=True)
class NativeEconomyEvidence:
    root_key: str
    world: str
    actor_receipt_sha: str
    arms: tuple
    witness: EconomyWitness | None
    unavailable: str = ""
    attempted_bindings: tuple = ()


def checked_economy_suffix(native, root_index, arms, episode):
    """Actual exact source replay + prescribed suffix, no model or new world policy."""
    from mechanic_evidence import verify_native_source
    from mechanic_terminal_teacher import v3_nominate
    from own_terminal_teacher import require_no_dead_end, successor_terminal_status
    from successor_actor import UnsupportedPublicEvidence

    root = verify_native_source(native, root_index, episode)
    arms = tuple((int(a), tuple(map(int, p))) for a, p in arms)
    seed, world = event_world(root)
    receipt = sha256(json.dumps(native.receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    key = _root_key(root)
    branches, attempted = [], []
    root_packet = common_play = None
    try:
        for path in paths(root, arms):
            active = native.reset([(root_index, seed)], True)
            on, b, packet = native.verify_packet(active, [root_index])
            initial = _digest((*b, *packet.arrays()))
            if root_packet is None:
                root_packet = initial
                if not set(arms) <= set(v3_nominate(root, b[0][0], b[2][0], b[3][0], packet, 0)["actions"]):
                    raise ValueError("economy arm absent from exact native candidate set")
            elif initial != root_packet:
                raise ValueError("economy common-world public root packet differs before suffix")
            previous = ""
            steps = []
            bindings = []
            attempted.append((path, bindings))
            for i, arm in enumerate(path):
                if i:
                    try:
                        on, b, packet = native.input_rows(active)
                    except UnsupportedPublicEvidence as exc:
                        raise UnavailableEvent(f"public suffix packet unavailable at {i}: {exc}") from exc
                lane = int(on[0])
                before, context = b[0][0].copy(), packet.history[0].copy()
                packet_sha = _digest((*b, *packet.arrays())) if i else initial
                if i and not b[2][0, arm[0]]:
                    raise UnavailableEvent(f"common suffix action no longer legal at {i}")
                if family(NAMES[arm[0]]) == "PLAY":
                    # No continuations with changed public hand or pointer
                    # semantics are falsely compared as the same play.
                    play = (group(before, "hand").tobytes(), b[4][0].tobytes())
                    if common_play is None:
                        common_play = play
                    elif play != common_play:
                        raise UnavailableEvent("common PLAY hand or public selection semantics changed")
                info, disp = native.checked_info(active, *native.forced_arms(active, [(root_index, arm)]), packet)
                if successor_terminal_status(info, active):
                    raise UnavailableEvent("terminal step; no same-game suffix")
                require_no_dead_end(info, active)
                s = bind_step(
                    root,
                    path[0],
                    i,
                    previous,
                    before,
                    context,
                    packet_sha,
                    arm,
                    native.buf[0][lane],
                    score=float(info["hand_score"][lane]),
                    disposition=disp[0],
                    world=world,
                )
                steps.append(s)
                previous = s.event.binding.hex()
                bindings.append(previous)
            branches.append(tuple(steps))
        found, shortage = measure(root, arms, *branches, receipt, world=world), ""
    except UnavailableEvent as exc:
        found, shortage = None, str(exc)
    return NativeEconomyEvidence(key, world, receipt, arms, found, shortage, tuple((p, tuple(b)) for p, b in attempted))
