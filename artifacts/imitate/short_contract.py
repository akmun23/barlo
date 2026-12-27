"""Research-only short outcome schema, independent of the simulator.

Legacy terminal outcomes remain [won, ante, blinds, approximate]. Short
outcomes append [reached, cash_delta, next_capacity, boss_capacity, public_endpoint].
Cash delta is actual settled balance minus root balance, never an unpaid RoundEval
reward. A final terminal win has no settled shop endpoint. Cash is diagnostic only.
"""
from hashlib import blake2b
from math import comb, isfinite, log

VERSION = "public-milestone-v3"
CONFIRMATION = "complete-exact-bank-v2"
SOURCE_SCHEMA = "reserved-puzzle-source-v1"
CAPACITY_EPS = log(1.05)


def milestone(kind, root_ante, ante, blinds, won, terminated, state):
    if won:
        return True
    if terminated:
        return False
    # BlindSelect after a clear means the native sole-action auto-advance
    # passed the shop without an observed settled shop; survival is known,
    # but no economy endpoint can be certified in that case.
    return blinds == 1 and state in (0, 3) if kind == "play" else ante == root_ante + 1 and state == 0


def target_identity(obs, ante, round_ctx, *, play_root=None):
    """Settled public endpoint, same current-round payout or next-ante target.

    At a nonboss Shop, on_deck still names the cleared blind, not the next
    upcoming blind. At a boss Shop the ante and on_deck have advanced.
    play_root is (ante, round, slot) from the exact public root observation.
    """
    state = int(max(range(10), key=lambda i: obs[i]))
    slot, boss = int(obs[26]), int(obs[27])
    if play_root is not None:
        root_ante, root_round, cleared = play_root
        if (state != 3 or cleared not in (1, 2, 3) or int(obs[11]) != root_round
                or ante != root_ante + int(cleared == 3) or slot != (1 if cleared == 3 else cleared)):
            return None
        next_slot = cleared % 3 + 1
    else:
        if state != 0 or slot != 1:
            return None
        next_slot = slot
    target, boss_target = float(obs[round_ctx + 39 + next_slot]), float(obs[round_ctx + 42])
    if boss <= 0 or not all(isfinite(x) and x > 0 for x in (target, boss_target)):
        return None
    identity = [state, ante, next_slot, boss, target, boss_target]
    return identity + [int(obs[11])] if play_root is not None else identity


def cash_differences(x, y, expected):
    """Diagnostic paired dollar deltas, no survival or capacity substitution."""
    if len(x) != expected or len(y) != expected or strata(x, y, expected)["exact"] != expected:
        return []
    if not all(a[4] and b[4] and a[8] is not None and a[8] == b[8]
               and a[5] is not None and b[5] is not None and isfinite(a[5]) and isfinite(b[5])
               for a, b in zip(x, y, strict=True)):
        return []
    return [b[5] - a[5] for a, b in zip(x, y, strict=True)]


def strata(x, y, expected):
    counts = dict(expected=expected, observed=0, exact=0, approximate=0, withheld=max(0, expected - min(len(x), len(y))))
    for a, b in zip(x, y):
        counts["observed"] += 1
        counts["withheld" if a is None or b is None else "approximate" if a[3] or b[3] else "exact"] += 1
    return counts


def differences(x, y, objective, expected):
    if len(x) != expected or len(y) != expected or strata(x, y, expected)["exact"] != expected:
        return []
    if objective in ("terminal", "survival"):
        at = 0 if objective == "terminal" else 4
        if any(a[at] not in (0, 1) or b[at] not in (0, 1) for a, b in zip(x, y, strict=True)):
            raise ValueError("nonbinary confirmation target")
        return [b[at] - a[at] for a, b in zip(x, y, strict=True)]
    if objective != "capacity":
        raise ValueError(objective)
    # Both arms survive every predeclared world, with comparable endpoint previews.
    if not all(a[4] and b[4] and a[8] is not None and a[8] == b[8]
               and a[6] is not None and b[6] is not None
               and isfinite(a[6]) and isfinite(b[6]) for a, b in zip(x, y, strict=True)):
        return []
    return [int(b[6] - a[6] >= CAPACITY_EPS) - int(a[6] - b[6] >= CAPACITY_EPS)
            for a, b in zip(x, y, strict=True)]


def estimate(x, y, objective, expected):
    d = differences(x, y, objective, expected)
    n = len(d)
    if not n:
        return dict(n=0, mean=None, variance=None, p=None, direction="abstain")
    mean = sum(d) / n
    var = (sum((v - mean)**2 for v in d) + 1) / n**2
    up = sum(v > 0 for v in d)
    down = sum(v < 0 for v in d)
    discordant = up + down
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(up, down) + 1)) / 2**discordant)
    direction = ("rival" if mean > 0 else "own") if n >= 8 and p <= .05 else "abstain"
    return dict(n=n, mean=mean, variance=var, p=p, direction=direction)


def rank(outcomes, short):
    rows = [o for o in outcomes if o is not None]
    if not rows:
        return (-1., -float("inf")) if short else -1.
    if not short:
        return sum(o[0] + .02 * o[2] for o in rows) / len(rows)
    cap = [o[6] for o in rows if o[4] and o[6] is not None]
    return (sum(o[4] for o in rows) / len(rows), sum(cap) / len(cap) if cap else -float("inf"))


def held(seed, every):
    # Group every decision from a seed. Unlike seed % every, avoids the
    # deterministic deck/phase rotation alias.
    h = blake2b(str(seed).encode(), digest_size=8, person=b"barlo-puzzle-v1").digest()
    return int.from_bytes(h, 'little') % every == 0



def check_header(actual, expected):
    if any(actual.get(k) != v for k, v in expected.items()):
        raise ValueError("different source/model/native/schema/stake receipt")


def check_source(root, source, groups):
    lineage = groups.get(str(root["seed"]))
    header = root["script"].split("\n", 1)[0].split()
    if not lineage or header != ["seed", lineage, "deck", root["deck"], "stake", "8"]:
        raise ValueError("source script differs from reserved lineage")
    return dict(source_sha=source["sha"], lineage=lineage)


def world_seed(base, stride, group, world):
    if base < 0 or stride < 1 or group < 0 or not 0 <= world < stride:
        raise ValueError("invalid diagnostic bank index")
    result = base + stride * group + world
    if result >= 2**64:
        raise ValueError("diagnostic bank overflow")
    return result
