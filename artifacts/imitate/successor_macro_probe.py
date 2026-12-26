"""One-step common-public-world observations; not terminal or training labels."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from label_journal import encode, sha
from mechanic_event_evidence import _PHASES, _SIZE
from mechanic_evidence import _root_key, verify_native_source
from mechanic_requirements import source
from own_terminal_teacher import BootstrapNative, SuccessorNative, require_no_dead_end, successor_terminal_status
from successor_actor import CANONICAL_ACTIONS
from successor_journal import ordered_arm

KIND = "successor-public-macro-v1"


class UnavailableProbe(ValueError):
    """No complete supported comparison; never a negative action label."""


@dataclass(frozen=True)
class Budget:
    worlds: int = 4
    max_arms: int = 192
    max_steps: int = 768

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("invalid macro probe budget")
        if self.worlds < 2 or self.max_arms < 2 or self.max_steps < self.worlds * 2:
            raise ValueError("macro probe requires a paired world panel")


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def world_panel(root, budget):
    # Separate high-bit namespace from the terminal teacher's low-range
    # arithmetic stages. Root and index are public; shared across all arms.
    worlds = tuple((1 << 63) | (int(digest([KIND, _root_key(root), i])[:16], 16) >> 1)
                   for i in range(budget.worlds))
    if len(set(worlds)) != len(worlds):
        raise UnavailableProbe("common-world seed collision")
    return worlds


def design(root, arms, budget=Budget()):
    arms = tuple(map(ordered_arm, arms))
    if len(arms) < 2 or len(set(arms)) != len(arms) or arms[0] != ordered_arm((root["action"], root["picks"])):
        raise ValueError("macro panel requires distinct ordered arms and exact incumbent")
    if len(arms) > budget.max_arms or len(arms) * budget.worlds > budget.max_steps:
        raise UnavailableProbe("macro panel exceeds fixed budget; no partial arms")
    return arms, world_panel(root, budget)


@dataclass(frozen=True)
class Observable:
    phase: str
    ante: int
    round: int
    dollars: float
    hands: float
    discards: float
    chips: float
    target: float


def visible(obs):
    if (obs.shape != (_SIZE,) or obs.dtype != np.float32 or not np.isfinite(obs[:17]).all()
            or not np.array_equal(obs[:10], np.eye(10)[obs[:10].argmax()])):
        raise ValueError("invalid public macro observation")
    ante, rnd = map(int, obs[10:12])
    if (ante, rnd) != tuple(obs[10:12]) or not 0 <= ante <= 9 or rnd < 0 or np.any(obs[13:17] < 0):
        raise ValueError("invalid public macro resources")
    return Observable(_PHASES[obs[:10].argmax()], ante, rnd, *map(float, obs[12:17]))


@dataclass(frozen=True)
class Outcome:
    arm: tuple
    world: int
    disposition: str
    before: Observable
    after: Observable | None
    hand_score: float | None
    terminal_round_chips: float | None
    blinds_cleared: int
    dollars_whole: int  # native i32 whole-dollar report (saturates at i32 limits)
    terminated: bool
    won: bool
    ante: int
    round: int
    strategic_value: str = "unresolved; separate long-horizon planning required"


def observe(info, active, on, arms, worlds, before, post, dispositions):
    """Strictly interpret actual native step results, never stale done-lane obs."""
    done = dict(successor_terminal_status(info, active))
    require_no_dead_end(info,active)
    if not np.array_equal(np.flatnonzero(active), on):
        raise ValueError("macro probe lane order differs")

    def column(name, integer=False):
        value = np.asarray(info.get(name))
        if (value.shape != active.shape or not np.issubdtype(value.dtype, np.number)
                or (integer and not np.issubdtype(value.dtype, np.integer)) or not np.isfinite(value[on]).all()):
            raise ValueError(f"missing/malformed macro outcome: {name}")
        return value[on]

    names = ("blinds", "dollars", "ante", "round", "played_cards")
    ints = tuple(column(n, True) for n in names)
    results = []
    for lane, arm, world, prior, disp, blinds, cash, ante, rnd, played, score, final_score in zip(
            on, arms, worlds, before, dispositions, *ints, column("hand_score"), column("score"), strict=True):
        terminal = int(lane) in done
        won = done[int(lane)][0] if terminal else False
        is_play = CANONICAL_ACTIONS[arm[0]].startswith("PLAY")
        if blinds < 0 or rnd < 0 or played < 0 or score < 0 or final_score < 0 or bool(played) != is_play:
            raise UnavailableProbe("native play/clear metric unavailable or inconsistent")
        after = None if terminal else visible(post[lane])
        if after is not None and ((after.ante, after.round) != (ante, rnd) or after.phase == "over"
                                  or (abs(after.dollars) < (1 << 24) and after.dollars != cash)):
            raise ValueError("native outcome/post public observation mismatch")
        results.append(Outcome(arm, world, disp, prior, after, float(score) if played else None,
                               float(final_score) if terminal else None, int(blinds), int(cash), terminal, won, int(ante), int(rnd)))
    return tuple(results)


def complete(arms, worlds, outcomes):
    expected = {(arm, world) for arm in arms for world in worlds}
    actual = [(o.arm, o.world) for o in outcomes]
    if len(expected) != len(arms) * len(worlds) or not expected or len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("incomplete/duplicate macro common-world panel")
    by_key = {(o.arm, o.world): o for o in outcomes}
    return tuple(by_key[arm, world] for arm in arms for world in worlds)


def probe(native, root_index, episode, arms, *, budget=Budget()):
    """Dormant strict entrypoint; existing qualification gate remains authoritative.

    Only public reseeded worlds, never the source game's actual future. All
    requested arms must succeed; a shortage aborts rather than filtering rows.
    """
    if isinstance(native,BootstrapNative):
        from successor_bootstrap_teacher import validate_identity
        validate_identity(native.receipt["native"],native.config,native.policy_receipt)
        context = dict(policy_kind="native-bootstrap-v1",policy_receipt_sha=digest(native.policy_receipt))
    elif isinstance(native,SuccessorNative):
        context = dict(policy_kind="learned-checkpoint",native_checkpoint_sha=sha(native.model_path))
    else:
        raise ValueError("macro probe unknown continuation context")
    root = verify_native_source(native, root_index, episode)
    arms, worlds = design(root, arms, budget)
    tasks = [(arm, world) for arm in arms for world in worlds]
    results = []
    for start in range(0, len(tasks), native.n):
        batch = tasks[start:start + native.n]
        active = native.reset([(root_index, world) for _, world in batch], True)
        on, b, packet = native.verify_packet(active, [root_index] * len(batch))
        actions, picks = native.forced_arms(active, [(root_index, a) for a, _ in batch])
        before = tuple(map(visible, b[0]))
        info, disp = native.checked_info(active, actions, picks, packet)
        results.extend(observe(info, active, on, [a for a, _ in batch], [w for _, w in batch],
                               before, native.buf[0], disp))
    outcomes = complete(arms, worlds, results)
    group, split = source(root["script"])
    names = (Path(__file__).name, "own_terminal_teacher.py", "successor_actor.py", "mechanic_evidence.py",
             "mechanic_event_evidence.py", "mechanic_requirements.py", "successor_journal.py",
             "harvest_coverage.py", "label_journal.py")
    files = tuple(Path(__file__).with_name(name) for name in names)
    receipt = dict(kind=KIND, scope="one native transition only; not training labels", root=_root_key(root),
                   episode=digest(episode), source_group=group, split=split, native=native.receipt["native"],
                   actor_receipt=digest(native.receipt), context=context,
                   source_policy_kind="verified-script", source_script_sha=digest(root["script"]),
                   code=digest([(p.name, sha(p)) for p in files]), budget=asdict(budget), arms=arms, worlds=worlds)
    receipt["outcomes_sha"] = digest([asdict(o) for o in outcomes])
    receipt["identity"] = digest(receipt)
    return receipt, outcomes
