"""Label decisions by playing the alternatives out. RESEARCH ONLY.

Our model plays Gold games and one decision per game is sampled. The model does
not choose what is tested: every legal kind of action is, with several versions
where cards are chosen. They race: all play a few shared worlds, the weaker ones
drop out and the rest get more. The winner is then judged against the model's
own move in fresh worlds the race never saw, so a lucky run is not a label.

A world keeps everything the player can see and redraws the rest. The model only
plays the rest of the game after each alternative. A world it cannot finish on
supported evidence is withheld, never counted as a loss.
"""
import argparse
import collections
import hashlib
import itertools
import json
import math
import struct
import time
from pathlib import Path

import antezero_sim
import computed
import numpy as np
import successor_actor as exact
import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from computed import sha
from own_terminal_teacher import SuccessorNative
from proposal_contract import PROPOSAL_SCHEMA, select_orders, select_plays
from short_contract import (
    CONFIRMATION,
    SCOUT_SCHEMA,
    SOURCE_SCHEMA,
    capture_survival,
    cash_differences,
    check_source,
    confirmation_receipt,
    endpoint_quality,
    estimate,
    milestone,
    pair_quality,
    scout_keep,
    scout_summary,
    strata,
    survival_proof,
    target_identity,
    withheld_short,
    world_seed,
)
from short_contract import VERSION as SHORT_VERSION
from short_contract import rank as outcome_rank
from successor_mechanic_candidates import (
    VMAP,
    CandidateTargetShortage,
    candidate_evidence,
    family,
    group,
    successor_candidate_arms,
)

from barlo.eval import research_options

NAMES = exact.CANONICAL_ACTIONS
PHASES = {"play": (1,), "shop": (3,), "pack": (4, 5, 6, 7, 8), "blind": (0,)}
REJOIN_WORLDS = 2
MECHANIC_SCHEMA = "public-mechanic-contrast-v1"
#: Same public milestone for all alternatives: the current blind or the next ante.
SHORT = {"play": "current_blind_post_cashout_shop", "shop": "next_ante_blind_select", "pack": "next_ante_blind_select", "blind": "next_ante_blind_select"}
HARVEST_THREADS = 6
#: Columns of `public_facts_into`.
FACTS = 19
#: Share of the positions met before that are worked out again to check them.
AUDIT = 1 / 32
#: What a face-down card shows for its kind, in column 1 of its token.
HIDDEN = 300
#: A remembered move: action, card slots and what the model was given.
MOVE = struct.Struct(f"<h{exact.WIDTH}s8s")
MOVE_ROW = np.dtype([("action", "<i2"), ("picks", "i1", exact.WIDTH), ("inputs", "V8")])


class HalfPrecision(computed.WithTokens):
    """The encoder in 16 bits, for playing games on: about twice as fast, and nearly always the same move."""

    def forward(self, x, src_key_padding_mask):
        with torch.autocast(x.device.type, torch.float16):
            out = super().forward(x, src_key_padding_mask).float()
        if not torch.isfinite(out).all():
            raise FloatingPointError("16 bits are too few for this position")
        return out


def packet_prints(packet):
    columns = [np.ascontiguousarray(a).reshape(len(a), -1).view(np.uint8) for a in packet.arrays()]
    return [hashlib.blake2b(row, digest_size=8).digest() for row in np.concatenate(columns, 1)]


def numpy_moves(result):
    actions, picks = result[:2]
    if actions.is_cuda:
        moves = torch.cat((actions[:, None], picks), 1).int().cpu().numpy()
        return moves[:, 0], moves[:, 1:]
    return actions.cpu().numpy().astype(np.int32), picks.cpu().numpy().astype(np.int32)


def root_at(b, a, p, packet, fingerprint, j):
    """What proves that a replayed decision is the one in row `j` of the batch, and the model's move there."""
    return dict(
        ante=int(b[0][j, 10]), state=int(b[0][j, :10].argmax()), action=int(a[j]), picks=[int(x) for x in p[j] if x >= 0],
        hctx=b[4][j].tolist(), zone_counts=packet.zone_counts[j].tolist(), fingerprint=[int(v) for v in fingerprint])


@torch.no_grad()
def harvest(model, dev, n, base, antes, wanted=None):
    """One sampled decision per game with at least two legal actions; `wanted(obs, packet, row)` narrows it."""
    env = BalatroVecEnv(n, threads=HARVEST_THREADS, **exact.exact_options({**research_options(), "record": True}))
    core, seen = env._core, exact.Buffers(env._core, n)
    buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
    rng, kinds = np.random.default_rng(base), list(PHASES)
    live, matched, roots = np.ones(n, np.uint8), np.zeros(n, int), {}
    for i in range(n):
        env.set_deck(i, DECKS[i % len(DECKS)], 8)
    core.reset_active(np.arange(n, dtype=np.uint64) + base, live, *buf)
    while live.any():
        try:
            on, b, packet, result = seen.decide(model, dev, buf, live)
        except exact.UnsupportedPublicEvidence as e:
            live[[i for i, _ in e.details]] = 0
            continue
        a, p = numpy_moves(result)
        prints = None
        for j, i in enumerate(on):
            kind, ante = kinds[i % len(kinds)], int(b[0][j, 10])
            if int(b[0][j, :10].argmax()) not in PHASES[kind] or not antes[0] <= ante <= antes[1] or b[2][j].sum() < 2:
                continue
            if wanted is not None and not wanted(b[0][j], packet, j):
                continue
            matched[i] += 1
            if rng.random() * matched[i] < 1:
                if prints is None:
                    prints = core.policy_fingerprints(on, *buf)
                roots[int(i)] = dict(
                    root_at(b, a, p, packet, prints[j], j),
                    seed=base + int(i), deck=DECKS[i % len(DECKS)], kind=kind, script=core.recorded_scripts([int(i)])[0])
        act, picks = np.full(n, -1, np.int32), np.full_like(env._cards, -1)
        act[on], picks[on] = a, p
        info = core.step_active(act, picks, live, *buf)
        if info["illegal"][on].any():
            raise RuntimeError("model proposed an illegal move")
        live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
    env.close()
    return [roots[i] for i in sorted(roots)]


def spread(own, every, packet, versions, rng, hand_classes=None, report=None):
    """Bounded screening across action families, public hand classes and order contrasts."""
    kinds = collections.defaultdict(list)
    for a, p in every:
        name = NAMES[a]
        if a not in (exact.JOKER_ACTION, exact.HAND_ACTION):
            kinds["PLAY" if name.startswith("PLAY") else a].append((int(a), tuple(int(x) for x in p)))
    out, evidence = [], {}
    for kind, arms in kinds.items():
        if kind == "PLAY":
            worth = {int(m): (float(clear), float(share)) for m, (share, clear) in zip(packet.plays[0], packet.values[0], strict=True) if m > 0}
            choices, details = select_plays(own, arms, worth, hand_classes or {}, versions)
            out += choices
            evidence["play"] = details
        else:
            arms = [arm for arm in arms if arm != own]
            out += [arms[k] for k in sorted(rng.permutation(len(arms))[:versions])]
    for action, selector in ((exact.JOKER_ACTION, exact.JOKER_SELECTOR), (exact.HAND_ACTION, exact.HAND_SELECTOR)):
        previews = [(tuple(int(x) for x in packet.order_picks[0, k] if x >= 0), float(packet.order_features[0, k, 0]))
                    for k in np.flatnonzero(packet.order_valid[0]) if packet.order_selector[0, k] == selector]
        choices, details = select_orders(own, action, every, previews)
        out += choices
        evidence[NAMES[action]] = details
    out = list(dict.fromkeys(arm for arm in out if arm != own))
    if report is not None:
        report.update(evidence, total=len(out),
                      no_reorder_baseline=own[0] not in (exact.JOKER_ACTION, exact.HAND_ACTION)
                      or any(a not in (exact.JOKER_ACTION, exact.HAND_ACTION) for a, _ in out))
    return out


def mechanic_context(obs):
    """Public phase and current visible Joker combination, not action benefit."""
    jokers = group(obs, "jokers")
    slots = tuple(int(i) for i in np.flatnonzero(jokers[:, 0]))
    names = candidate_evidence(obs, (exact.JOKER_ACTION, slots))["joker_order"]
    # Never copy a concealed row. Slot, edition/debuff/stickers and displayed
    # mult/xmult/chips/value counts of visible cards remain distinct.
    visible = [[i, name, [float(x) for x in jokers[i, [4, 6, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23]]] if name is not None else []]
               for i, name in zip(slots, names, strict=True)]
    slot = int(obs[26])
    tag = int(group(obs, "blind_tags")[0, slot - 1]) if int(obs[:10].argmax()) == 0 and slot in (1, 2) else None
    return dict(phase=int(obs[:10].argmax()), blind=int(obs[17]), next_slot=slot, boss=int(obs[27]), tag=tag, jokers=visible)


def mechanic_move(obs, arm, context):
    """Exact ordered physical slots and public values; concealed identity stays unknown."""
    evidence = candidate_evidence(obs, arm)
    evidence["picks"] = list(map(int, arm[1]))
    evidence["targets"] = [list(x) for x in evidence["targets"]]
    evidence["tag"] = context["tag"] if evidence["action"] == "SKIP_BLIND" else None
    return evidence


def mechanic_keys(own, rival, context):
    """Mechanisms represented by a real alternative pair, not by inventory exposure."""
    keys = set()
    for move in (own, rival):
        kind = family(move["action"])
        keys.add("family:" + kind)
        if move["item"] is not None:
            keys.add(f"item:{kind}:{move['item']}")
        if move["tag"]:
            keys.add(f"skip_tag:{move['tag']}")
        for target in move["targets"]:
            if not target:
                keys.add(f"target:{kind}:unknown")
                continue
            keys.add(f"target:{kind}:{target[0]}")
            if target[1]:
                keys.add(f"target:{kind}:edition_{target[1]}")
            if target[2]:
                keys.add(f"target:{kind}:seal_{target[2]}")
        if move["action"].startswith("PLAY_"):
            keys.add("declared:" + move["action"])
    same_set_order = own["picks"] != rival["picks"] and sorted(own["picks"]) == sorted(rival["picks"])
    if same_set_order and family(own["action"]) == family(rival["action"]) == "PLAY":
        keys.add("contrast:played_order")
    if same_set_order and own["action"] == rival["action"] and own["item"] == rival["item"] == "c_death":
        keys.add("contrast:death_order")
    if "family:REORDER_JOKERS" in keys and any(row[1] in ("j_blueprint", "j_brainstorm") and not row[2][1] for row in context["jokers"]):
        keys.add("contrast:copy_joker_order")
    return keys


def mechanic_audit(obs, own, every, others, context):
    """Legal catalogue and screened candidate facts, compacted to a per-root key set."""
    incumbent = mechanic_move(obs, own, context)
    selected = {arm: mechanic_move(obs, arm, context) for arm in others}
    catalogue = set()
    for arm in every:
        if arm != own:
            evidence = selected.get(arm)
            if evidence is None:
                evidence = mechanic_move(obs, arm, context)
            catalogue.update(mechanic_keys(incumbent, evidence, context))
    return dict(context=context, incumbent=incumbent, catalogue_available=bool(every), catalogue=sorted(catalogue),
                screened=[], screened_exact=[], screened_survival_exact=[], rival=None, selected=[]), selected


def finish_mechanic_audit(audit, candidates, own, seen, i, rival):
    """Only race attempts are screened; exact support and fixed confirmation stay separate."""
    screened, supported, survival_supported = set(), set(), set()
    for arm, evidence in candidates.items():
        worlds = seen.get((i, arm), ())
        if worlds:
            keys = mechanic_keys(audit["incumbent"], evidence, audit["context"])
            screened.update(keys)
            pairs = list(zip(seen.get((i, own), ()), worlds))
            if any(pair_quality(a, b) == 0 for a, b in pairs):
                supported.update(keys)
            if any(a is not None and b is not None and len(a) == len(b) == 11 and pair_quality(a, b, "survival") == 0 for a, b in pairs):
                survival_supported.update(keys)
    audit.update(screened=sorted(screened), screened_exact=sorted(supported), screened_survival_exact=sorted(survival_supported))
    if rival is not None:
        audit["rival"] = candidates[rival]
        audit["selected"] = sorted(mechanic_keys(audit["incumbent"], audit["rival"], audit["context"]))


def protect_source_macro(root, own, inputs, packet):
    """Historical source actions are legal contenders, never assumed good teachers."""
    source = int(root["source_action"]), tuple(root["source_picks"])
    if source == own:
        return None, "same_incumbent"
    try:
        exact.decision_disposition(inputs[2], inputs[3], inputs[4], packet.zone_counts,
                                   np.array([source[0]], np.int32), exact.pad_macro(*source)[None, :])
    except ValueError:
        return None, "actor_illegal"
    return source, "protected_contender"


class Labeller(SuccessorNative):
    #: Stop every game at its public milestone: survival is separate from terminal win.
    short = False
    #: Stop every game after so many further decisions and take the model's own judgement of how likely it is to be won.
    horizon = 0
    #: What games are played on with.
    encoder = computed.WithTokens

    def __init__(self, *args, world_base=None, stride=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.world_base, self.stride = world_base, stride
        self.moves, self.root_keys, self.rng = {}, {}, np.random.default_rng(0)
        self.mechanic_candidates = {}
        self.round_ctx = next(offset for name, offset, _, _ in antezero_sim.balatro_obs_layout()[0] if name == "round_ctx")

    def screening_seed(self, i, w):
        if self.world_base is None or self.stride is None:
            raise ValueError("screening needs an explicit diagnostic bank")
        return world_seed(self.world_base, self.stride, self.rows[i]["world_group"], w)

    @torch.no_grad()
    def arms(self, model, dev, versions):
        """The model's move first, then every other legal kind of action."""
        out, spare = {}, {}
        for i, root in enumerate(self.rows):
            on, b, packet = self.input_rows(self.reset([(i, 0)], False))
            if not all(self.verify(on, [i])):
                raise ValueError("replayed decision differs from the recorded one")
            if (root["ante"] != int(b[0][0, 10]) or root["state"] != int(b[0][0, :10].argmax())
                    or not np.array_equal(root["hctx"], b[4][0]) or not np.array_equal(root["zone_counts"], packet.zone_counts[0])):
                raise ValueError("source replay context differs from recorded root")
            self.public_computed[i] = tuple(z[0].copy() for z in packet.arrays())
            # The source policy generated positions, not targets. Recompute
            # the incumbent using the current candidate/continuation policy.
            again = numpy_moves(exact.actor(model, dev, *b, packet))
            own = int(again[0][0]), exact.unpack_macro(int(again[0][0]), again[1][0])
            root.setdefault("source_action", root["action"])
            root.setdefault("source_picks", root["picks"])
            root["action"], root["picks"] = own[0], list(own[1])
            root["replayed_packet"] = packet_prints(packet)[0].hex()
            context = mechanic_context(b[0][0])
            root["mechanic_audit"], self.mechanic_candidates[i] = mechanic_audit(b[0][0], own, [], [], context)
            try:
                every = successor_candidate_arms(root, b[0][0], packet.plays[0], packet.values[0], b[2][0], b[3][0], VMAP, packet, 0)
            except CandidateTargetShortage as e:
                out[i] = str(e)
                continue
            source, root["source_contender"] = protect_source_macro(root, own, b, packet)
            if source is not None and source not in every:
                every.append(source)
            # Existing actor-validated declared candidates are public evidence;
            # ambiguous generic PLAY is not assigned an invented category.
            classes = collections.defaultdict(set)
            for a, picks in every:
                if NAMES[a].startswith("PLAY_"):
                    classes[sum(1 << x for x in picks)].add(NAMES[a])
            evidence = {}
            others = spread(own, every, packet, versions, np.random.default_rng(root["seed"]), classes, evidence)
            if source is not None and source not in others:
                others.append(source)
            evidence["total"] = len(others)
            evidence["source_contender"] = root["source_contender"]
            root["proposal_coverage"] = evidence
            root["mechanic_audit"], self.mechanic_candidates[i] = mechanic_audit(b[0][0], own, every, others, context)
            if self.redraw([(i, self.screening_seed(i, w)) for w in range(REJOIN_WORLDS)], range(REJOIN_WORLDS)):
                out[i] = "hidden cards cannot be redrawn exactly"
                continue
            if self.short:
                # The same plan in another order ends alike in every world, so the race needs no screening for it.
                spare[i] = [own, *others]
                continue
            if len(others) >= self.n:
                raise ValueError("more alternatives than lanes")
            same = self.rejoining(model, dev, i, [own, *others]) if others else set()
            others = [arm for arm in others if arm not in same or arm == source]
            out[i] = [own, *others] if others else "no alternative leads elsewhere"
        # Even if the incumbent survives every scout world, another arm can
        # preserve survival while improving the build. Do not remove it.
        for i, v in spare.items():
            out[i] = v if len(v) > 1 else "no alternative leads elsewhere"
        return out

    def rejoining(self, model, dev, i, arms, steps=12):
        """Alternatives that only reorder the model's plan: their line comes back
        to a decision of the model's own line in every world tried."""
        same = set(arms[1:])
        for w in range(REJOIN_WORLDS):
            live = self.reset([(i, self.screening_seed(i, w))] * len(arms), True)
            self.verify_packet(live, [i] * len(arms))
            seen = [set() for _ in arms]
            for step in range(steps):
                on = np.flatnonzero(live)
                act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
                if step == 0:
                    for k, (a, p) in enumerate(arms):
                        act[k], picks[k] = a, exact.pad_macro(a, p)
                else:
                    try:
                        on, b, packet = self.input_rows(live)
                    except exact.UnsupportedPublicEvidence as e:
                        live[[k for k, _ in e.details]] = 0
                        on = np.flatnonzero(live)
                        if not len(on):
                            break
                        on, b, packet = self.input_rows(live)
                    for k, fp in zip(on, self.core.policy_fingerprints(np.asarray(on, np.int64), *self.buf), strict=True):
                        seen[k].add(tuple(fp))
                    act[on], picks[on] = numpy_moves(exact.actor(model, dev, *b, packet))
                info = self.core.step_active(act, picks, live, *self.buf)
                if info["illegal"][on].any():
                    raise RuntimeError("illegal move while screening alternatives")
                live[(info["terminated"] | info["truncated"]).astype(bool)] = 0
                if not live.any():
                    break
            same &= {arm for arm, s in zip(arms[1:], seen[1:], strict=True) if s & seen[0]}
        return same

    def keys(self, on):
        """One short key per lane of all the scores and proposed orders depend on: the observation, the public context
        and the visible cards counted. Finding them is what costs, so lanes with a known key are spared it."""
        facts = np.empty((len(on), FACTS), np.float32)
        self.core.public_facts_into(on.tolist(), facts)
        columns = (np.array(self.core.policy_fingerprints(on, *self.buf), np.uint64), *self.computed.context(on), facts)
        rows = np.concatenate([np.ascontiguousarray(a).view(np.uint8).reshape(len(on), -1) for a in columns], 1)
        return [hashlib.blake2b(row, digest_size=16).digest() for row in rows]

    def concealed(self, on):
        """Which lanes have a face-down hand card or Joker. Their scores also depend on what the player has worked out
        about those cards, which no key holds."""
        obs = self.buf[0][on]
        return np.any([(obs[:, at + 1:at + n * width:width] == HIDDEN).any(1) for name, at, n, width in self.env.groups
                       if name in ("hand", "jokers")], 0)

    def audited(self, n):
        """Which of n known positions are worked out again all the same, to prove that the key says it all."""
        return self.rng.random(n) < AUDIT

    def decide(self, model, dev, active):
        """The model's moves. About a third of the positions come up again, in another world or after another first
        move: a position that is the same in every input gets the move it got before, unless a card is face down."""
        on = np.flatnonzero(active)
        keys = [j if hidden else key for j, (key, hidden) in enumerate(zip(self.keys(on), self.concealed(on), strict=True))]
        audit = self.audited(len(on))
        first = {key: j for j, key in reversed(list(enumerate(keys))) if key not in self.moves}
        todo = sorted({*first.values(), *np.flatnonzero(audit)})
        if todo:
            some = np.zeros_like(active)
            some[on[todo]] = 1
            _, inputs, packet = self.input_rows(some, snapshot=False)
            prints = packet_prints(packet)
            result = exact._actor_from_valid_packet(model, dev, *inputs, packet, encoder_type=self.encoder)
            for j, action, picks, seen in zip(todo, *numpy_moves(result), prints, strict=True):
                move = self.moves.setdefault(keys[j], MOVE.pack(action, bytes(picks.astype(np.int8)), seen))
                if MOVE.unpack(move)[2] != seen:
                    raise ValueError("a position with the same key has other inputs")
        moves = np.frombuffer(b"".join(self.moves.pop(key) if isinstance(key, int) else self.moves[key] for key in keys), MOVE_ROW)
        return on, moves["action"].astype(np.int32), moves["picks"].astype(np.int32)

    def worth(self, model, dev, active):
        """(lanes, how likely the model thinks each game is to be won from here)."""
        on, inputs, packet = self.input_rows(active, snapshot=False)
        return on, model.value(exact._actor_from_valid_packet(model, dev, *inputs, packet, encoder_type=self.encoder)[4]).clamp(0, 1).tolist()

    @torch.no_grad()
    def play_out(self, model, dev, tasks):
        """{(root, arm, world): [won, ante, blinds beaten, approximate order] or None if withheld}.

        Short puzzles append [milestone reached, settled cash delta, next capacity, boss capacity,
        public endpoint, survival receipt, full-path valid]. A later failure may withhold
        diagnostics without erasing a previously observed blind-clear receipt.
        Local survival never replaces true terminal won.
        """
        results, queue, job = {}, iter(tasks), [None] * self.n
        live, blinds, age = np.zeros(self.n, np.uint8), np.zeros(self.n, int), np.zeros(self.n, int)
        root_cash = np.zeros(self.n, np.float64)
        play_roots, survival = [None] * self.n, [None] * self.n
        act = np.empty(self.n, np.int32)
        picks = np.empty((self.n, exact.WIDTH), np.int32)
        while True:
            fresh, free = {}, np.flatnonzero(live == 0)
            for lane, task in zip(free, queue):
                fresh[int(lane)] = job[lane] = task
            if fresh:
                refused = self.redraw([(i, w) for i, _, w in fresh.values()], list(fresh))
                for lane in refused:
                    results[fresh.pop(lane)] = None
                if refused and not fresh and not live.any():
                    continue
                started = np.zeros(self.n, np.uint8)
                started[list(fresh)] = 1
            if fresh:
                # Same public decision in the new world, down to every model input.
                lanes = np.array(sorted(fresh))
                roots, keys = [fresh[k][0] for k in lanes], self.keys(lanes)
                if any(self.root_keys.get(i, key) != key for i, key in zip(roots, keys, strict=True)):
                    raise ValueError("a new world shows the player something else")
                full = self.audited(len(lanes)) | [i not in self.root_keys for i in roots]
                if full.any():
                    started[lanes[~full]] = 0
                    self.verify_packet(started, [i for i, f in zip(roots, full, strict=True) if f])
                    started[lanes] = 1
                self.root_keys.update(zip(roots, keys, strict=True))
                live[started == 1], blinds[started == 1], age[started == 1] = 1, 0, 0
                if self.short:
                    for lane in lanes:
                        obs = self.buf[0][lane]
                        root_cash[lane] = float(obs[12])
                        survival[lane] = None
                        play_roots[lane] = (int(obs[10]), int(obs[11]), int(obs[26])) if self.rows[job[lane][0]]["kind"] == "play" else None
            if not live.any():
                return results
            act.fill(-1)
            picks.fill(-1)
            going = live.copy()
            going[list(fresh)] = 0
            due = (going & (age >= self.horizon)).astype(np.uint8) if self.horizon else np.zeros_like(going)
            while due.any():
                try:
                    for lane, v in zip(*self.worth(model, dev, due), strict=True):
                        results[job[lane]] = [round(v, 4), 0, 0, 0]
                        live[lane] = going[lane] = 0
                    break
                except exact.UnsupportedPublicEvidence as e:
                    for lane in {i for i, _ in e.details}:
                        results[job[lane]] = None
                        live[lane] = going[lane] = due[lane] = 0
            while going.any():
                try:
                    on, *moves = self.decide(model, dev, going)
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for lane in {i for i, _ in e.details}:
                        results[job[lane]] = withheld_short(survival[lane]) if self.short else None
                        live[lane] = going[lane] = 0
                    continue
                act[on], picks[on] = moves
                break
            for lane, (_, (a, p), _) in fresh.items():
                act[lane], picks[lane] = a, exact.pad_macro(a, p)
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            age[on] += 1
            if info["illegal"][on].any():
                raise RuntimeError("illegal move while playing out")
            blinds[on] += info["blinds"][on]
            reached = np.zeros(self.n, bool)
            if self.short:
                for lane in on:
                    root = self.rows[job[lane][0]]
                    reached[lane] = milestone(root["kind"], root["ante"], int(info["ante"][lane]),
                                              int(blinds[lane]), bool(info["won"][lane]), bool(info["terminated"][lane]),
                                              int(self.buf[0][lane, :10].argmax()))
            bad = (info["truncated"] | info["unsupported_public_evidence"] | info["capacity_overflow"] | info["dead_end"]).astype(bool)
            if self.short:
                for lane in on:
                    root = self.rows[job[lane][0]]
                    if root["kind"] != "play" and int(info["ante"][lane]) > root["ante"] + 1 and not reached[lane]:
                        bad[lane] = True
                    elif root["kind"] == "play" and blinds[lane] and not reached[lane] and not info["terminated"][lane]:
                        # Never roll into a second blind when the first shop
                        # was not observed. RoundEval must still cash out.
                        bad[lane] |= blinds[lane] != 1 or int(self.buf[0][lane, :10].argmax()) != 2
                    survival[lane] = capture_survival(survival[lane], kind=root["kind"], clears=int(info["blinds"][lane]),
                                                      won=bool(info["won"][lane]), terminated=bool(info["terminated"][lane]),
                                                      reached=bool(reached[lane]), invalid=bool(bad[lane]),
                                                      approximate=bool(info["approximate_rng_order"][lane]), step=int(age[lane]))
            finished = bad | info["terminated"].astype(bool) | reached
            caps, endpoints = {}, {}
            ready = (reached & ~bad & ~info["terminated"].astype(bool)).astype(np.uint8)
            if ready.any():
                for lane in np.flatnonzero(ready):
                    endpoint = target_identity(self.buf[0][lane], int(info["ante"][lane]), self.round_ctx, play_root=play_roots[lane])
                    if endpoint is not None:
                        endpoints[lane] = endpoint
                # Public native preview at the same endpoint, not sampled future truth.
                while ready.any():
                    try:
                        self.computed.context(np.flatnonzero(ready))
                        break
                    except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                        ready[[i for i, _ in e.details]] = 0
                if ready.any():
                    self.core.computed(ready, *self.computed.base)
                for lane in np.flatnonzero(ready):
                    g = self.computed.base[0][lane]
                    if lane in endpoints and g[7] == 1 and np.isfinite(g[[8, 11]]).all():
                        caps[lane] = (float(g[11]), float(g[8]))
            for lane in on[finished[on]]:
                if not self.short and len(results) % 200 == 0:
                    print(f"  {len(results)}/{len(tasks)}", flush=True)
                if bad[lane]:
                    results[job[lane]] = withheld_short(survival[lane]) if self.short else None
                else:
                    row = [int(info["won"][lane]), int(info["ante"][lane]), 0 if self.horizon else int(blinds[lane]),
                           int(info["approximate_rng_order"][lane])]
                    if self.short:
                        cash = float(self.buf[0][lane, 12]) - root_cash[lane] if lane in endpoints else None
                        row += [int(reached[lane]), cash, *caps.get(lane, (None, None)), endpoints.get(lane), survival[lane], True]
                    results[job[lane]] = row
                live[lane] = 0


def one_sided(better, worse):
    """Chance of a lead this large in the predicted direction if both moves were equal."""
    n = better + worse
    return sum(math.comb(n, k) for k in range(better, n + 1)) / 2**n if n else 1.0


def compare(x, y, short=False):
    """Complete-case diagnostics only; never confuse proof and full endpoint."""
    both = [(a, b) for a, b in zip(x, y, strict=True) if endpoint_quality(a) is not None and endpoint_quality(b) is not None]
    row = dict(worlds=len(both), diagnostic_complete_case=True)
    measures = {name: [b[at] - a[at] for a, b in both] for name, at in (("win", 0), ("blinds", 2))}
    if short:
        measures["survival"] = [survival_proof(b)[0] - survival_proof(a)[0] for a, b in zip(x, y, strict=True)
                                if pair_quality(a, b, "survival") is not None]
    for name, d in measures.items():
        up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
        row[name] = dict(mean=round(float(np.mean(d)), 3) if d else None, better=up, worse=down, p=round(one_sided(up, down), 5))
    if short:
        cash = cash_differences(x, y, len(x))
        row["cash_delta_diagnostic"] = dict(worlds=len(cash), mean=round(float(np.mean(cash)), 3) if cash else None)
        for name, at in (("next_capacity", 6), ("boss_capacity", 7)):
            ds = [b[at] - a[at] for a, b in both if pair_quality(a, b, "capacity") == 0 and a[at] is not None and b[at] is not None]
            row[name] = dict(worlds=len(ds), mean=round(float(np.mean(ds)), 3) if ds else None)
    return row


def merit(outcomes, short=False):
    """Order in the race: wins, and blinds beaten where wins say nothing yet."""
    return outcome_rank(outcomes, short)


def race(arms, rounds, play, short=False):
    """{root: (reached, survivors)}; `play(tasks)` returns results, worlds are shared by all."""
    left, seen, dull = {i: list(v) for i, v in arms.items()}, collections.defaultdict(list), set()
    at = 0
    for r, worlds in enumerate(rounds):
        tasks = [(i, arm, at + w) for i, v in left.items() if i not in dull for w in range(worlds) for arm in v]
        done = play(tasks)
        for i, arm, w in tasks:
            seen[i, arm].append(done[i, arm, w])
        at += worlds
        for i, v in left.items():
            if i in dull:
                continue
            if r == 0 and len({json.dumps([x and (x[:3] if not short else x) for x in seen[i, arm]]) for arm in v}) == 1:
                dull.add(i)  # every move ends the same: nothing to teach here
                continue
            keep = 2 if r == len(rounds) - 1 else max(3, math.ceil(len(v) / 3))
            # All surviving alternatives retain the incumbent on exactly the
            # same adaptive screening bank, including when its merit is low.
            if short:
                left[i] = scout_keep(v, {arm: seen[i, arm] for arm in v}, keep)
            else:
                own = v[0]
                ranked = sorted(v[1:], key=lambda arm: merit(seen[i, arm], False), reverse=True)
                left[i] = [own, *ranked[:keep - 1]]
    return left, seen, dull


def race_nomination(own, rival, short):
    """Provisional nomination evidence, never the independent confirmation verdict."""
    if len(own) != len(rival) or not own:
        raise ValueError("nomination requires a matched incumbent screening bank")
    if short:
        paired = scout_summary(own, rival)
        reason = ("economic_scout" if paired["economic"] else "paired_survival" if paired["complete"] and (paired["survival"] or 0) > 0
                  else "paired_screening" if paired["complete"] else "incomplete_screening")
        return dict(reason=reason, paired=paired)
    # Terminal race merit ranks survivors, but its marginal score (including
    # blinds beaten) is not paired confirmation or a terminal gain estimate.
    a, b = merit(own, False), merit(rival, False)
    return dict(reason="terminal_merit_screening", paired=strata(own, rival, len(own)),
                marginal_merit=dict(own=a, rival=b))


def judge(model, dev, roots, args, receipt):
    """One line per decision: every tested move with its outcomes, and the winner's result in fresh worlds."""
    native = Labeller(roots, args.slots, receipt=receipt, model_path=args.model, threads=args.threads, world_base=args.world_base, stride=args.stride)
    native.short, native.horizon, native.encoder = args.short, args.horizon, args.encoder

    def play(tasks):
        """Worlds are numbered per decision; the same number is the same world for every move."""
        seed = lambda i, w: world_seed(args.world_base, args.stride, roots[i]["world_group"], REJOIN_WORLDS + w)  # noqa: E731
        done = native.play_out(model, dev, [(i, arm, seed(i, w)) for i, arm, w in tasks])
        return {(i, arm, w): done[i, arm, seed(i, w)] for i, arm, w in tasks}

    try:
        arms = native.arms(model, dev, args.versions)
        ready = {i: v for i, v in arms.items() if not isinstance(v, str)}
        left, seen, dull = race(ready, args.rounds, play, args.short)
        # The race's best other than the model's move, against the model's move, in
        # worlds numbered after all the race used.
        rival = {i: next(arm for arm in v if arm != ready[i][0]) for i, v in left.items() if i not in dull}
        first = sum(args.rounds)
        # Confirmation is a fixed bank disjoint from all adaptive race worlds.
        tasks = [(i, arm, first + w) for i in rival for w in range(args.confirm)
                 for arm in (ready[i][0], rival[i])]
        done = play(tasks)
        check = tasks[:: max(1, len(tasks) // 24)][::-1]
        again = play(check)
        # Rounding differs with the company a position has in its batch, so a rare near tie may fall the other way.
        if sum(again[t] != done[t] for t in check) > len(check) // 8:
            raise ValueError("playing the same tasks again gave other results")
    finally:
        native.close()
    for i, root in enumerate(roots):
        own = root["action"], tuple(root["picks"])
        finish_mechanic_audit(root["mechanic_audit"], native.mechanic_candidates[i], own, seen, i, rival.get(i))
        if i not in rival:
            yield dict(root=root, skipped=arms[i] if isinstance(arms[i], str) else "every move ends the same")
            continue
        own, arm = ready[i][0], rival[i]
        a, b = ([done[i, x, first + w] for w in range(args.confirm)] for x in (own, arm))
        nomination = race_nomination(seen[i, own], seen[i, arm], args.short)
        objectives = ("survival", "capacity") if args.short else ("terminal",)
        confirmed = {objective: estimate(a, b, objective, args.confirm) for objective in objectives}
        yield dict(root=root, race=[[x, seen[i, x]] for x in ready[i]], screened_rival=arm,
                   race_nomination=nomination, confirmation=confirmation_receipt(a, b, args.confirm, REJOIN_WORLDS + first, args.short),
                   confirmed=confirmed, result=compare(a, b, args.short), outcomes=dict(own=a, rival=b))



def line(r):
    q = r["root"]
    if "skipped" in r:
        return f"{q['deck']} ante {q['ante']} {q['kind']}: {r['skipped']}"
    metric = "survival" if "survival" in r["confirmed"] else "terminal"
    verdict = r["confirmed"][metric]
    text = lambda arm: f"{NAMES[arm[0]]}{list(arm[1]) or ''}"  # noqa: E731
    return (f"{q['deck']} ante {q['ante']} {q['kind']}, {len(r['race'])} screened: {text(r['screened_rival'])}"
            f" vs own, nominated={r['race_nomination']['reason']}, {metric} direction={verdict['direction']} gain={verdict['mean']}, "
            f"confirmation={r['confirmation']}")



def saved(path):
    """The rows of an output file, without a last line that a stopped run left unfinished."""
    with path.open() as f:
        next(f, None)
        yield from (json.loads(row) for row in f if row.endswith("\n"))


ATTEMPT_RECEIPT_FIELDS = (
    "native", "actor_receipt", "model", "stake", "candidate_model", "continuation_model", "short", "short_schema",
    "horizon", "confirmation_schema", "proposal_schema", "mechanic_schema", "scout_schema", "source_schema", "source_qualification",
)


def sampling_scope(decks=None, antes=None):
    """Canonical public source scope; absent ante bounds mean all real antes."""
    decks = list(DECKS) if decks is None else list(decks)
    if not decks or len(decks) != len(set(decks)) or not set(decks) <= set(DECKS):
        raise ValueError("sampling decks must be distinct native deck keys")
    if antes is not None:
        antes = list(antes)
        if len(antes) != 2 or not all(type(a) is int for a in antes) or not 0 <= antes[0] <= antes[1] <= 8:
            raise ValueError("ante bounds must be inclusive and between 0 and 8")
    return dict(decks=[d for d in DECKS if d in decks], antes=antes)


def header_scope(head):
    # Pre-scope outputs were unfiltered by deck or ante. Keep their default
    # resume contract, not an implicit authorization to narrow their scope.
    raw = head.get("sampling_scope", sampling_scope())
    result = sampling_scope(raw["decks"], raw["antes"])
    if result != raw:
        raise ValueError("noncanonical sampling scope receipt")
    return result


def scope_matches(root, scope):
    bounds = scope["antes"]
    return root["deck"] in scope["decks"] and (bounds is None or bounds[0] <= root["ante"] <= bounds[1])


def check_resume_header(previous, current):
    """Require the same scope/settings, accepting only legacy default scope."""
    a, b = dict(previous, sampling_scope=header_scope(previous)), dict(current, sampling_scope=header_scope(current))
    if a != b:
        raise ValueError("output source, sampling scope or diagnostic receipt differs")


def attempt_key(root):
    """The same public root is identified by its canonical source lineage and fingerprint."""
    lineage = root["script"].split()[1]
    if lineage != root["lineage"]:
        raise ValueError("attempt lineage does not match script")
    return lineage, tuple(root["fingerprint"])


def check_attempt_header(previous, current):
    """Only a same actor/native/objective/selection contract may suppress roots."""
    if any(k not in previous or previous[k] != current[k] for k in ATTEMPT_RECEIPT_FIELDS):
        raise ValueError("skip labels use a different model/native/objective/schema receipt")


def check_attempt_world(head, ledger, owner):
    """Prior diagnostic worlds must have a real, independent reservation."""
    bank = head["world"]
    base, stride, groups = bank["base"], bank["stride"], bank["groups"]
    expected = head["rejoin"] + sum(head["rounds"]) + head["confirm"]
    end = world_seed(base, stride, len(groups), 0)
    reserved = ledger["runs"].get(str(base))
    if (stride != expected or head["confirm"] < 8 or head["rejoin"] != REJOIN_WORLDS
            or not head["rounds"] or any(r <= 0 for r in head["rounds"]) or bank["end"] != end or bank["owner"] != owner
            or groups != sorted(set(groups)) or reserved is None or reserved["owner"] != owner
            or reserved["seed_range"] != [base, end] or reserved["bank_seeds"]):
        raise ValueError("skip labels have no matching diagnostic world reservation")
    return {lineage: i for i, lineage in enumerate(groups)}


def prior_attempts(rows, previous, current_sources, group_index, current_scope=None):
    """Return attempts, not training coverage; ignore roots outside current source receipts."""
    by_sha = {source["sha"]: source for source in current_sources.values()}
    declared = {source["sha"]: source for source in previous["sources"]}
    attempts, stats = {}, collections.Counter()
    previous_scope = header_scope(previous)
    for row in rows:
        root = row["root"]
        source = by_sha.get(root["source_sha"])
        if source is None:
            stats["ignored_other_source"] += 1
            continue
        if not scope_matches(root, previous_scope):
            raise ValueError("prior attempt outside its declared sampling scope")
        if current_scope is not None and not scope_matches(root, current_scope):
            stats["ignored_outside_scope"] += 1
            continue
        expected = {k: source[k] for k in ("path", "sha", "header")}
        if (declared.get(root["source_sha"]) != expected or row.get("native") != previous["native"]
                or check_source(root, source, source["groups"]) != {k: root[k] for k in ("source_sha", "lineage")}
                or root["lineage"] not in source["selected"] or group_index.get(root["lineage"]) != root["world_group"]
                or not root.get("replayed_packet") or "mechanic_audit" not in root
                or "source_action" not in root or "source_picks" not in root):
            raise ValueError("skip root does not match its current source receipt")
        key = attempt_key(root)
        status = "skipped"
        if "result" in row:
            if "race_nomination" not in row:
                raise ValueError("skip labels lack paired nomination receipt")
            own, rival = row["outcomes"]["own"], row["outcomes"]["rival"]
            n = previous["confirm"]
            if row["confirmation"] != confirmation_receipt(own, rival, n, previous["rejoin"] + sum(previous["rounds"]), bool(previous["short"])):
                raise ValueError("skip paired confirmation receipt differs")
            objectives = ("survival", "capacity") if previous["short"] else ("terminal",)
            qualified = {objective: estimate(own, rival, objective, n) for objective in objectives}
            if row["confirmed"] != qualified:
                raise ValueError("skip confirmation estimate differs")
            status = "qualified" if any(v["direction"] != "abstain" for v in qualified.values()) else "abstained"
        elif not isinstance(row.get("skipped"), str):
            raise ValueError("prior attempt has neither a result nor a skipped disposition")
        if key in attempts:
            raise ValueError("duplicate root in prior label file")
        attempts[key] = status
        stats[status] += 1
    return attempts, stats


def fresh_quota(roots, done, part, total, existing):
    """Shard the unchanged source order, dedup/skip, THEN take remaining quota."""
    def fresh():
        for root in itertools.islice(roots, part[0], None, part[1]):
            key = attempt_key(root)
            if key not in done:
                done.add(key)
                yield root

    remaining = None if total is None else max(0, total - existing)
    return itertools.islice(fresh(), remaining)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, nargs="+", required=True, help="label puzzle banks together, least covered items first")
    p.add_argument("--roots", type=int, help="stop after this many decisions instead of going on to the last")
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th decision, from the K-th")
    p.add_argument("--short", action="store_true", help="judge same public milestone; record separate terminal win and auxiliary quantities")
    p.add_argument("--horizon", type=int, default=0, help="judge by the model's own value of the position after so many decisions")
    p.add_argument("--kinds", nargs="+", choices=PHASES, default=list(PHASES), help="label only these kinds of decisions")
    p.add_argument("--decks", nargs="+", choices=DECKS, help="only these native deck keys; default all decks")
    p.add_argument("--antes", type=int, nargs=2, metavar=("LOW", "HIGH"), help="inclusive native ante bounds (0–8); default all")
    p.add_argument("--versions", type=int, default=5, help="versions per action where cards are chosen")
    p.add_argument("--rounds", type=int, nargs="+", default=(4, 8, 16))
    p.add_argument("--confirm", type=int, default=96)
    p.add_argument("--world-base", type=int, required=True, help="fresh reserved bank of redraw worlds")
    p.add_argument("--slots", type=int, default=192)
    p.add_argument("--cpu", choices=("f32", "bf16", "i8"), help="use no graphics card, and OpenVINO in this precision")
    p.add_argument("--threads", type=int, default=8, help="for the engine; with --cpu 1 is best, with a process per core")
    p.add_argument("--batch", type=int, default=12, help="decisions played at the same time, saved together")
    p.add_argument("--model", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--skip", type=Path, nargs="+", default=[], help="files of lines whose decisions need no labelling again")
    p.add_argument("--out", type=Path, required=True, help="a file of lines; labelling goes on where it ended")
    args = p.parse_args()
    try:
        scope = sampling_scope(args.decks, args.antes)
    except ValueError as e:
        p.error(str(e))
    if args.roots is not None and args.roots < 0 or not 0 <= args.part[0] < args.part[1]:
        p.error("roots must be nonnegative and part must be a valid K/N shard")
    if any(x <= 0 for x in args.rounds):
        p.error("confirmed labels require reserved source banks and positive screening rounds")
    if args.horizon:
        p.error("approximate model-value horizon is not a confirmed objective")
    if args.confirm < 8:
        p.error("confirmation bank must contain at least eight independent worlds")
    if args.roots == 0:
        print("zero root quota; no labels or worlds allocated", flush=True)
        return
    torch.set_num_threads(min(2, args.threads))
    dev, t0 = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu", time.monotonic()
    native_sha = exact.native_binary_sha(antezero_sim)
    receipt = exact.native_receipt_fields(native_sha)
    probe = BalatroVecEnv(1, threads=1, **research_options())
    model = exact.load_successor(args.model, probe.groups, antezero_sim, receipt, dev)[0].eval()
    probe.close()
    args.encoder = HalfPrecision if dev == "cuda" else computed.WithTokens
    if args.cpu:
        from cpu_encoder import encoder

        args.encoder = encoder(model, args.cpu, args.threads)
    from puzzle_bank import in_turns, qualified_sources
    from seed_ledger import load, portable_path, reserve

    head = dict(native=native_sha, model=sha(args.model), stake=8, actor_receipt=receipt)
    sources, groups = qualified_sources(args.bank, head)
    args.stride = REJOIN_WORLDS + sum(args.rounds) + args.confirm
    end = world_seed(args.world_base, args.stride, len(groups), 0)
    owner = "label-diagnostic:" + portable_path(args.out)
    world = dict(base=args.world_base, end=end, stride=args.stride, groups=groups, owner=owner)
    group_index = {lineage: i for i, lineage in enumerate(groups)}
    roots = (dict(q, world_group=group_index[q["lineage"]]) for q in in_turns(
        args.bank, {k: head[k] for k in ("native", "stake")}, args.kinds, sources,
        predicate=lambda q: scope_matches(q, scope)))
    head |= dict(short=args.short and SHORT, short_schema=SHORT_VERSION if args.short else None,
                 confirmation_schema=CONFIRMATION, proposal_schema=PROPOSAL_SCHEMA, mechanic_schema=MECHANIC_SCHEMA, scout_schema=SCOUT_SCHEMA, source_schema=SOURCE_SCHEMA, source_qualification="current-native-actor-replay-v1",
                 candidate_model=head["model"], continuation_model=head["model"], horizon=args.horizon,
                 kinds=args.kinds, sampling_scope=scope, versions=args.versions, rounds=list(args.rounds), rejoin=REJOIN_WORLDS, confirm=args.confirm,
                 sources=[{k: source[k] for k in ("path", "sha", "header")} for source in sources.values()],
                 world=world)
    # Reserve all redraws before generating labels, including screening worlds.
    # This bank cannot later be used as fresh training or evaluation seeds.
    ledger = load()
    previous_run = ledger["runs"].get(str(args.world_base))
    if args.out.exists() and args.out.stat().st_size:
        with args.out.open() as f:
            check = json.loads(next(f))
        check_resume_header(check, head)
    # Prior attempts are accepted only from matching contracts and currently
    # qualified source archives; incomplete/unsupported attempts are not lessons.
    done, stats, confirmed = set(), collections.Counter(), collections.Counter()
    for path in args.skip:
        if path.resolve() == args.out.resolve():
            continue  # current output handled as immutable resume below
        with path.open() as f:
            prior = json.loads(next(f))
        check_attempt_header(prior, head)
        prior_groups = check_attempt_world(prior, ledger, "label-diagnostic:" + portable_path(path))
        attempts, report = prior_attempts(saved(path), prior, sources, prior_groups, scope)
        stats.update(report)
        done.update(attempts)
    existing_keys = set()
    count = judged = 0

    def record(r):
        nonlocal count, judged
        count += 1
        key = attempt_key(r["root"])
        if key in existing_keys:
            raise ValueError("duplicate root in output")
        existing_keys.add(key)
        done.add(key)
        if "result" in r:
            judged += 1
            confirmed.update(f"{name}:{v['direction']}" for name, v in r["confirmed"].items())

    truncate_to = None
    if args.out.exists() and b"\n" in (output_text := args.out.read_bytes()):
        previous = json.loads(output_text[: output_text.index(b"\n")])
        check_resume_header(previous, head)
        resume_groups = check_attempt_world(head, ledger, owner)
        resumed, _ = prior_attempts(saved(args.out), previous, sources, resume_groups, scope)
        if sum(1 for _ in saved(args.out)) != len(resumed):
            raise ValueError("output contains roots outside its declared source receipt")
        for row in saved(args.out):
            record(row)
        truncate_to = output_text.rindex(b"\n") + 1
    if args.roots is not None and count >= args.roots:
        print(f"{count} existing decisions satisfy total quota {args.roots}; no new labels", flush=True)
        return
    if previous_run is None:
        reserve(args.world_base, end, {}, owner)
    elif previous_run["owner"] != owner or previous_run["seed_range"] != [args.world_base, end] or previous_run["bank_seeds"]:
        raise ValueError("diagnostic redraw range belongs to another run")
    if truncate_to is not None:
        with args.out.open("r+b") as f:
            f.truncate(truncate_to)
    elif args.out.exists():
        args.out.unlink()
    print(f"prior attempts: {len(done)} unique incl. {count} resumed; skip dispositions={dict(stats)}", flush=True)
    todo = fresh_quota(roots, done, args.part, args.roots, count)
    with args.out.open("a") as f:
        if not f.tell():
            f.write(json.dumps(head) + "\n")
        while batch := list(itertools.islice(todo, args.batch)):
            for r in judge(model, dev, batch, args, receipt):
                record(r)
                f.write(json.dumps(dict(r, native=native_sha)) + "\n")
                print(line(r), flush=True)
            f.flush()
            print(f"-- {count} decisions, {judged} judged, {time.monotonic() - t0:.0f}s; exact confirmations: "
                  + ", ".join(f"{name} {number}" for name, number in sorted(confirmed.items())), flush=True)



if __name__ == "__main__":
    main()
