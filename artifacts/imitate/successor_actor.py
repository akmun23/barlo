"""Dormant successor: one explicit public packet and ordered macro distribution.

No existing actor, checkpoint, rollout or journal selects this contract. The
future native wheel must independently qualify the stated action/selector ABI.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from antezero_agent.models import hand_select as hs
from antezero_agent.models.policy import _hand_tables
from computed import (
    COLS,
    FOOL,
    GLOB,
    PLAYS,
    ROWS,
    Computed,
    forward,
    is_kind,
)
from order_proposal_features import (
    ORDER_FEATURES,
    ORDER_PROPOSALS,
    OrderProposalResidual,
)
from puzzle_rollout_compute import action_logp
from successor_prefix import KIND as PREFIX_KIND
from successor_prefix import OrderedPrefix
from torch import nn
from torch.nn import functional as F

VERSION = "research-ordered-public-resource-v7"
DECK_ENCODING = "public-modified-copy-tokens-v1"
LIMITS = (5, 20, 24)
WIDTH = max(LIMITS)
N_ACTIONS, N_SELECTORS = 153, 33
PROPOSALS = 2 * ORDER_PROPOSALS
ZONE_LIMITS = (
    ("hand", 24), ("joker", 20), ("consumable", 10), ("shop", 8),
    ("voucher", 4), ("booster", 4), ("pack", 8), ("unseen_pool", 120), ("held_tag", 12),
)


class UnsupportedPublicEvidence(ValueError):
    """Native public posterior unavailable; preserve failure reason, never a loss."""
    def __init__(self, details, contexts):
        self.details = tuple(details)
        self.contexts = contexts  # exact witnessed public rows, for the qualification ledger
        super().__init__("unsupported clean public evidence: " + ", ".join(
            f"lane {i} {reason}" for i, reason in self.details))


class CapacityOverflow(ValueError):
    """Unsupported actor representation, NEVER a loss or terminal training target."""
    def __init__(self, details):
        self.details = tuple(details)
        super().__init__("public representation overflow: " + ", ".join(
            f"lane {i} {zone}={n} > {limit}" for i, zone, n, limit in self.details))


def validate_zone_counts(counts, n, lanes=None):
    counts = np.asarray(counts)
    if counts.shape != (n, len(ZONE_LIMITS)) or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any():
        raise ValueError("invalid native actor zone occupancy")
    ids = list(range(n)) if lanes is None else list(lanes)
    if len(ids) != n:
        raise ValueError("actor zone lane count mismatch")
    overflow = [(ids[i], ZONE_LIMITS[j][0], int(counts[i,j]), ZONE_LIMITS[j][1])
                for i,j in zip(*np.nonzero(counts > [w for _,w in ZONE_LIMITS]), strict=True)]
    if overflow:
        raise CapacityOverflow(overflow)
    return counts.astype(np.int32, copy=False)


def exact_options(options):
    """No proposal-based action pruning in the exact successor environment."""
    if options.get("reorder_mask", False) is not False:
        raise ValueError("successor reorder_mask must be False")
    if options.get("obs_hide_face_down", True) is not True:
        raise ValueError("public successor requires obs_hide_face_down=True")
    return dict(options, reorder_mask=False, obs_hide_face_down=True)


def require_public_core(core):
    cfg = tuple(core.actor_public_config())
    if cfg != (True, False) or any(type(x) is not bool for x in cfg):
        raise ValueError("native actor is not exact public (hide_face_down=True, reorder_mask=False)")


# Ordered exact schema, never infer a contract from width alone. The availability
# segment separately distinguishes visible tags, trusted remembered history,
# and publicly seen discards; copy/Joker memory carry their native validity.
CONTEXT_LAYOUT = (
    ("tags", "tag-context-v1", 96),
    ("run_history", "public-history-v1", 48),
    ("seen_discard", "public-discard-v1", 53),
    ("source_availability", "tags-history-discard-v1", 3),
    ("copy_history", "public-copy-v1", 50),
    ("joker_memory", "public-acorn-memory-v1", 151),
    ("hidden_slot_marks", "public-hidden-slot-marks-v1", 1+32*8),
    ("resource_context", "public-resource-v1", 15),
)
CONTEXT_SIZE = sum(width for _, _, width in CONTEXT_LAYOUT)
HIDDEN_SLOTS, HIDDEN_FIELDS = 32, 8
RELATION_ENCODING = "first-shown-slot-representative-v1"


def context_schema():
    at, out = 0, []
    for name, version, width in CONTEXT_LAYOUT:
        out.append(dict(name=name, version=version, start=at, stop=at+width))
        at += width
    return out


def context_view(data, name):
    segment = next(x for x in context_schema() if x["name"] == name)
    return data[:, segment["start"]:segment["stop"]]


def public_contexts(core, lanes):
    """Fetch each exact native segment once, independently mask unavailable history."""
    lanes = list(map(int, lanes))
    n = len(lanes)
    known = np.asarray(core.public_history_complete(lanes))
    if known.shape != (n,) or known.dtype != np.bool_:
        raise ValueError("invalid native history availability")

    def native(method, ids, name):
        width = next(w for k, _, w in CONTEXT_LAYOUT if k == name)
        x = np.asarray(getattr(core, method)(ids), np.float32)
        if x.shape != (len(ids), width) or not np.isfinite(x).all():
            raise ValueError(f"invalid successor {name} context")
        return x

    tags = native("tag_contexts", lanes, "tags")
    history = np.zeros((n, 48), np.float32)
    if known.any():
        ids = np.flatnonzero(known)
        history[ids] = native("public_history_contexts_v1", [lanes[i] for i in ids], "run_history")
    discard = native("public_discard_contexts_v1", lanes, "seen_discard")
    availability = np.column_stack([np.ones(n), known, np.ones(n)]).astype(np.float32)
    copy = native("public_copy_contexts_v1", lanes, "copy_history")
    memory = native("public_joker_memories", lanes, "joker_memory")
    hidden = native("public_hidden_slot_contexts_v1", lanes, "hidden_slot_marks")
    resource = native("public_resource_contexts_v1", lanes, "resource_context")
    return np.concatenate([tags, history, discard, availability, copy, memory, hidden, resource], 1)


def hidden_slot_view(data):
    segment = context_view(data, "hidden_slot_marks")
    return segment[:, 0], segment[:, 1:].reshape(-1,HIDDEN_SLOTS,HIDDEN_FIELDS)


def validate_hidden_context(data, counts):
    availability, marks = hidden_slot_view(data)
    known, enh, edition, seal, suit, ranks, face, relation = marks.transpose(2,0,1)
    shown = np.arange(HIDDEN_SLOTS)[None] < counts[:, :1]
    if (not np.isin(availability,[0,1]).all() or not np.isin(known,[0,1]).all()
            or not np.isin(face,[0,1]).all() or (marks != np.floor(marks)).any()
            or (marks[known == 0] != 0).any() or (marks[~shown] != 0).any()
            or ((enh < 0)|(enh > 9)|(edition < 0)|(edition > 5)|(seal < 0)|(seal > 5)
                |(suit < 0)|(suit > 4)|(ranks < 0)|(ranks >= 1 << 13)|(relation < -1)|(relation > 65535)).any()
            # Native Stone enhancement index+1 == 7: original rank/suit unavailable.
            or ((enh == 7) & ((suit != 0) | (ranks != 0))).any()
            or (relation[availability == 1] == -1).any()):
        raise ValueError("invalid native hidden-slot context")


def require_clean_context(data, lanes=None):
    """Explicit unsupported root disposition, not a silently masked training example."""
    ids = list(range(len(data))) if lanes is None else list(lanes)
    if len(ids) != len(data):
        raise ValueError("public evidence lane mismatch")
    available = context_view(data,"source_availability")
    memory = context_view(data,"joker_memory")
    hidden, _ = hidden_slot_view(data)
    reasons = [(ids[i], reason) for flag,reason in (
        (available[:,0], "tags-unavailable"), (available[:,1], "run-history-unknown"),
        (available[:,2], "seen-discard-unavailable"), (memory[:,0], "joker-memory-unavailable"),
        (hidden, "hidden-slot-posterior-unsupported")) for i in np.flatnonzero(flag != 1)]
    if reasons:
        affected = {i for i, _ in reasons}
        raise UnsupportedPublicEvidence(reasons,{i: row.copy() for i,row in zip(ids,data,strict=True) if i in affected})


def encoder_context(data):
    """Keep raw native bytes for replay; replace arbitrary relation IDs semantically.

    Every positive shared relation gets its first shown-slot index +1. Relation
    equality is preserved and renumbering native groups has exactly no effect on
    actor inputs. Zero means no relation; unsupported -1 cannot enter clean fit.
    """
    out = data.copy()
    _, marks = hidden_slot_view(out)
    for row in marks:
        groups = {}
        for slot, rel in enumerate(row[:,7]):
            if rel > 0:
                row[slot,7] = groups.setdefault(int(rel), slot+1) / HIDDEN_SLOTS
    return out


def validate_context(data, counts):
    tag = context_view(data, "tags")
    history = context_view(data, "run_history")
    discard = context_view(data, "seen_discard")
    available = context_view(data, "source_availability")
    copy = context_view(data, "copy_history")
    memory = context_view(data, "joker_memory")
    ta, ha, da = available.T
    prob, known = copy[:, :WIDTH], copy[:, WIDTH:2*WIDTH]
    shown = np.arange(WIDTH)[None] < counts[:, :1]
    if (not np.isin(available, [0, 1]).all()
            or (tag[ta == 0] != 0).any() or (history[ha == 0] != 0).any() or (discard[da == 0] != 0).any()
            or (discard < 0).any() or (discard != np.floor(discard)).any()
            or not np.isin(known, [0, 1]).all() or ((prob < 0) | (prob > 1)).any()
            # A visible but untracked copy has public prior .5 with validity0.
            # Hidden/unshown slot has 0/0, never its actual history bit.
            or not np.isin(prob[known == 0], [0, .5]).all()
            or (prob[~shown] != 0).any() or (known[~shown] != 0).any()
            or (copy[:, -2] < 0).any() or ((copy[:, -1] < 0) | (copy[:, -1] > 1)).any()
            or not np.isin(memory[:, 0], [0, 1]).all() or (memory[:, 1:] < 0).any()
            or (memory[memory[:, 0] == 0, 1:] != 0).any()
            or (memory[:, 1:].sum(1) > counts[:, 1] + 1e-4).any()):
        raise ValueError("invalid masked public context")
    validate_hidden_context(data,counts)
    validate_resource_context(context_view(data,"resource_context"))

def validate_resource_context(resource):
    if (resource.ndim!=2 or resource.shape[1]!=15 or not np.isfinite(resource).all()
            or (resource[:,:3]!=np.floor(resource[:,:3])).any() or (resource[:,2]<=0).any()
            or (resource[:,3:6]<0).any() or (resource[:,7:]<0).any()
            or not np.all(np.isclose(resource[:,7:12].sum(1),1.,atol=1e-6,rtol=0.))
            or (resource[:,14]!=np.floor(resource[:,14])).any()):
        raise ValueError("invalid public resource context")


def fool_center_map():
    from antezero_agent.env import IDS
    tarot="fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune strength hanged_man death temperance devil tower star moon sun judgement world".split()
    planets="mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris".split()
    return [(0,0)]+[(base+i,IDS["center"]["c_"+name]+1) for base,names in ((1,tarot),(31,planets)) for i,name in enumerate(names)]


def public_fool_center(packet,row):
    """Existing compact Fool memory; unknown raw history is not evidence."""
    if context_view(packet.history,"source_availability")[row,1]!=1:
        return None
    value=packet.glob[row,FOOL]
    mapping=dict(fool_center_map())
    if not np.isfinite(value) or value!=int(value) or int(value) not in mapping:
        raise ValueError("invalid compact public Fool identity")
    return mapping[int(value)] or None


def actor_code_sha():
    from antezero_agent.models import policy
    here=Path(__file__).parent
    paths=(Path(__file__),here/"successor_prefix.py",Path(policy.__file__))
    return hashlib.sha256(json.dumps([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],separators=(",",":")).encode()).hexdigest()


JOKER_ACTION, HAND_ACTION = 140, 152
JOKER_SELECTOR, HAND_SELECTOR = 20, 32
SEL_ACTIONS = (0, 1, *range(71, 81), *range(32, 40), 140, *range(141, 152), 152)

# Independently pinned from native action_ids.rs and HandType::ALL, not
# from installed Python ACTIONS, caller metadata, or a checkpoint's own list.
NATIVE_HAND_NAMES = (
    "Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
    "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card",
)


def _ids(prefix, n):
    return tuple(f"{prefix}_{i}" for i in range(n))


CANONICAL_ACTIONS = (
    ("PLAY", "DISCARD", "SELECT_BLIND", "SKIP_BLIND", "REROLL_BOSS", "CASH_OUT", "END_SHOP", "REROLL")
    + _ids("BUY", 8) + _ids("BUY_USE", 8) + _ids("REDEEM", 4) + _ids("OPEN", 4) + _ids("PICK", 8)
    + ("SKIP_PACK",) + _ids("SELL_JOKER", 20) + _ids("SELL_CONS", 10) + _ids("USE_CONS", 10)
    + _ids("JOKER_RIGHT", 19) + _ids("JOKER_FRONT", 20) + _ids("JOKER_BACK", 20)
    + ("REORDER_JOKERS",) + tuple("PLAY_" + h.upper().replace(" ", "_") for h in NATIVE_HAND_NAMES[:-1])
    + ("REORDER_HAND",)
)
CANONICAL_SELECTORS = tuple(CANONICAL_ACTIONS[i] for i in SEL_ACTIONS)
NATIVE_SELECTOR_MAP = tuple((a, SEL_ACTIONS.index(a) if a in SEL_ACTIONS else -1) for a in range(N_ACTIONS))
ACTION_TABLE_SHA = "3e2cbbab85cb8ffbcb58625715da3db9f69498dbe96fe58d7221925c279e8601"
if hashlib.sha256(json.dumps([CANONICAL_ACTIONS,CANONICAL_SELECTORS],separators=(",",":")).encode()).hexdigest() != ACTION_TABLE_SHA:
    raise RuntimeError("pinned successor action table changed without ABI qualification")


def validate_model_mapping(model):
    """Check actual action→selector/token-head dispatch, not names only."""
    if tuple(model.actions) != CANONICAL_ACTIONS or tuple(model.sel_verbs) != CANONICAL_SELECTORS:
        raise ValueError("model action names differ from pinned native table")
    if getattr(model,"public_deck_encoding",None)!=DECK_ENCODING:
        raise ValueError("model public deck encoding differs")
    selectors = torch.full((N_ACTIONS,),-1,dtype=torch.long)
    selectors[list(SEL_ACTIONS)] = torch.arange(N_SELECTORS)
    actual_selectors = model.sel_vmap.detach().cpu()
    if actual_selectors.dtype != selectors.dtype or not torch.equal(actual_selectors,selectors):
        raise ValueError("model selector dispatch differs from pinned native table")
    # Actual Policy route: each indexed native card verb uses its own token
    # head and slot; the unindexed verbs use distinct global readout rows.
    groups = (
        ("BUY_USE_", "shop"), ("BUY_", "shop"), ("REDEEM_", "vouchers"), ("OPEN_", "boosters"),
        ("PICK_", "pack"), ("SELL_JOKER_", "jokers"), ("SELL_CONS_", "consumables"),
        ("USE_CONS_", "consumables"), ("JOKER_RIGHT_", "jokers"), ("JOKER_FRONT_", "jokers"), ("JOKER_BACK_", "jokers"),
    )
    verbs, slots, tokens, global_slot = [], [], [], 0
    for name in CANONICAL_ACTIONS:
        for i,(prefix,group) in enumerate(groups):
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                slot = int(name[len(prefix):])
                verbs.append(i)
                slots.append(slot)
                tokens.append(model.tok_off[group]+slot)
                break
        else:
            verbs.append(-1)
            slots.append(global_slot)
            tokens.append(0)
            global_slot += 1
    target = [12 if v == 0 else v-21 if 21 <= v < 32 else -1 for v in range(N_SELECTORS)]
    selector_tokens = [
        model.tok_off["consumables"] + v-2 if 2 <= v < 12 else
        model.tok_off["pack"] + v-12 if 12 <= v < 20 else 0
        for v in range(N_SELECTORS)
    ]
    hand_features = [t >= 0 or v == 1 for v,t in enumerate(target)]
    jmove = [81 <= a < 140 for a in range(N_ACTIONS)]
    for key,expected in (("verb",verbs),("aslot",slots),("atok",tokens),
                         ("sel_ht",target),("sel_vtok",selector_tokens),("sel_he",hand_features),
                         ("jmove_mask",jmove)):
        actual, expected = getattr(model,key).detach().cpu(), torch.tensor(expected)
        if actual.dtype != expected.dtype or not torch.equal(actual,expected):
            raise ValueError(f"model {key} dispatch differs from pinned native table")



@dataclass(frozen=True)
class Packet:
    glob: np.ndarray
    items: np.ndarray
    plays: np.ndarray
    values: np.ndarray
    history: np.ndarray
    order_picks: np.ndarray
    order_features: np.ndarray
    order_valid: np.ndarray
    order_selector: np.ndarray
    order_masks: np.ndarray
    zone_counts: np.ndarray

    def arrays(self):
        return tuple(self.__dict__.values())

    def validate(self):
        counts = validate_zone_counts(self.zone_counts, len(self.glob))
        n = len(counts)
        shape = (n, PROPOSALS)
        schema = (
            ((n, GLOB), np.float32), ((n, ROWS, COLS), np.float32),
            ((n, PLAYS), np.int32), ((n, PLAYS, 2), np.float32),
            ((n, CONTEXT_SIZE), np.float32), ((*shape, WIDTH), np.int32),
            ((*shape, ORDER_FEATURES), np.float32), (shape, np.bool_), (shape, np.int32), (shape, np.int32),
            ((n, len(ZONE_LIMITS)), np.int32),
        )
        for a, (s, dtype) in zip(self.arrays(), schema, strict=True):
            if a.shape != s or a.dtype != dtype or not np.isfinite(a).all():
                raise ValueError("invalid successor packet")
        validate_context(self.history, counts)
        require_clean_context(self.history)
        for r in range(n):
            public_fool_center(self,r)
        for r, col in zip(*np.nonzero(self.order_valid), strict=True):
            sel = self.order_selector[r, col]
            if sel not in (JOKER_SELECTOR, HAND_SELECTOR):
                raise ValueError("unknown order proposal selector")
            size = counts[r, int(sel == JOKER_SELECTOR)]
            picks = self.order_picks[r, col]
            public = [int(m) for m in self.plays[r] if m > 0][:2]
            if self.order_masks[r, col] not in public:
                raise ValueError("unqualified order proposal mask")
            if size < 2 or sorted(picks[:size]) != list(range(size)) or (picks[size:] != -1).any():
                raise ValueError("order proposal is not a full public permutation")
        invalid = ~self.order_valid
        if ((self.order_picks[invalid] != -1).any() or (self.order_features[invalid] != 0).any()
                or (self.order_selector[invalid] != -1).any() or (self.order_masks[invalid] != 0).any()):
            raise ValueError("invalid proposal padding")
        return self

    def device(self, dev, hctx):
        require_clean_context(self.history)
        c = dict(zip(("glob", "items", "plays", "values", "public_history"),
                     (torch.from_numpy(np.ascontiguousarray(v)).to(dev) for v in (*self.arrays()[:4],encoder_context(self.history))), strict=True))
        c["order"] = tuple(torch.from_numpy(np.ascontiguousarray(v)).to(dev) for v in self.arrays()[5:9])
        c["fool"] = c["glob"][:, FOOL].long()
        c["glob"] = c["glob"].clone()
        c["glob"][:, FOOL] = 0
        bits = ((np.asarray(hctx)[:, :WIDTH] >> 9) & 1) << np.arange(WIDTH)
        c["forced"] = torch.from_numpy(bits.sum(1).astype(np.int32)).to(dev)
        return c


def native_receipt_fields(actual_sha):
    """Expected exact fields, not independent qualification or permission."""
    return dict(version=VERSION, native=actual_sha, limits=list(LIMITS),
                    actions=list(CANONICAL_ACTIONS), selectors=list(CANONICAL_SELECTORS), action_table_sha=ACTION_TABLE_SHA, picks=WIDTH, flags=6,
                    context=context_schema(), context_columns=CONTEXT_SIZE, order_proposals=PROPOSALS, precision="fp32",
                    actor_zones=[list(x) for x in ZONE_LIMITS], reorder_mask=False, obs_hide_face_down=True,
                    relation_encoding=RELATION_ENCODING, ordered_prefix=PREFIX_KIND,deck_encoding=DECK_ENCODING,
                    fool_center_map=[list(x) for x in fool_center_map()],actor_code_sha=actor_code_sha())


def validate_native(native, actions, selectors, receipt, actual_sha):
    """Receipt is an independent qualification result, not a caller fallback."""
    if not all(hasattr(native,name) for name in ("balatro_action_names","balatro_action_selection_map","balatro_fool_center_map")):
        raise ValueError("successor native selection/Fool map export missing")
    expected=native_receipt_fields(actual_sha)
    if (len(actual_sha) != 64 or set(actual_sha) - set("0123456789abcdef")
            or tuple(native.balatro_selection_limits()) != LIMITS
            or [tuple(x) for x in native.balatro_actor_zone_limits()] != list(ZONE_LIMITS)
            or [tuple(x) for x in native.balatro_public_context_schema()] != [x for x in CONTEXT_LAYOUT if x[0] != "source_availability"]
            or list(map(tuple,native.balatro_fool_center_map())) != fool_center_map()
            or tuple(native.balatro_hands()) != NATIVE_HAND_NAMES
            or tuple(native.balatro_action_names()) != CANONICAL_ACTIONS
            or tuple(map(tuple,native.balatro_action_selection_map())) != NATIVE_SELECTOR_MAP
            or tuple(actions) != CANONICAL_ACTIONS or tuple(selectors) != CANONICAL_SELECTORS
            or json.dumps(receipt,sort_keys=True,separators=(",",":")) != json.dumps(expected,sort_keys=True,separators=(",",":"))):
        raise ValueError("successor native/model action contract mismatch")


def pad_macro(action, picks, *, cap=None):
    limit = LIMITS[1] if action == JOKER_ACTION else LIMITS[2] if action == HAND_ACTION else LIMITS[0]
    cap = limit if cap is None else cap
    picks = tuple(picks)
    if (any(not isinstance(p, (int, np.integer)) or isinstance(p, (bool, np.bool_)) for p in picks)
            or not 0 <= action < N_ACTIONS or not 0 <= cap <= limit or len(picks) > cap
            or len(set(picks)) != len(picks) or any(not 0 <= p < WIDTH for p in picks)):
        raise ValueError("invalid successor macro")
    if action == JOKER_ACTION and any(p >= LIMITS[1] for p in picks):
        raise ValueError("Joker slot overflow")
    return np.array(picks + (-1,) * (WIDTH - len(picks)), np.int32)


def unpack_macro(action, row, *, cap=None):
    if row.shape != (WIDTH,) or row.dtype != np.int32:
        raise ValueError("unexpected macro width")
    picks = tuple(map(int, row[row >= 0]))
    if not np.array_equal(row, pad_macro(action, picks, cap=cap)):
        raise ValueError("invalid padded macro")
    return picks


def validate_specs(mask, spec, counts):
    counts = validate_zone_counts(counts, len(mask))
    if (mask.shape != (len(counts), N_ACTIONS) or spec.shape != (len(counts), N_SELECTORS, 3)
            or mask.dtype != np.uint8 or spec.dtype != np.int32 or (mask > 1).any()):
        raise ValueError("successor mask/spec mismatch")
    masked = ~mask[:, SEL_ACTIONS].astype(bool)
    if (spec[masked] != [0, -1, 0]).any():
        raise ValueError("masked action has a stale selection spec")
    lo, hi, bits = spec.transpose(2, 0, 1)
    if ((hi < -1).any() or (lo < 0).any() or ((hi >= 0) & (lo > hi)).any()
            or (bits < 0).any() or (bits >= 1 << WIDTH).any()
            or (spec[hi == -1] != [0, -1, 0]).any()):
        raise ValueError("invalid native selection spec")
    for action, selector, count_col in ((JOKER_ACTION, JOKER_SELECTOR, 1), (HAND_ACTION, HAND_SELECTOR, 0)):
        rows = mask[:, action].astype(bool)
        n = np.asarray(counts)[rows, count_col]
        if (n < 2).any() or not np.array_equal(spec[rows, selector], np.stack([n, n, (1 << n) - 1], 1)):
            raise ValueError("invalid full order spec")
    other = np.delete(spec, [JOKER_SELECTOR, HAND_SELECTOR], 1)
    if (other[..., 1] > LIMITS[0]).any():
        raise ValueError("non-order selection exceeds native cap")


def transition_flags(flags, active):
    if flags.shape != (len(active), 6) or flags.dtype != np.uint8 or (flags > 1).any():
        raise ValueError("successor transition flags mismatch")
    live = flags[np.asarray(active, bool)]
    if live[:, 5].any():
        raise ValueError("unsupported public evidence on transition: invalid cohort, never game loss")
    if live[:, 4].any():
        raise ValueError("public representation overflow: invalid cohort, never game loss")
    if live[:, 0].any() or (live[:, 1] & live[:, 2]).any() or (live[:, 3] & ~live[:, 1] & 1).any():
        raise ValueError("illegal or contradictory native outcome, invalid cohort")
    return flags[:, :4]


def pack_proposals(rows, masks, counts):
    """Native table carries the exact public candidate it evaluated."""
    if len(rows) != len(masks) or len(rows) != len(counts):
        raise ValueError("proposal lane count mismatch")
    n = len(rows)
    picks = np.full((n, PROPOSALS, WIDTH), -1, np.int32)
    features = np.zeros((n, PROPOSALS, ORDER_FEATURES), np.float32)
    valid = np.zeros((n, PROPOSALS), bool)
    selector = np.full((n, PROPOSALS), -1, np.int32)
    source_mask = np.zeros((n, PROPOSALS), np.int32)
    for r, proposals in enumerate(rows):
        if len(proposals) > PROPOSALS:
            raise ValueError("order proposal overflow")
        seen, per_selector = set(), {JOKER_SELECTOR: 0, HAND_SELECTOR: 0}
        for j, (sel, order, mask, f) in enumerate(proposals):
            if sel not in per_selector or mask not in masks[r]:
                raise ValueError("unqualified order proposal")
            key = sel, tuple(order), mask
            per_selector[sel] += 1
            if (key in seen or per_selector[sel] > ORDER_PROPOSALS or len(order) != WIDTH
                    or len(f) != ORDER_FEATURES or not np.isfinite(np.asarray(f, np.float32)).all()):
                raise ValueError("invalid or duplicate order proposal")
            seen.add(key)
            picks[r, j], features[r, j], valid[r, j], selector[r, j], source_mask[r, j] = order, f, True, sel, mask
    return picks, features, valid, selector, source_mask


class Buffers:
    """Single exact computed packet, one table/call per root; no old-shape inference."""
    def __init__(self, core, n):
        require_public_core(core)
        self.core, self.n = core, n
        self.base = (np.zeros((n, GLOB), np.float32), np.zeros((n, ROWS, COLS), np.float32),
                     np.zeros((n, PLAYS), np.int32), np.zeros((n, PLAYS, 2), np.float32))

    def rows(self, active, on):
        on = np.asarray(on, np.int64)
        if len(set(on.tolist())) != len(on) or (on < 0).any() or (on >= self.n).any() or not np.asarray(active)[on].all():
            raise ValueError("inactive lane")
        counts = validate_zone_counts(self.core.actor_zone_counts(on.tolist()), len(on), on)
        context = public_contexts(self.core, on)
        validate_context(context,counts)
        require_clean_context(context,on)
        self.core.computed(active, *self.base)
        masks = [[int(v) for v in row if v > 0][:2] for row in self.base[2][on]]
        tables = pack_proposals(self.core.public_order_proposals(on.tolist(), masks), masks, counts)
        packet = Packet(*(a[on] for a in self.base), context, *tables, counts)
        return packet.validate()


class OrderAdapter(OrderProposalResidual):
    """Reuse the existing zero-init feature projection for complete typed orders."""
    def gate_for(self, c, selector):
        _, features, valid, sel = c["order"]
        return self.gate_delta(features, valid & (sel == selector))

    def pointer_for(self, c, rows, selector, prefix):
        picks, features, valid, sel = (a[rows] for a in c["order"])
        return self.pick_delta(picks, features, valid & (sel == selector[:, None]), prefix)


def initialize_model(model, base_state=None):
    """Fresh successor architecture or an exact same-schema checkpoint only."""
    validate_model_mapping(model)
    if not hasattr(model,"computed"):
        model.computed=Computed(model.d)
    model.computed.history=nn.Linear(CONTEXT_SIZE,model.d,bias=False)
    nn.init.zeros_(model.computed.history.weight)
    model.computed.successor_order=OrderAdapter()
    model.computed.ordered_prefix=OrderedPrefix(model.d,WIDTH)
    if base_state is not None:
        state=model.state_dict()
        if set(state)!=set(base_state) or any(v.shape!=state[k].shape for k,v in base_state.items()):
            raise ValueError("successor checkpoint shape mismatch")
        model.load_state_dict(base_state,strict=True)
    return model

def load_successor(path, groups, native, receipt, dev="cpu"):
    """Read only exact independently qualified native+model contract, no guessing."""
    from antezero_agent.models import _make

    binaries = list(Path(native.__file__).parent.glob("*.so"))
    if len(binaries) != 1:
        raise ValueError("ambiguous native binary identity")
    with binaries[0].open("rb") as stream:
        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = _make(ck["config"], groups)
    validate_native(native, model.actions, model.sel_verbs, receipt, actual_sha)
    if ck.get("successor_contract") != receipt:
        raise ValueError("checkpoint successor receipt mismatch")
    return initialize_model(model, ck["model"]).float().to(dev), ck["config"]


def successor_forward(model, x, obs, c):
    if len(model.actions) != N_ACTIONS or len(model.sel_verbs) != N_SELECTORS:
        raise ValueError("not a successor actor")
    if (not hasattr(model.computed,"history") or not hasattr(model.computed,"successor_order")
            or not isinstance(getattr(model.computed,"ordered_prefix",None),OrderedPrefix)):
        raise ValueError("combined public history/order adapter required")
    out = forward(model, x, obs, c, amp=False)
    adapter = model.computed.successor_order
    delta = torch.zeros_like(out[0])
    delta[:, JOKER_ACTION] = adapter.gate_for(c, JOKER_SELECTOR)
    delta[:, HAND_ACTION] = adapter.gate_for(c, HAND_SELECTOR)
    return (out[0] + delta, *out[1:])


def allowed(chosen, done, lo, hi, eligible, required, masker, declared=None):
    """Explicit forced placement; non-order other targets retain native implicit picks."""
    count = chosen.sum(1)
    missing = required & ~chosen
    remaining = hi - count
    cards = eligible & ~chosen & (remaining > 0)[:, None]
    cards = torch.where((missing.sum(1) == remaining)[:, None], cards & missing, cards)
    cards = cards & (missing.sum(1) <= remaining)[:, None]
    stop = (count >= lo) & ~missing.any(1)
    if masker is not None:
        hand, halt = masker.card_stop(chosen[declared])
        # Existing HandMasker treats locked cards as preselected; native successor
        # requires the actor actually to place them in the chosen sequence.
        cards[declared] = (hand | missing[declared]) & ~chosen[declared] & (remaining[declared] > 0)[:, None]
        stop[declared] = halt & ~missing[declared].any(1)
    return torch.cat([cards & ~done[:, None], (stop | done)[:, None]], 1)


@torch.no_grad()
def decision_disposition(mask, spec, hctx, counts, actions, picks):
    """Validate every incumbent macro, then classify actual branching decisions.

    A single action is not necessarily a single macro. Only when every next
    ordered pick (including STOP) on the unique path is forced do we certify
    no alternative. Multiple legal action IDs never bypass pointer legality.
    """
    validate_specs(mask, spec, counts)
    n = len(mask)
    if (hctx.shape != (n,32) or hctx.dtype != np.int32 or actions.shape != (n,)
            or actions.dtype != np.int32 or picks.shape != (n,WIDTH) or picks.dtype != np.int32):
        raise ValueError("invalid root disposition arrays")
    index = {act: v for v, act in enumerate(SEL_ACTIONS)}
    selected, verbs, specs, lengths, dispositions = [], [], [], [], []
    multiple = mask.sum(1) > 1
    for row, act in enumerate(actions):
        p = unpack_macro(int(act), picks[row])
        if not mask[row,act]:
            raise ValueError(f"root incumbent outside native legal actions at row {row}")
        v = index.get(int(act), -1)
        lo, hi, bits = spec[row,v] if v >= 0 else (0,-1,0)
        if hi < 0:
            if p:
                raise ValueError(f"non-target incumbent has picks at row {row}")
            dispositions.append("action-choice" if multiple[row] else "deterministic-action")
            continue
        if not lo <= len(p) <= hi:
            raise ValueError(f"root incumbent has wrong target count at row {row}")
        dispositions.append(None)
        selected.append(row)
        verbs.append(v)
        specs.append((lo,hi,bits))
        lengths.append(len(p))
    if not selected:
        return dispositions
    # One shared native-derived legality construction for all selected rows;
    # iterate their actual ordered prefixes, even when other action IDs exist.
    ix = np.asarray(selected,np.int64)
    ctx = torch.from_numpy(hctx[ix]).long()
    vi = torch.tensor(verbs)
    lower, upper, bits = torch.tensor(specs,dtype=torch.long).T
    eligible = ((bits[:,None] >> torch.arange(WIDTH)) & 1).bool()
    required = ((ctx[:,:WIDTH] >> 9) & 1).bool() & eligible
    required[(vi == JOKER_SELECTOR)|(vi == HAND_SELECTOR)] = False
    target = torch.where(vi == 0,12,torch.where((vi >= 21)&(vi < 32),vi-21,-1))
    declared = torch.where(target >= 0)[0]
    masker = hs.HandMasker(ctx[declared],target[declared],boss=True,ctx_host=hctx[ix]) if len(declared) else None
    size = len(ix)
    chosen = torch.zeros((size,WIDTH),dtype=torch.bool)
    done, branch = torch.zeros(size,dtype=torch.bool),torch.zeros(size,dtype=torch.bool)
    order = torch.from_numpy(picks[ix]).long()
    for k in range(max(lengths)+1):
        next_mask = allowed(chosen,done,lower,upper,eligible,required,masker,declared)
        choice = order[:,k] if k < WIDTH else torch.full((size,),-1,dtype=torch.long)
        choice = torch.where(choice >= 0,choice,WIDTH)
        invalid = ~next_mask.gather(1,choice[:,None])[:,0]
        if invalid.any():
            raise ValueError(f"root incumbent outside native pointer legality at rows {ix[invalid.numpy()].tolist()}")
        branch |= (next_mask.sum(1) > 1) & ~done
        card = ~done & (choice < WIDTH)
        chosen |= F.one_hot(choice.clamp(max=WIDTH-1),WIDTH).bool() & card[:,None]
        done |= choice == WIDTH
    for j,row in enumerate(ix):
        dispositions[row] = "action-choice" if multiple[row] else "pointer-choice" if branch[j] else "deterministic-selection"
    return dispositions


def public_hand_info(hctx):
    """The same exact public rank/suit/known modifier bits used by HandMasker."""
    cards = hctx[:, :WIDTH]
    present = ((cards >> 10) & 1).bool()
    rank = torch.where(present, cards & 15, 0)
    suit = ((cards[..., None] >> (torch.arange(4, device=cards.device) + 4)) & 1).bool() & present[..., None]
    forced = ((cards >> 9) & 1).bool() & present
    flags = hctx[:, 25]
    ff, sc = flags & 1, (flags >> 1) & 1
    return rank, suit, forced, 5-ff, 2*ff+sc


def public_hand_type(chosen, prep):
    """Reuse the stock hand-class LUT, not hidden Joker IDs or raw Wild keys."""
    rank, suit, forced, need, flags = prep
    selected = chosen | forced
    straight_lut, hand_lut, rank_bit = _hand_tables(selected.device)
    ch = selected.long()
    counts = torch.zeros(len(ch), 16, dtype=torch.long, device=ch.device)
    counts.scatter_add_(1, rank * ch, ch)
    counts[:, 0] = 0
    m = counts.topk(2, dim=1).values.clamp(max=5)
    flush = (suit & selected[..., None]).sum(1).max(1).values >= need
    rmask = ((counts > 0).long() * rank_bit).sum(1)
    straight = straight_lut[flags, rmask]
    return hand_lut[selected.any(1).long(), m[:, 0], m[:, 1], straight, flush.long()]


def choose(model, out, c, r, act, vi, lo, hi, el, hctx, *, forced_order=None, sample=False, max_steps=WIDTH):
    """One recurrence for greedy, sampled, forced ordered macros and their LP."""
    dev, n = r.device, len(r)
    if not LIMITS[0] <= max_steps <= WIDTH:
        raise ValueError("invalid pointer rollout width")
    if forced_order is not None and (forced_order.shape != (n, WIDTH) or sample or forced_order.dtype != torch.long):
        raise ValueError("invalid forced ordered macro")
    reorder = (vi == JOKER_SELECTOR) | (vi == HAND_SELECTOR)
    caps = torch.where(vi == JOKER_SELECTOR, LIMITS[1], torch.where(vi == HAND_SELECTOR, LIMITS[2], LIMITS[0]))
    errors = (lo < 0) | (hi < lo) | (hi > caps) | (hi > max_steps)
    ok = ((el[:, None] >> torch.arange(WIDTH, device=dev)) & 1).bool()
    hc = torch.as_tensor(np.asarray(hctx), device=dev).long()[r]
    required = ((hc[:, :WIDTH] >> 9) & 1).bool() & ok & ~reorder[:, None]
    if forced_order is not None:
        pad = forced_order < 0
        errors |= ((forced_order < -1) | (forced_order >= WIDTH)).any(1)
        errors |= ((pad.cumsum(1) > 0) & ~pad).any(1)
    declared = torch.where(model.sel_ht[vi] >= 0)[0]
    masker = hs.HandMasker(hc[declared], model.sel_ht[vi[declared]], boss=True, ctx_host=hctx) if len(declared) else None
    play, toss = is_kind(model, act)
    scored = torch.where((play + toss) > 0)[0]
    selected_order = torch.where(reorder)[0]
    hand, ro, jok = out[2][r].float(), out[3][r].float(), out[5][r].float()
    vh = ro[torch.arange(n, device=dev), vi] if ro.dim() == 3 else ro
    q0, t = model.sel_q(torch.cat([vh, model.sel_verb(vi)], 1)), model.sel_ht[vi]
    q0 = q0 + model.hand_emb(t.clamp(0, 11)) * ((t >= 0) & (t < 12))[:, None]
    items = torch.where((vi == JOKER_SELECTOR)[:, None, None], F.pad(jok, (0, 0, 0, WIDTH - jok.shape[1])), hand)
    keys = model.sel_k(items)
    he_rows = torch.where(model.sel_he[vi])[0]
    prep = public_hand_info(hc[he_rows]) if len(he_rows) else None
    cond = torch.zeros_like(q0)
    ordered_prefix=model.computed.ordered_prefix
    prefix_state=ordered_prefix.start(q0)
    chosen = torch.zeros(n, WIDTH, dtype=torch.bool, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    logp, ent = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    picks = []
    for k in range(max_steps):
        mask = allowed(chosen, done, lo, hi, ok, required, masker, declared)
        errors |= ~mask.any(1)
        q = q0 + model.sel_cond(cond+ordered_prefix.summary(prefix_state))
        if len(he_rows):
            q = q.index_add(0, he_rows, model.hand_emb(public_hand_type(chosen[he_rows], prep)))
        lg = torch.cat([(keys * q[:, None]).sum(-1), (q * model.sel_stop).sum(-1, keepdim=True)], 1).float() * model.d**-0.5
        if len(scored):
            extra = model.computed.step(c, r[scored], chosen[scored, None], play[scored], toss[scored])[:, 0]
            lg = lg.index_add(0, scored, extra)
        if len(selected_order):
            prefix = torch.stack(picks, 1)[selected_order] if picks else torch.empty(
                (len(selected_order), 0), dtype=torch.long, device=dev)
            extra = model.computed.successor_order.pointer_for(c, r[selected_order], vi[selected_order], prefix)
            lg = lg.index_add(0, selected_order, extra)
        lp = torch.log_softmax(lg.masked_fill(~mask, -1e9), -1)
        if forced_order is None:
            selection = lp.masked_fill(~mask, -torch.inf)
            if sample:
                selection = selection - torch.empty_like(selection).exponential_().log()
            p = selection.argmax(1)
        else:
            p = torch.where(forced_order[:, k] >= 0, forced_order[:, k], WIDTH).clamp(0, WIDTH)
            errors |= done & (p != WIDTH)
        errors |= ~mask.gather(1, p[:, None])[:, 0]
        logp = logp + lp.gather(1, p[:, None])[:, 0] * ~done
        ent = ent - (lp.exp() * lp.clamp(min=-1e4)).sum(1) * ~done
        card = ~done & (p < WIDTH)
        picks.append(torch.where(card, p, -1))
        cc = p.clamp(max=WIDTH - 1)
        selected_slot=F.one_hot(cc,WIDTH).bool() & card[:,None]
        chosen=chosen | selected_slot
        token=items.gather(1,cc[:,None,None].expand(-1,1,items.shape[2])).squeeze(1)
        cond=cond+token*card[:,None]
        prefix_state=ordered_prefix.add(prefix_state,token,selected_slot,k)
        done = done | (p == WIDTH)
    final_mask = allowed(chosen, done, lo, hi, ok, required, masker, declared)
    errors |= ~final_mask[:, WIDTH]
    if forced_order is not None:
        errors |= (forced_order[:, max_steps:] != -1).any(1)
    if errors.any():
        raise ValueError("invalid ordered macro or impossible native spec")
    return F.pad(torch.stack(picks, 1), (0, WIDTH - max_steps), value=-1), logp, ent


def macros(model, out, c, legal, spec, hctx, *, forced=None, sample=False):
    """Shared full action+ordered-pick likelihood for actor/learner/candidates."""
    if legal.shape != (len(out[0]), N_ACTIONS) or spec.shape != (len(out[0]), N_SELECTORS, 3):
        raise ValueError("successor actor action/spec width mismatch")
    lp_a = action_logp(model, out[0], out[3].float(), legal)
    if legal.dtype != torch.bool or spec.dtype != torch.long or not legal.any(1).all():
        raise ValueError("no legal successor action")
    if forced is None:
        act = (lp_a - torch.empty_like(lp_a).exponential_().log()).argmax(1) if sample else lp_a.argmax(1)
        pk = None
    else:
        act, pk = forced
        if (sample or act.dtype != torch.long or pk.dtype != torch.long or pk.shape != (len(act), WIDTH)
                or (act < 0).any() or (act >= N_ACTIONS).any() or not legal.gather(1, act[:, None]).all()):
            raise ValueError("invalid forced action")
    vi = model.sel_vmap[act]
    lo, hi, el = spec.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    rows = torch.where((vi >= 0) & (hi >= 0))[0]
    picks = torch.full((len(act), WIDTH), -1, dtype=torch.long, device=act.device)
    lp, ent = lp_a.gather(1, act[:, None])[:, 0], -(lp_a.exp() * lp_a.clamp(min=-1e4)).sum(1)
    if len(rows):
        steps = max(LIMITS[0], int(hi[rows].max()))
        selected, pick_lp, pick_ent = choose(model, out, c, rows, act[rows], vi[rows], lo[rows], hi[rows],
                                             el[rows], hctx, forced_order=None if pk is None else pk[rows],
                                             sample=sample, max_steps=steps)
        picks[rows] = selected
        lp = lp.index_add(0, rows, pick_lp)
        ent = ent.index_add(0, rows, pick_ent)
    if pk is not None and not torch.equal(pk, picks):
        raise ValueError("forced padded macro differs")
    return act, picks, lp, ent


def actor(model, dev, obs, sel, mask, spec, hctx, packet, *, forced=None, sample=False):
    """Actual shared actor and exact likelihood (including candidate/PPO updates).

    Fresh data stores Packet.arrays(), the 24-wide ordered picks, and the same
    action/selector ABI receipt. No set-equivalent action label or recovery
    from historical width-five trajectories is accepted.
    """
    counts = packet.validate().zone_counts
    validate_specs(mask, spec, counts)
    if (obs.shape != (len(counts), 8282) or sel.shape != (len(counts), 44) or hctx.shape != (len(counts), 32)
            or obs.dtype != np.float32 or sel.dtype != np.float32 or hctx.dtype != np.int32
            or not np.isfinite(obs).all() or not np.isfinite(sel).all()):
        raise ValueError("unexpected successor flat actor input layout")
    # Native slot marks are only for concealed cards. Bind stored per-slot
    # evidence to the exact flat actor's public face-down/presence fields.
    off, rows, cols = model.g["counts"]
    if rows != 1 or cols != 10 or not np.array_equal(obs[:,off:off+len(ZONE_LIMITS)],counts):
        raise ValueError("stored zone occupancy differs from exact flat actor counts")
    off, rows, cols = model.g["hand"]
    hand = obs[:,off:off+rows*cols].reshape(len(obs),rows,cols)
    _, marks = hidden_slot_view(packet.history)
    if (rows != WIDTH or not np.array_equal((hand[...,0] > 0).sum(1),counts[:,0])
            or not np.array_equal(marks[:,:WIDTH,0] == 1, (hand[...,0] > 0) & (hand[...,7] > 0))):
        raise ValueError("hidden-slot context does not match public hand concealment")
    c = packet.device(dev, hctx)

    def tensor(z):
        return torch.from_numpy(np.ascontiguousarray(z)).to(dev)

    with torch.autocast(torch.device(dev).type, enabled=False):
        out = successor_forward(model, tensor(np.concatenate([obs, sel], 1)), obs, c)
        result = macros(model, out, c, tensor(mask).bool(), tensor(spec).long(), hctx, forced=forced, sample=sample)
    return (*result, out[1])


def step_active(core, actions, picks, active, buffers, flags):
    """Use exact native successor buffer and reject overflow before labels/returns."""
    if actions.shape != (len(active),) or actions.dtype != np.int32 or picks.shape != (len(active), WIDTH):
        raise ValueError("successor transition macro shape mismatch")
    for row in np.flatnonzero(active):
        unpack_macro(int(actions[row]), picks[row])
    if active.dtype != np.uint8 or (active > 1).any() or flags.shape != (len(active),6) or flags.dtype != np.uint8:
        raise ValueError("invalid successor transition buffers")
    core.step_active_flags(actions, picks, active, *buffers, flags)
    unknown = np.flatnonzero(active & flags[:, 5])
    if len(unknown):
        errors = core.hypothetical_sort_errors(unknown.tolist())
        if errors != [True] * len(unknown):
            raise ValueError("unsupported native evidence flag disagrees with diagnostics")
        raise ValueError(f"unsupported public evidence on transition: lanes {unknown.tolist()}, invalid cohort")
    overflow = np.flatnonzero(active & flags[:, 4])
    if len(overflow):
        validate_zone_counts(core.actor_zone_counts(overflow.tolist()), len(overflow), overflow)
        raise ValueError("native overflow flag without matching public zone overflow")
    return transition_flags(flags, active)
