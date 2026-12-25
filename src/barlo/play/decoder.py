"""Decode the Barlo/AnteZero-master 8282-float observation into readable state.

The simulator's learning observation is laid out in named groups (``hand``,
``jokers``, ``shop``, ...), with 39 columns per card row. This module turns
that into plain dicts for the terminal output and the HTML replay viewer. It
only mirrors the documented layout; see ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

HAND_NAMES = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
]
PHASES = [
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "tarot_pack",
    "planet_pack",
    "spectral_pack",
    "standard_pack",
    "buffoon_pack",
    "game_over",
]

# Column names of an entity row (39 floats), matching the master observation.
CARD_FEATURES = [
    "present",
    "center_id",
    "rank",
    "suit",
    "edition",
    "seal",
    "debuff",
    "face_down",
    "selected",
    "cost",
    "sell_cost",
    "eternal",
    "perishable",
    "rental",
    "mult",
    "x_mult",
    "chips",
    "extra0",
    "extra1",
    "times_played",
    "unused20",
    "unused21",
    "joker_value",
    "joker_count",
    "is_face",
    "suit_spades",
    "suit_hearts",
    "suit_clubs",
    "suit_diamonds",
    "has_rank",
    "forced",
    "fib",
    "even",
    "odd",
    "hack",
    "idol_match",
    "mail_match",
    "ancient_match",
    "castle_match",
]
_COL = {name: i for i, name in enumerate(CARD_FEATURES)}

_RANK_LABEL = {2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K", 14: "A"}
_SUIT_LABEL = {1: "♠", 2: "♥", 3: "♣", 4: "♦"}
_EDITION = {0: "", 1: "foil", 2: "holo", 3: "polychrome", 4: "negative"}
_SEAL = {0: "", 1: "gold", 2: "red", 3: "blue", 4: "purple"}

_IDS = json.loads(Path(__file__).with_name("ids.json").read_text(encoding="utf-8"))
_CENTER_BY_ID = {v: k for k, v in _IDS["center"].items()}
_BLIND_BY_ID = {v: k for k, v in _IDS["blind"].items()}


def _pretty_key(key: str) -> str:
    """Turn a game key like ``j_blueprint`` or ``p_pluto`` into a label."""
    if not key:
        return ""
    for prefix in ("j_", "c_", "p_", "v_", "m_", "e_", "b_", "bl_", "tag_", "p_"):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    if key.startswith("final_"):
        key = key[len("final_") :]
    return " ".join(part.capitalize() for part in key.split("_"))


def split_obs(obs_buffer: np.ndarray, groups: list[tuple[str, int, int, int]]) -> dict[str, np.ndarray]:
    """Split the flat observation buffer into its named groups."""
    out: dict[str, np.ndarray] = {}
    for name, offset, rows, cols in groups:
        block = obs_buffer[..., offset : offset + rows * cols]
        out[name] = block.reshape(block.shape[:-1] + ((cols,) if rows == 1 else (rows, cols)))
    return out


def _center_key(center_id: float) -> str:
    # Observations store center_id + 1 (0 means absent).
    cid = int(round(center_id)) - 1
    return _CENTER_BY_ID.get(cid, "")


def decode_card(row: np.ndarray, *, slot: int | None = None) -> dict[str, Any]:
    """Decode one 39-column entity row."""
    present = float(row[_COL["present"]]) > 0.5
    if not present:
        return {"present": False}
    rank = int(round(float(row[_COL["rank"]])))
    suit = int(round(float(row[_COL["suit"]])))
    key = _center_key(row[_COL["center_id"]])
    face_down = bool(row[_COL["face_down"]] > 0.5)
    card: dict[str, Any] = {
        "present": True,
        "center": key,
        "label": _pretty_key(key),
        "face_down": face_down,
        "debuff": bool(row[_COL["debuff"]] > 0.5),
        "edition": _EDITION.get(int(round(float(row[_COL["edition"]]))), ""),
        "seal": _SEAL.get(int(round(float(row[_COL["seal"]]))), ""),
        "eternal": bool(row[_COL["eternal"]] > 0.5),
        "perishable": int(round(float(row[_COL["perishable"]]))),
        "rental": bool(row[_COL["rental"]] > 0.5),
        "cost": float(row[_COL["cost"]]),
        "sell": float(row[_COL["sell_cost"]]),
    }
    if slot is not None:
        card["slot"] = slot
    if face_down:
        card.update({"kind": "hidden", "label": "?"})
        return card
    if rank in _RANK_LABEL and suit in _SUIT_LABEL:
        # Playing card: enhancement lives in the center key (m_*), else base.
        enh = _pretty_key(key) if key.startswith("m_") else ""
        card.update(
            {
                "kind": "playing",
                "rank": _RANK_LABEL[rank],
                "suit": _SUIT_LABEL[suit],
                "enhancement": enh,
                "label": f"{_RANK_LABEL[rank]}{_SUIT_LABEL[suit]}",
            }
        )
    else:
        card.update({"kind": "card", "label": _pretty_key(key) or key or "card"})
    return card


def _cards(group: np.ndarray, slot_key: bool = False) -> list[dict[str, Any]]:
    out = []
    for i, row in enumerate(group):
        card = decode_card(row, slot=i if slot_key else None)
        if card.get("present"):
            out.append(card)
    return out


def decode_state(obs: dict[str, np.ndarray], groups, info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Turn a split observation into a JSON-serializable state summary."""
    if obs["scalars"].ndim > 1:
        obs = {k: v[0] for k, v in obs.items()}
    s = obs["scalars"]
    phase_idx = int(np.argmax(s[: len(PHASES)])) if np.any(s[: len(PHASES)]) else -1
    phase = PHASES[phase_idx] if phase_idx >= 0 else "unknown"
    blind_key = _BLIND_BY_ID.get(int(round(float(s[17]))) - 1, "") if s[17] > 0 else ""
    on_deck_idx = int(round(float(s[26]))) - 1
    stake = int(round(float(s[37]))) if s[37] > 0 else 0
    deck_id = int(round(float(s[38]))) - 1
    deck_key = _CENTER_BY_ID.get(deck_id, "") if deck_id >= 0 else ""
    if phase == "blind_select":
        on_deck = ["Small", "Big", "Boss"][on_deck_idx] if 0 <= on_deck_idx < 3 else ""
        boss_key = _BLIND_BY_ID.get(int(round(float(s[27]))) - 1, "") if s[27] > 0 else ""
        blind_label = on_deck + (f" ({_pretty_key(boss_key)})" if on_deck == "Boss" and boss_key else "")
    else:
        blind_label = _pretty_key(blind_key) if blind_key else ""

    levels = {}
    for i, name in enumerate(HAND_NAMES):
        row = obs["hand_levels"][i]
        if row[0] > 0:
            levels[name] = {
                "level": int(round(float(row[0]))),
                "chips": float(row[1]),
                "mult": float(row[2]),
            }

    state: dict[str, Any] = {
        "phase": phase,
        "ante": int(round(float(s[10]))),
        "round": int(round(float(s[11]))),
        "dollars": int(round(float(s[12]))),
        "hands_left": int(round(float(s[13]))),
        "discards_left": int(round(float(s[14]))),
        "chips": float(s[15]),
        "blind_chips": float(s[16]),
        "blind": blind_label,
        "is_boss": bool(s[18] > 0.5),
        "blind_disabled": bool(s[19] > 0.5),
        "blind_mult": float(s[47]),
        "hand_size": int(round(float(s[20]))),
        "joker_slots": int(round(float(s[21]))),
        "consumable_slots": int(round(float(s[22]))),
        "reroll_cost": float(s[23]),
        "deck_key": deck_key,
        "stake": stake,
        "hands_played": int(round(float(s[44]))),
        "hand_levels": levels,
        "hand": _cards(obs["hand"]),
        "jokers": _cards(obs["jokers"]) if "jokers" in obs else [],
        "consumables": _cards(obs["consumables"]) if "consumables" in obs else [],
        "shop": _cards(obs["shop"]) if "shop" in obs else [],
        "vouchers": _cards(obs["vouchers"]) if "vouchers" in obs else [],
        "boosters": _cards(obs["boosters"]) if "boosters" in obs else [],
        "pack": _cards(obs["pack"]) if "pack" in obs else [],
        "deck_size": int(round(float(s[28]))),
        "run_won": bool(s[45] > 0.5),
    }
    if info:
        state["won"] = bool(info.get("won", False))
        state["terminated"] = bool(info.get("terminated", False))
        state["truncated"] = bool(info.get("truncated", False))
    return state


def decode_action(action_name: str, picks: list[int], state: dict[str, Any]) -> dict[str, Any]:
    """Describe an action and the cards it picked (jokers for REORDER_JOKERS, else hand cards)."""
    cards = state.get("jokers" if action_name == "REORDER_JOKERS" else "hand", [])
    picked = []
    for i in picks:
        if 0 <= i < len(cards):
            picked.append(cards[i].get("label", "?"))
    data: dict[str, Any] = {"action": action_name, "picked": picked, "picks": list(picks)}
    if action_name == "SELECT_BLIND":
        data["label"] = f"Select blind: {state.get('blind') or 'current'}"
    elif action_name in ("PLAY", "DISCARD") or action_name.startswith("PLAY_"):
        verb = "Play" if action_name != "DISCARD" else "Discard"
        hand_type = ""
        if action_name.startswith("PLAY_"):
            hand_type = action_name[len("PLAY_") :].replace("_", " ").title()
            hand_type = " ".join(w.capitalize() for w in hand_type.split())
        cards = " ".join(picked)
        label = f"{verb} {hand_type}".strip() + (f": {cards}" if cards else "")
        data["label"] = label
    elif action_name.startswith("SELL_JOKER_"):
        i = int(action_name.rsplit("_", 1)[1])
        jokers = state.get("jokers", [])
        name = jokers[i].get("label") if i < len(jokers) else f"#{i}"
        data["label"] = f"Sell joker: {name}"
    elif action_name.startswith("SELL_CONS_"):
        i = int(action_name.rsplit("_", 1)[1])
        cons = state.get("consumables", [])
        name = cons[i].get("label") if i < len(cons) else f"#{i}"
        data["label"] = f"Sell consumable: {name}"
    elif action_name.startswith("USE_CONS_"):
        i = int(action_name.rsplit("_", 1)[1])
        cons = state.get("consumables", [])
        name = cons[i].get("label") if i < len(cons) else f"#{i}"
        data["label"] = f"Use {name}" + (f" on {' '.join(picked)}" if picked else "")
    elif action_name.startswith("BUY_USE_"):
        i = int(action_name.rsplit("_", 1)[1])
        shop = state.get("shop", [])
        name = shop[i].get("label") if i < len(shop) else f"#{i}"
        data["label"] = f"Buy & use #{i + 1} {name}" + (f" on {' '.join(picked)}" if picked else "")
    elif action_name.startswith("BUY_"):
        i = int(action_name.rsplit("_", 1)[1])
        shop = state.get("shop", [])
        name = shop[i].get("label") if i < len(shop) else f"#{i}"
        data["label"] = f"Buy #{i + 1}: {name}"
    elif action_name.startswith("PICK_"):
        i = int(action_name.rsplit("_", 1)[1])
        pack = state.get("pack", [])
        name = pack[i].get("label") if i < len(pack) else f"#{i}"
        data["label"] = f"Pick #{i + 1}: {name}" + (f" on {' '.join(picked)}" if picked else "")
    elif action_name.startswith("OPEN_"):
        i = int(action_name.rsplit("_", 1)[1])
        boosters = state.get("boosters", [])
        name = boosters[i].get("label") if i < len(boosters) else f"#{i}"
        data["label"] = f"Open booster #{i + 1}: {name}"
    elif action_name.startswith("REDEEM_"):
        i = int(action_name.rsplit("_", 1)[1])
        vouchers = state.get("vouchers", [])
        name = vouchers[i].get("label") if i < len(vouchers) else f"#{i}"
        data["label"] = f"Redeem voucher: {name}"
    else:
        mapping = {
            "SKIP_BLIND": "Skip blind",
            "REROLL_BOSS": "Reroll boss",
            "CASH_OUT": "Cash out",
            "END_SHOP": "Leave shop",
            "REROLL": "Reroll shop",
            "SKIP_PACK": "Skip pack",
            "REORDER_JOKERS": "Reorder jokers" + (f": {' '.join(picked)}" if picked else ""),
            "REORDER_HAND": "Reorder hand" + (f": {' '.join(picked)}" if picked else ""),
        }
        data["label"] = mapping.get(action_name, action_name)
    return data
