from __future__ import annotations

import numpy as np

from barlo.play.decoder import CARD_FEATURES, decode_action, decode_card, decode_state, split_obs

COL = {name: i for i, name in enumerate(CARD_FEATURES)}


def _row(**kw):
    row = np.zeros(39, dtype=np.float32)
    for k, v in kw.items():
        row[COL[k]] = v
    return row


def test_decode_playing_card():
    # center id for c_base is 18 -> observed as id+1 = 19
    row = _row(present=1, center_id=19, rank=14, suit=2, edition=3, seal=1, eternal=1)
    card = decode_card(row, slot=0)
    assert card["kind"] == "playing"
    assert card["label"] == "A♥"
    assert card["edition"] == "polychrome"
    assert card["seal"] == "gold"
    assert card["eternal"] is True
    assert card["slot"] == 0


def test_decode_joker_card():
    # j_blueprint is center id 86 -> observed as 87
    row = _row(present=1, center_id=87, cost=5, sell_cost=2, rental=1, perishable=4)
    card = decode_card(row)
    assert card["kind"] == "card"
    assert card["label"] == "Blueprint"
    assert card["rental"] is True
    assert card["perishable"] == 4
    assert card["cost"] == 5


def test_decode_hidden():
    row = _row(present=1, center_id=87, face_down=1)
    card = decode_card(row)
    assert card["kind"] == "hidden"
    assert card["label"] == "?"


def test_decoder_only_columns_present():
    assert len(CARD_FEATURES) == 39
    row = np.zeros(39, dtype=np.float32)
    assert decode_card(row) == {"present": False}


def test_split_obs_and_state():
    groups = [("scalars", 0, 1, 48), ("hand_levels", 48, 12, 5), ("hand", 108, 24, 39)]
    buf = np.zeros(108 + 24 * 39, dtype=np.float32)
    buf[10] = 3.0  # ante
    buf[11] = 2.0  # round
    buf[12] = 7.0  # dollars
    buf[15] = 100.0
    buf[16] = 600.0
    buf[26] = 1.0  # on_deck: Small (index 0 + 1)
    buf[20] = 8.0
    buf[21] = 5.0
    buf[22] = 2.0
    buf[0] = 1.0  # phase blind_select
    # one hand card A spades
    base = 108
    buf[base + COL["present"]] = 1
    buf[base + COL["center_id"]] = 19
    buf[base + COL["rank"]] = 14
    buf[base + COL["suit"]] = 1
    obs = split_obs(buf, groups)
    st = decode_state(obs, groups)
    assert st["phase"] == "blind_select"
    assert st["ante"] == 3 and st["round"] == 2 and st["dollars"] == 7
    assert st["blind"] == "Small"
    assert len(st["hand"]) == 1 and st["hand"][0]["label"] == "A♠"


def test_decode_action_labels():
    st = {"hand": [{"label": "A♠"}, {"label": "K♥"}], "jokers": [{"label": "Blueprint"}], "consumables": [], "shop": [{"label": "Mercury"}]}
    a = decode_action("PLAY_PAIR", [0, 1], st)
    assert a["label"] == "Play Pair: A♠ K♥"
    assert decode_action("SELL_JOKER_0", [], st)["label"] == "Sell joker: Blueprint"
    assert decode_action("BUY_0", [], st)["label"] == "Buy #1: Mercury"
    assert decode_action("END_SHOP", [], st)["label"] == "Leave shop"
    # A reorder names the cards it moves to the front: jokers or hand cards.
    st["jokers"].append({"label": "Baron"})
    assert decode_action("REORDER_JOKERS", [1, 0], st)["label"] == "Reorder jokers: Baron Blueprint"
    assert decode_action("REORDER_HAND", [1], st)["label"] == "Reorder hand: K♥"
