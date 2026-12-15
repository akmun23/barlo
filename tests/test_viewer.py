from __future__ import annotations

import json
import re

from barlo.play.terminal import format_result, format_step
from barlo.viz.html import write_replay_html


def _replay():
    state = {
        "phase": "selecting_hand",
        "ante": 1,
        "round": 1,
        "dollars": 4,
        "chips": 0,
        "blind_chips": 300,
        "blind": "Small",
        "is_boss": False,
        "hands_left": 4,
        "discards_left": 2,
        "hand_size": 8,
        "deck_size": 52,
        "hand": [{"kind": "playing", "label": "A♠", "rank": "A", "suit": "♠"}],
        "jokers": [{"kind": "card", "label": "Blueprint", "center": "j_blueprint"}],
        "consumables": [],
        "shop": [],
        "vouchers": [],
        "boosters": [],
        "pack": [],
    }
    return {
        "format": "barlo-replay-v1",
        "model": "barlo-green",
        "deck": "b_green",
        "stake": 8,
        "seed": "32000000",
        "steps": [
            {
                "i": 0,
                "state": state,
                "action": {"action": "PLAY_PAIR", "label": "Play Pair: A♠", "picks": [0]},
                "value": 1.5,
            }
        ],
        "result": {"won": True, "ante": 8, "decisions": 1, "seconds": 0.1},
        "final_state": state,
    }


def test_replay_html_writes_payload(tmp_path):
    r = _replay()
    r["model"] = "barlo-green</script><script>alert(1)</script>"
    p = write_replay_html(r, tmp_path / "out.html")
    text = p.read_text(encoding="utf-8")
    assert "<title>Barlo" in text
    assert "replay-data" in text
    # embedded JSON is safely escaped
    assert text.count("</script>") == 2  # only the two real script closing tags
    payload = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', text, re.S).group(1)
    assert json.loads(payload)["model"] == r["model"]


def test_terminal_format():
    r = _replay()
    line = format_step(r["steps"][0])
    assert "ante 1 round 1" in line and "Play Pair: A♠" in line and "Blueprint" in line
    assert "WON" in format_result(r)
