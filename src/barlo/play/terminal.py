"""Plain-text terminal rendering of a simulated Barlo game."""

from __future__ import annotations

from typing import Any


def _cards(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "—"
    out = []
    for c in cards:
        label = c.get("label", "?")
        tags = []
        if c.get("enhancement"):
            tags.append(c["enhancement"].lower())
        if c.get("edition"):
            tags.append(c["edition"])
        if c.get("eternal"):
            tags.append("eternal")
        if c.get("rental"):
            tags.append("rental")
        if c.get("perishable"):
            tags.append(f"perish:{c['perishable']}")
        out.append(label + (f"({','.join(tags)})" if tags else ""))
    return " ".join(out)


def format_step(step: dict[str, Any]) -> str:
    st = step["state"]
    act = step.get("action", {})
    head = (
        f"[{step['i'] + 1:3d}] ante {st['ante']} round {st['round']} | "
        f"${st['dollars']} | {st['chips']:.0f}/{st['blind_chips']:.0f} "
        f"({st.get('blind') or st['phase']}{' BOSS' if st.get('is_boss') else ''}) | "
        f"hands {st['hands_left']} disc {st['discards_left']}"
    )
    parts = [head, f"      hand: {_cards(st.get('hand', []))}"]
    if st.get("jokers"):
        parts.append(f"      jokers: {_cards(st['jokers'])}")
    if st.get("consumables"):
        parts.append(f"      consumables: {_cards(st['consumables'])}")
    if st.get("shop"):
        parts.append(f"      shop: {_cards(st['shop'])}")
    if st.get("pack"):
        parts.append(f"      pack: {_cards(st['pack'])}")
    parts.append(f"      -> {act.get('label', act.get('action', '?'))}")
    return "\n".join(parts)


def format_result(replay: dict[str, Any]) -> str:
    r = replay["result"]
    if r["won"]:
        return f"RUN WON at ante {r['ante']} in {r['decisions']} decisions ({r['seconds']}s)"
    if r.get("stopped_early"):
        return f"STOPPED after {r['decisions']} decisions at ante {r['ante']} ({r['seconds']}s)"
    tag = "truncated" if r.get("truncated") else "lost"
    return f"RUN {tag.upper()} at ante {r['ante']} in {r['decisions']} decisions ({r['seconds']}s)"
