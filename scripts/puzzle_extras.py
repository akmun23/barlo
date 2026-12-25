"""Extra inputs for the policy: what every play would score, and public facts its observation lacks.

RESEARCH ONLY: a new input is a new observation contract, so a policy with extras is never published
under the present format. Nothing here chooses a move. The inputs enter through layers that start at
zero: the policy is unchanged until training finds a use for them.

  facts_and_plays(state)  one position, from what the player can see (hidden cards are redealt)
  look                    (command) the same for every row of graded files, stored for puzzle_train fit
  Seen                    those files as batches
  Extras                  the added layers: a term for each action and one for each card pick
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import puzzle_lab as pl
import torch
from antezero_agent.models import hand_select as hs
from puzzle_snapshots import build_points, root_keys
from torch import nn

FOOLS = ("c_fool", "c_magician", "c_high_priestess", "c_empress", "c_emperor", "c_heirophant", "c_lovers", "c_chariot",
         "c_justice", "c_hermit", "c_wheel_of_fortune", "c_strength", "c_hanged_man", "c_death", "c_temperance", "c_devil",
         "c_tower", "c_star", "c_moon", "c_sun", "c_judgement", "c_world", "c_mercury", "c_venus", "c_earth", "c_mars",
         "c_jupiter", "c_saturn", "c_uranus", "c_neptune", "c_pluto", "c_planet_x", "c_ceres", "c_eris")
ENHANCED = ("m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky")
SEALS = ("Gold", "Red", "Blue", "Purple")
N_FACTS, N_STEP = 26, 10
FEATURE_VERSION = 2
SUITS = ("Clubs", "Spades", "Diamonds", "Hearts")
RED = {"Diamonds", "Hearts"}


def straight_ready(ranks, need, shortcut):
    """The native straight rule, including low/high Ace and one skipped rank."""
    count, skipped = 0, False
    for i in range(1, 15):
        rank = 14 if i == 1 else i
        if rank in ranks:
            count, skipped = count + 1, False
            if count >= need:
                return True
        elif shortcut and not skipped and i != 14:
            skipped = True
        else:
            count, skipped = 0, False
    return False


def draw_features(d):
    """Visible hand structure and unseen draw chances; Stone has no rank/suit."""
    active = {j["key"] for j in d["jokers"] if j["facing"] == "front" and not j["debuff"]}
    smeared = "j_smeared" in active
    need = 4 if "j_four_fingers" in active else 5
    shortcut = "j_shortcut" in active
    seen = [c for c in d["hand"] if c["facing"] == "front" and c["key"] != "m_stone"]
    unseen = d["deck"] + [c for c in d["hand"] if c["facing"] != "front"]
    left = max(1, len(unseen))

    def counts_suit(card, suit):
        return card["key"] != "m_stone" and (
            (card["key"] == "m_wild" and not card["debuff"])
            or card["suit"] == suit
            or (smeared and (card["suit"] in RED) == (suit in RED))
        )

    count, suited = max((sum(counts_suit(c, suit) for c in seen),
                          sum(counts_suit(c, suit) for c in unseen)) for suit in SUITS)
    ranks = {c["rank"] for c in seen}
    ready = straight_ready(ranks, need, shortcut)
    outs = set() if ready else {r for r in range(2, 15) if straight_ready(ranks | {r}, need, shortcut)}
    straight_outs = sum(c["key"] != "m_stone" and c["rank"] in outs for c in unseen)
    return count / 5, suited / left if count else 0., straight_outs / left, float(ready)



def facts_and_plays(state, worlds=3):
    """(facts, Fool target, actual forced-card mask, play masks, blind coverage, clear chance)."""
    d, facts = json.loads(state), np.zeros(N_FACTS, np.float32)
    held = [c for zone in ("hand", "deck", "discard") for c in d[zone]]  # whole deck: public, only its order is not
    kind, seal = Counter(c["key"] for c in held), Counter(c["seal"] for c in held)
    facts[:8] = [kind[k] / 8 for k in ENHANCED]
    facts[8:12] = [seal[s] / 8 for s in SEALS]
    facts[12] = sum(c["edition"] is not None for c in held) / 8
    facts[13] = len(held) / 52
    last = d["last_tarot_planet"]
    fool = FOOLS.index(last) + 1 if last in FOOLS else 0
    if d["state"] != "SELECTING_HAND":
        return facts, fool, 0, np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    forced = pl.mask_of(i for i, c in enumerate(d["hand"]) if c["highlighted"] and c["ability"]["forced_selection"])
    need = max(1.0, d["blind"]["chips"] - d["chips"])
    plays = pl.exact_plays([pl.native(state, f"SEE{k}") for k in range(worlds)])
    masks = np.array([pl.mask_of(c) for c in plays], np.int32)
    share, clear = (np.array([p[i] for p in plays.values()], np.float32) for i in (0, 1))
    share = np.clip(share / need, 0, 1)
    best = float(share.max(initial=0))
    facts[14:] = [1, best, float(clear.max(initial=0)), np.log1p(1 / max(best, 1e-3) / max(1, d["hands_left"])) / 4,
                  float((clear == 1).sum()) / max(1, len(clear)), d["hands_left"] / 4, d["discards_left"] / 4,
                  np.log10(need) / 6, *draw_features(d)]
    return facts, fool, forced, masks, share, clear


def look(args):
    rows = [r for p in args.graded for r in pl.load_positions(p)]
    pool = pl.StartPool()
    points = build_points(pool, rows, pl.edited)
    with ThreadPool(args.threads) as tp:
        got = tp.map(lambda p: facts_and_plays(pool._p.state_json(p)), points, chunksize=32)
    facts, fool, forced, *plays = zip(*got, strict=True)
    torch.save({"facts": torch.from_numpy(np.stack(facts)), "fool": torch.tensor(fool),
                "root_id": torch.from_numpy(root_keys(rows)), "forced": torch.tensor(forced, dtype=torch.int32),
                "feature_version": FEATURE_VERSION,
                "start": torch.tensor([0, *(len(m) for m in plays[0])]).cumsum(0),
                **{k: torch.from_numpy(np.concatenate(v)) for k, v in zip(("plays", "share", "clear"), plays, strict=True)}},
               args.out)
    print(json.dumps({"positions": len(rows), "with_a_hand": sum(len(m) > 0 for m in plays[0]), "plays": sum(map(len, plays[0]))}))


class Seen:
    """The stored looks of a prepared bank, padded per batch to its largest number of plays (-1 is no play)."""

    def __init__(self, paths, device, root_id):
        parts, self.device = [torch.load(p, weights_only=True, map_location="cpu") for p in paths], device
        if any(p.get("feature_version") != FEATURE_VERSION or "root_id" not in p or "forced" not in p for p in parts):
            raise ValueError("regenerate score previews for the current feature schema, root identifiers and forced cards")
        self.d = {k: torch.cat([p[k] for p in parts]) for k in ("facts", "fool", "forced", "plays", "share", "clear")}
        size = torch.cat([p["start"].diff() for p in parts])
        start = size.cumsum(0) - size
        keys = torch.cat([p["root_id"] for p in parts])
        if len(keys) != len(size) or len(self.d["facts"]) != len(size):
            raise ValueError("score-preview file is internally misaligned")
        lookup = defaultdict(deque)
        for i, k in enumerate(keys.tolist()):
            lookup[bytes(k)].append(i)
        indices = []
        for k in root_id.cpu().tolist():
            if not lookup.get(bytes(k)):
                raise ValueError("score previews do not contain the exact prepared root")
            indices.append(lookup[bytes(k)].popleft())
        indices = torch.tensor(indices, dtype=torch.long)
        self.size, self.start = size[indices], start[indices]
        for k in ("facts", "fool", "forced"):
            self.d[k] = self.d[k][indices]

    def __len__(self):
        return len(self.size)

    def batch(self, rows):
        size, k = self.size[rows], max(1, int(self.size[rows].max()))
        at = torch.arange(k).expand(len(rows), k)
        real = at < size[:, None]
        flat = (self.start[rows][:, None] + at)[real]
        out = {"facts": self.d["facts"][rows], "fool": self.d["fool"][rows], "forced": self.d["forced"][rows]}
        for name, empty in (("plays", -1), ("share", 0), ("clear", 0)):
            out[name] = torch.full((len(rows), k), empty, dtype=self.d[name].dtype)
            out[name][real] = self.d[name][flat]
        return {n: v.to(self.device) for n, v in out.items()}


def step_features(chosen, forced, plays, share, clear, play, toss):
    """What each next card, or stopping, leads to after `chosen` (B, P, 24): (B, P, 25, N_STEP).

    For a play: its score if it is played now, and the best one that can still be reached.
    For a discard: the best play among the cards that stay.
    """
    bit = 2 ** torch.arange(hs.MAX_HAND + 1, device=chosen.device, dtype=torch.int32)
    bit[-1] = 0  # stop adds no card
    have = (chosen.int() * bit[:-1]).sum(-1).int()
    then = (have[..., None] | bit)[..., None]                       # B, P, 25, 1
    m, real = plays[:, None, None, :], (plays >= 0)[:, None, None, :]
    full = then | forced[:, None, None, None]

    def best(on, value):
        return torch.where(on & real, value[:, None, None, :], 0.0).amax(-1)

    now, reach, stay = m == full, (m & full) == full, (m & then) == 0
    s0, c0, s1, c1 = best(now, share), best(now, clear), best(reach, share), best(reach, clear)
    s1, c1 = torch.cat([s1[..., :-1], s0[..., -1:]], -1), torch.cat([c1[..., :-1], c0[..., -1:]], -1)
    f = torch.stack([s0, c0, s1, c1, s0 - s0[..., -1:], c0 - c0[..., -1:], s1 - s1.amax(-1, True), c1 - c1.amax(-1, True)], -1)
    g = torch.stack([best(stay, share), best(stay, clear)], -1)
    return torch.cat([f * play[:, None, None, None], g * toss[:, None, None, None]], -1)


class Extras(nn.Module):
    """Two small additions to the policy's logits, both zero before training.

    blind=True is the control for a comparison: the same layers and weights with nothing to look at.
    """

    def __init__(self, d, n_actions, width=64, blind=False):
        super().__init__()
        self.blind, self.fool = blind, nn.Embedding(len(FOOLS) + 1, 8)
        self.act = nn.Sequential(nn.Linear(d + N_FACTS + 8, width), nn.GELU(), nn.Linear(width, n_actions))
        self.pick = nn.Sequential(nn.Linear(N_STEP + N_FACTS, width), nn.GELU(), nn.Linear(width, 1))
        for last in (self.act[2], self.pick[2]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def actions(self, readout, facts, fool):
        ro = readout[:, 0] if readout.dim() == 3 else readout
        if self.blind:
            facts, fool = torch.zeros_like(facts), torch.zeros_like(fool)
        return self.act(torch.cat([ro.float(), facts, self.fool(fool)], 1))

    def cards(self, step, facts):
        if self.blind:
            step, facts = torch.zeros_like(step), torch.zeros_like(facts)
        return self.pick(torch.cat([step, facts[:, None, None].expand(*step.shape[:3], -1)], -1)).squeeze(-1)

    def picks(self, seen, rows, picks, play, toss, steps=256):
        """The term of every pick of the recorded sequences `picks` (B, 5) at positions `rows` of the batch."""
        taken = nn.functional.one_hot(picks.clamp(min=0), hs.MAX_HAND).bool() & (picks >= 0)[..., None]
        chosen = torch.zeros_like(taken)
        chosen[:, 1:] = taken[:, :-1].cumsum(1) > 0
        out = []
        for part in torch.arange(len(rows), device=rows.device).split(steps):
            r = rows[part]
            step = step_features(chosen[part], seen["forced"][r], seen["plays"][r], seen["share"][r], seen["clear"][r],
                                 play[part], toss[part])
            out.append(self.cards(step, seen["facts"][r]))
        return torch.cat(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graded", type=Path, nargs="+", required=True, help="the files given to puzzle_train prepare")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    look(p.parse_args())


if __name__ == "__main__":
    main()
