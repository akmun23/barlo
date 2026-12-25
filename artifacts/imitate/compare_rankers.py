"""Paired actual Gold game evaluations of composable native research selectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from antezero_agent.env import DECKS, BalatroVecEnv
from blind_ranker import BlindRanker
from computed import load_policy
from fresh_eval import games, mh, sha, summary
from imitate import cool, gpu
from own_terminal_teacher import BASE, MODEL


def make(kind, path):
    inner = BlindRanker(str(BASE / "own_blind_ranker_extended_last.pt"))
    if kind == "discard":
        from discard_ranker import DiscardRanker

        return DiscardRanker(path, inner)
    if kind == "gate":
        from rescue_gate import RescueGate

        return RescueGate(path)
    if kind == "strategic":
        from opus_strategic_ranker import StrategicRanker

        return StrategicRanker(path, inner)
    return BlindRanker(path)


def pair(base, alt):
    x = {(r["deck"], r["seed"]): r for r in base}
    y = {(r["deck"], r["seed"]): r for r in alt}
    assert set(x) == set(y)
    assert all(r["terminated"] and not r["truncated"] for r in x.values())
    assert all(r["terminated"] and not r["truncated"] for r in y.values())

    def p(keys):
        return dict(
            base=sum(x[k]["won"] for k in keys),
            candidate=sum(y[k]["won"] for k in keys),
            gains=sum(y[k]["won"] and not x[k]["won"] for k in keys),
            harms=sum(x[k]["won"] and not y[k]["won"] for k in keys),
        )

    return dict(total=p(list(x)), by_deck={d: p([k for k in x if k[0] == d]) for d in DECKS})


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--kind", choices=("discard", "gate", "strategic", "blind"), required=True)
    q.add_argument("--ranker", required=True)
    q.add_argument("--games", type=int, default=900)
    q.add_argument("--seed-base", type=int, default=68250000000)
    q.add_argument("--slots", type=int, default=448)
    q.add_argument("--out", required=True)
    q.add_argument("--baseline")
    a = q.parse_args()
    if a.games % 15:
        raise ValueError("use equal deck counts")
    candidate = make(a.kind, a.ranker)
    if not getattr(candidate, "enabled", True):
        print(json.dumps(dict(disabled=True, ranker=a.ranker)), flush=True)
        return
    todo = [(DECKS[i % 15], a.seed_base + i // 15) for i in range(a.games)]
    probe = BalatroVecEnv(1, threads=1, **mh.options())
    model, _ = load_policy(str(MODEL), probe.groups, "cpu")
    probe.close()
    cool()
    torch.set_num_threads(2)
    dev = torch.device("cuda")
    original_path = str(BASE / "own_blind_ranker_extended_last.pt")
    if a.baseline:
        d = json.loads(Path(a.baseline).read_text())
        m = next(iter(d["policies"].values()))
        assert d["meta"]["seed_base"] == a.seed_base and d["meta"]["games"] == a.games
        assert d["meta"]["ranker_sha"] == sha(original_path)
        assert not d["meta"].get("dual_sort", False)
        assert m["sha"] == sha(MODEL)
        import antezero_sim

        native = next(Path(antezero_sim.__file__).parent.glob("*.so"))
        assert d["meta"]["native_sha"] == sha(native)
        base = m["rows"]
    else:
        with gpu():
            model.to(dev).eval()
            base = games(model, todo, dev, a.slots, ranker=BlindRanker(original_path))
            model.to("cpu")
            torch.cuda.empty_cache()
    with gpu():
        model.to(dev).eval()
        alt = games(model, todo, dev, a.slots, ranker=candidate)
    report = dict(
        kind=a.kind,
        path=a.ranker,
        ranker_sha=sha(a.ranker),
        seed_base=a.seed_base,
        paired=pair(base, alt),
        candidate=summary(alt),
        changed=candidate.changed,
        eligible=candidate.eligible,
        rows=alt,
    )
    dst = Path(a.out)
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(report))
    tmp.replace(dst)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
