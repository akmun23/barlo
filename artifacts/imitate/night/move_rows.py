"""Encode measured native public arm packets directly using the frozen network.

Usage: move_rows.py OUT ARM-NPZ... . No dependency on retired training scripts.
"""

import argparse
import json
import zlib
from pathlib import Path

import moves
import numpy as np
import search_base as source
import torch


def encode(files, device):
    exact = source.exact
    receipt = exact.native_receipt_fields(exact.native_binary_sha(source.sim))
    model = source.network(receipt, device)
    states, features, arms, folds, decks, antes = [], [], [], [], [], []
    offset = 0
    with torch.inference_mode():
        for path in files:
            with np.load(path, allow_pickle=False) as z:
                rows = json.loads(str(z["rows"]))
                native = str(z["native"])
                arrays = [z[f"x{i}"] for i in range(len(z.files) - 2)]
            if native != receipt["native"] or len(arrays) != 16 or any(len(x) != len(rows) for x in arrays):
                raise ValueError(f"{path}: wrong native or incomplete packet")
            ids = [i for i, r in enumerate(rows) if r["group"] == "play" and r["arms"]]
            for start in range(0, len(ids), 48):
                ix = ids[start : start + 48]
                b = [a[ix] for a in arrays[:5]]
                packet = exact.Packet(*[a[ix] for a in arrays[5:]]).validate()
                exact.validate_specs(b[2], b[3], packet.zone_counts)
                c = packet.device(device, b[4])
                legal = torch.from_numpy(b[2]).to(device).bool()
                spec = torch.from_numpy(b[3]).to(device).long()
                x = torch.from_numpy(np.concatenate(b[:2], 1)).to(device)
                o = exact.successor_forward(model, x, b[0], c, amp=device == "cuda")
                view = moves.View(model, o, c, legal, spec, b[0], packet.plays, packet.values)
                r = [(j, m["ways"][0][0], m["ways"][0][1], m) for j, i in enumerate(ix) for m in rows[i]["arms"]]
                f = view.moves([a[0] for a in r], [a[1] for a in r], [a[2] for a in r], [a[3].get("after") for a in r])
                states.append(view.state.cpu().numpy().astype(np.float16))
                features.append(f.cpu().numpy().astype(np.float16))
                arms.extend((offset + j, m["own"], m["gain"], m["error"], m["n"]) for j, _, _, m in r)
                offset += len(ix)
                for i in ix:
                    row = rows[i]
                    folds.append(zlib.crc32(row["lineage"].encode()) % 5)
                    decks.append(row["deck"])
                    antes.append(row["ante"])
    if not states:
        raise ValueError("no eligible measured blind rows")
    return dict(
        state=np.concatenate(states),
        move=np.concatenate(features),
        arm=np.array(arms, np.float32),
        fold=np.array(folds),
        deck=np.array(decks),
        ante=np.array(antes),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    data = encode(a.files, a.device)
    with a.out.with_suffix(".part").open("wb") as f:
        np.savez(f, **data)
    a.out.with_suffix(".part").replace(a.out)
    print(len(data["state"]), len(data["arm"]), data["move"].shape, flush=True)


if __name__ == "__main__":
    main()
