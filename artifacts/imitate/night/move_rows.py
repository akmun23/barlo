"""For every move the searches tried in a blind: the network's own view of the cards or joker it is about, what the engine computes, and the measured gain.
usage: move_rows.py OUT FILES... (of arms.py)"""
import sys, zlib
import numpy as np, torch
sys.argv, OUT = [sys.argv[0], "/dev/null", "1", "1e-9", "1", *sys.argv[2:]], sys.argv[1]
src = open("artifacts/imitate/night/improve2.py").read(); exec(src[:src.index("def learn(ids):")])
sys.path.insert(0, "artifacts/imitate/night"); import moves
ids = np.array([i for i in np.flatnonzero(arms) if rows[i]["group"] == "play"]); P, A = [], []
with torch.no_grad():
    for s in range(0, len(ids), 48):
        b = ids[s:s + 48]; o, c, legal, spec, hctx = forward(old, b); see = moves.View(old, o, c, legal, spec, data[0][b], data[7][b], data[8][b])
        r = [(j, m["ways"][0][0], m["ways"][0][1], m) for j, i in enumerate(b) for m in rows[i]["arms"]]; f = see.moves([x[0] for x in r], [x[1] for x in r], [x[2] for x in r], [x[3].get("after") for x in r])
        P.append(see.state.cpu().numpy().astype(np.float16)); base = s
        for k, x in enumerate(r): A.append((base + x[0], x[3]["own"], x[3]["gain"], x[3]["error"], x[3]["n"]))
        F = f.cpu().numpy().astype(np.float16); M = [F] if s == 0 else M + [F]
np.savez(OUT, state=np.concatenate(P), move=np.concatenate(M), arm=np.array(A, np.float32), fold=np.array([zlib.crc32(rows[i]["lineage"].encode()) % 5 for i in ids]), deck=np.array([rows[i]["deck"] for i in ids]), ante=np.array([rows[i]["ante"] for i in ids])); print(len(ids), len(A), M[0].shape)
