"""Fit moves.Worth on measured gains and check it five-fold by line of play. ORDINARY positions decide; the other files help with weights HELP (one each, by commas).
usage: worth_fit.py OUT HELP STEPS ORDINARY LOST...   environment: MEMBERS, ONLY (kinds of move)"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "artifacts/imitate/night")
import moves

out, HELP, STEPS = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
files = [np.load(f) for f in sys.argv[4:]]
dev = "cuda"
t0 = time.time()
S = np.concatenate([z["state"] for z in files])
F = np.concatenate([z["move"] for z in files])
add = np.r_[0, np.cumsum([len(z["state"]) for z in files])]
A = np.concatenate([np.c_[z["arm"][:, :1] + a, z["arm"][:, 1:]] for z, a in zip(files, add)])
fold = np.concatenate([z["fold"] for z in files])
usual = np.arange(len(S)) < add[1]
S, F = (torch.from_numpy(np.nan_to_num(x)).to(dev) for x in (S, F))
pos = A[:, 0].astype(int)
own = np.full(len(S), -1)
i = np.flatnonzero(A[:, 1] == 1)
own[pos[i]] = i
alt = np.flatnonzero((A[:, 1] == 0) & (own[pos] >= 0))
kind = F[:, -23:-16].argmax(1).cpu().numpy()  # kinds stand before fifteen facts and the likelihood
ONLY = os.environ.get("ONLY")
alt = alt[np.isin(kind[alt], [int(x) for x in ONLY.split(",")])] if ONLY else alt
Y = torch.from_numpy(A[:, 2]).to(dev).float()
W = 1 / (A[:, 3] ** 2 + float(os.environ.get("SPREAD", ".1")) ** 2)
per = np.bincount(pos[alt], minlength=len(S))
W = W / W[alt].mean() * np.r_[1, HELP][np.searchsorted(add, pos, "right") - 1]


def stats(x, k):
    i = torch.randperm(len(x), device=dev)[:20000]
    m = x[i].float()
    return m.mean(0), m.std(0) + (0.02 if k else 0.05)


MS, DS = stats(S, 0)
MF, DF = stats(F, 1)


def fit(tr, seed):
    torch.manual_seed(seed)
    n = moves.Worth(S.shape[1], F.shape[1]).to(dev)
    n.ms, n.ds, n.mf, n.df = MS, DS, MF, DF
    o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=0.1)
    cum = torch.tensor(np.cumsum(W[tr]), device=dev)
    tr = torch.from_numpy(tr).to(dev)
    P, incumbent_rows = torch.from_numpy(pos).to(dev), torch.from_numpy(own).to(dev)
    for k in range(STEPS):
        for g in o.param_groups:
            g["lr"] = 1e-3 * min(1, (k + 1) / 100) * (1 - k / STEPS)
        j = tr[
            torch.searchsorted(cum, torch.rand(1024, device=dev, dtype=torch.float64) * cum[-1]).clamp(max=len(tr) - 1)
        ]
        p = P[j]
        s = S[p].float()
        s = s + 0
        d = n(s, F[j].float()) - n(s, F[incumbent_rows[p]].float())
        loss = 50 * torch.nn.functional.huber_loss(d, Y[j], delta=0.2)
        o.zero_grad()
        loss.backward()
        o.step()
    return n.eval()


@torch.no_grad()
def judge(n, j):
    j = torch.from_numpy(j).to(dev)
    p, w = torch.from_numpy(pos).to(dev)[j], torch.from_numpy(own).to(dev)
    return (
        torch.cat(
            [
                n(S[p[k : k + 8192]].float(), F[j[k : k + 8192]].float())
                - n(S[p[k : k + 8192]].float(), F[w[p[k : k + 8192]]].float())
                for k in range(0, len(j), 8192)
            ]
        )
        .cpu()
        .numpy()
    )


g = np.zeros(len(A))
for k in range(5):
    te = alt[fold[pos[alt]] == k]
    tr = alt[(fold[pos[alt]] != k) & (W[alt] > 0)]
    for s in range(2):
        g[te] += judge(fit(tr, s), te) / 2
y = A[:, 2]
print(add[1], "ordinary positions,", len(S) - add[1], "of lost blinds, weight", HELP, round(time.time() - t0), "s")
left = (S[:, -5].float() * 5).round().cpu().numpy()
for name, who in (
    ("ordinary", usual),
    ("ordinary last hand", usual & (left == 1)),
    ("ordinary more hands", usual & (left > 1)),
    *((f"file {k}", (np.arange(len(S)) >= add[k]) & (np.arange(len(S)) < add[k + 1])) for k in range(1, len(files))),
):
    if not who.any():
        continue
    a = alt[who[pos[alt]]]
    for ks in ((0,), (3,), (5,), tuple(range(7))) if not ONLY else (tuple(range(7)),):
        q = a[np.isin(kind[a], ks)]
        if not len(q):
            continue
        o = q[np.lexsort((-g[q], pos[q]))]
        b = o[np.r_[True, np.diff(pos[o]) > 0]]
        line = []
        for t in (0.01, 0.02, 0.04, 0.08):
            s = b[g[b] > t]
            line.append(
                f"> {t}: {len(s)} judged {100 * g[s].mean() if len(s) else 0:.1f} real {100 * y[s].mean() if len(s) else 0:.1f} +- {100 * y[s].std() / max(1, len(s)) ** 0.5:.1f}, {100 * y[s].sum() / who.sum():.2f} a position"
            )
        print(name, "to", "any" if len(ks) > 1 else moves.KINDS[ks[0]], "|", " | ".join(line))
nets = [fit(alt[W[alt] > 0], 10 + s).cpu().state_dict() for s in range(int(os.environ.get("MEMBERS", "3")))]
torch.save(dict(nets=nets, s=S.shape[1], f=F.shape[1], positions=len(S), help=HELP), out)
