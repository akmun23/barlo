"""Reward still to come at every expert decision, with the training reward of our environment."""

import experiment_multihorizon as mh
import imitate as im
import numpy as np
from antezero_agent.env import BalatroVecEnv, StartPool

G = im.Games()
N = len(G.k)
L = 1000
out = np.zeros(len(G.acts), np.float32)
done = np.zeros(N, bool)
print({k: v for k, v in mh.options().items() if "reward" in k})
env = BalatroVecEnv(L, threads=4, **mh.options())
core, pool = env._core, StartPool()
buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
todo, live, at, end = iter(range(N)), np.zeros(L, np.uint8), np.zeros(L, int), np.zeros(L, int)


def start(free):
    f = np.zeros(L, np.uint8)
    live[free] = 0
    for i, g in zip(free, todo):
        env.set_start(int(i), pool, pool.add(G.head[G.k[g]], [0])[0], reseed=False)
        at[i], end[i], f[i] = G.at[g], G.at[g + 1], 1
    live[f == 1] = 1
    if f.any():
        core.reset_active(np.zeros(L, np.uint64), f, *buf)


start(np.arange(L))
while live.any():
    on = np.flatnonzero(live)
    a, p = np.full(L, -1, np.int32), np.full((L, 5), -1, np.int32)
    a[on], p[on] = G.acts[at[on], 0], G.acts[at[on], 1:]
    info = core.step_active(a, p, live, *buf)
    out[at[on]] = info["reward"][on]
    at[on] += 1
    start(on[at[on] >= end[on]])
for g in range(N):
    s = slice(G.at[g], G.at[g + 1])
    out[s] = np.cumsum(out[s][::-1])[::-1]
first = out[G.at[:-1]]
print(
    "return of won games",
    first[G.won].mean().round(2),
    first[G.won].min(),
    first[G.won].max(),
    "lost",
    first[~G.won].mean().round(2),
    first[~G.won].min(),
    first[~G.won].max(),
    "all",
    out.min(),
    out.max(),
)
np.save("artifacts/imitate/returns.npy", out)
