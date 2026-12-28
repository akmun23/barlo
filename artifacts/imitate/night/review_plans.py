"""Whole shop plans against each other: everything bought and sold until something new is seen (reroll, pack, voucher, a card used) or the shop is left, in one go.
Single moves (review_shops.py) cannot find plans that are only good together, such as selling one joker for another. Positions: the first decision in a shop, in games of the best player.
Up to 14 plans drawn from the model (hot) race its own: 12 redrawn worlds each, 36 more for the best three, and the best one of those is measured in 64 others.
With WORLDS=16 every plan is only played on in that many worlds: many positions for a judge to learn from, no proof of a single one. Then also after a reroll or pack, and the packs themselves.
usage: review_plans.py OUT cpu|cuda PER_FILE DEEP FILES..."""

import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import review as R

L, lb, exact, S, N = R.L, R.lb, R.exact, R.S, R.N
FIRST, MORE, LAST, PLANS = 12, 36, 64, 14
WORLDS = int(os.environ.get("WORLDS", "0"))
PLAN_SCHEMA = "public-prefix-v2"
STAYS = np.array(
    [x.startswith(("BUY_", "SELL_")) and not x.startswith("BUY_USE") or x.startswith("REORDER") for x in N]
)  # after these the player knows no more than before


def key(plan):
    """Only identical ordered sequences are interchangeable; buys, sales and reorders can change later targets."""
    return tuple((int(a), tuple(p)) for a, p in plan)


def recorded_plan(moves, start, limit=24):
    """The actual ordered public plan, until the first action revealing new information.

    Never substitute a network's later greedy reconstruction for the source
    decision. An unfinished sequence cannot be used as an incumbent.
    """
    plan = []
    for row in moves[start : start + limit]:
        action = int(row[0])
        if not 0 <= action < len(STAYS):
            raise ValueError("recorded plan action outside actor ABI")
        plan.append((action, tuple(int(x) for x in row[1:] if x >= 0)))
        if not STAYS[action]:
            return tuple(plan)
    return None


class Plans(S.Scout):
    terminal_pairs = False
    terminal_progress = False  # optional exact terminal ante, no proxy

    def prefixes(self, tasks):
        """Record the full public input before every step in the proposal's reference world.

        A later redraw may show a different card, voucher, or joker. A positional
        selector from the reference world must never be forced on that state.
        """
        plans = list(dict.fromkeys((i, p) for i, p, _ in tasks))
        expected = {}
        for start in range(0, len(plans), self.n):
            job = plans[start : start + self.n]
            lanes = list(range(len(job)))
            bad = self.redraw([(i, L.world(self.rows[i], 0)) for i, _ in job], lanes)
            live = np.zeros(self.n, np.uint8)
            live[: len(job)] = 1
            live[bad] = 0
            on = np.flatnonzero(live)
            if len(on) and not all(self.verify(on, [job[k][0] for k in on])):
                raise ValueError("reference plan root differs from its public source")
            trace = [[] for _ in job]
            for step in range(max(len(p) for _, p in job)):
                on = np.flatnonzero(live)
                if not len(on):
                    break
                signatures = self.keys(on)
                hidden = self.concealed(on)
                act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
                for k, sig, concealed in zip(on, signatures, hidden, strict=True):
                    plan = job[k][1]
                    if step == len(plan) or (concealed and step > 0):
                        live[k] = 0
                        continue
                    trace[k].append(sig)
                    a, p = plan[step]
                    act[k], picks[k] = a, exact.pad_macro(a, p)
                on = np.flatnonzero(live)
                if not len(on):
                    break
                info = self.core.step_active(act, picks, live, *self.buf)
                for k in on:
                    if info["illegal"][k] or any(info[q][k] for q in L.BAD):
                        trace[k].clear()
                        live[k] = 0
                    elif info["terminated"][k]:
                        live[k] = 0
            expected.update((pair, tuple(t)) for pair, t in zip(job, trace, strict=True) if len(t) == len(pair[1]))
        return expected

    def planned_moves(self, job, step, live, expected, res, act, picks):
        planned = np.array([k for k in np.flatnonzero(live) if step[k] < len(job[k][1])], dtype=np.int64)
        if not len(planned):
            return planned
        for k, sig, hidden in zip(planned, self.keys(planned), self.concealed(planned), strict=True):
            prefix = expected.get(job[k][:2])
            if prefix is None or sig != prefix[step[k]] or (hidden and step[k] > 0):
                res[job[k]] = None
                live[k] = 0
                continue
            a, p = job[k][1][step[k]]
            act[k], picks[k] = a, exact.pad_macro(a, p)
        return planned

    @staticmethod
    def complete_plans(res):
        # Dropping only divergent worlds conditions the result on the outcome.
        # Do not qualify any arm whose fixed sequence failed on even one redraw.
        missing = {t[:2] for t, value in res.items() if value is None}
        return {t: None if t[:2] in missing else value for t, value in res.items()}

    @torch.no_grad()
    def draw(self, model, dev, jobs):
        """jobs: (root, heat); the moves up to and with the first one that shows something new."""
        out = []
        for s in range(0, len(jobs), self.n):
            job = jobs[s : s + self.n]
            bad = self.redraw([(i, L.world(self.rows[i], 0)) for i, _ in job], list(range(len(job))))
            live = np.zeros(self.n, np.uint8)
            live[: len(job)] = 1
            live[list(bad)] = 0
            plans = [[] for _ in job]
            whole = [False] * len(job)
            for _ in range(24):
                if not live.any():
                    break

                def node(k):
                    return (job[k][0], tuple(plans[k]))

                one = {}  # lanes of one decision that made the same moves so far stand at the same position: looked at once  # noqa: E731
                for k in np.flatnonzero(live):
                    one.setdefault(node(k), int(k))
                some = np.zeros_like(live)
                some[list(one.values())] = 1
                try:
                    on, b, packet = self.input_rows(some, snapshot=False)
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    gone = {node(int(x[0])) for x in e.details}
                    live[[k for k in np.flatnonzero(live) if node(k) in gone]] = 0
                    continue
                c = packet.device(dev, b[4])
                legal, spec = torch.from_numpy(b[2]).to(dev).bool(), torch.from_numpy(b[3]).to(dev).long()
                o = exact.successor_forward(
                    model,
                    torch.from_numpy(np.concatenate(b[:2], 1)).to(dev),
                    b[0],
                    c,
                    encoder_type=self.encoder,
                    amp=dev == "cuda",
                )
                act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
                row = {int(k): j for j, k in enumerate(on)}
                on = np.flatnonzero(live)
                at = np.array([row[one[node(k)]] for k in on])
                for h in {job[k][1] for k in on}:
                    w = np.flatnonzero([job[k][1] == h for k in on])
                    j = at[w]
                    r = torch.tensor(j, device=dev)
                    q = lambda v: tuple(q(y) for y in v) if isinstance(v, tuple) else v[r]  # noqa: E731
                    a, p, *_ = exact.macros(
                        model, q(tuple(o)), {n: q(v) for n, v in c.items()}, legal[r], spec[r], b[4][j], sample=h
                    )
                    act[on[w]], picks[on[w]] = a.cpu().numpy(), p.cpu().numpy()
                info = self.core.step_active(act, picks, live, *self.buf)
                for k in on:
                    plans[k].append((int(act[k]), tuple(int(x) for x in picks[k] if x >= 0)))
                    invalid = info["illegal"][k] or any(info[q][k] for q in L.BAD)
                    if invalid or not STAYS[act[k]] or not 3 <= self.buf[0][k, :10].argmax() <= 8:
                        live[k] = 0
                        whole[k] = not invalid  # the engine can leave the shop by itself
            out += [tuple(p) if ok else None for p, ok in zip(plans, whole)]
        return out

    @torch.no_grad()
    def outcomes(self, model, dev, tasks):
        """As in search_base.py, but the task begins with a whole plan."""
        expected = self.prefixes(tasks)
        res, queue, job, step = {}, iter(tasks), [None] * self.n, np.zeros(self.n, int)
        live, blinds = np.zeros(self.n, np.uint8), np.zeros(self.n, int)
        seen = [None] * self.n
        while True:
            fresh = {int(k): t for k, t in zip(np.flatnonzero(live == 0), queue)}
            for k, t in fresh.items():
                job[k] = t
                seen[k] = None
            if fresh:
                for k in self.redraw([(i, L.world(self.rows[i], w)) for i, _, w in fresh.values()], list(fresh)):
                    res[fresh.pop(k)] = None
                if not fresh and not live.any():
                    continue
                k = np.array(sorted(fresh), int)
                live[k], blinds[k], step[k] = 1, 0, 0
            if not live.any():
                return self.complete_plans(res)
            act, picks = np.full(self.n, -1, np.int32), np.full((self.n, exact.WIDTH), -1, np.int32)
            planned = self.planned_moves(job, step, live, expected, res, act, picks)
            going = live.copy()
            going[planned] = 0
            while going.any():
                try:
                    on, a, p = self.decide(model, dev, going)
                    act[on], picks[on] = a, p
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for k in {int(x[0]) for x in e.details}:
                        res[job[k]] = None
                        live[k] = going[k] = 0
            on = np.flatnonzero(live)
            if not len(on):
                continue
            info = self.core.step_active(act, picks, live, *self.buf)
            step[on] += 1
            assert not info["illegal"][on].any()
            blinds[on] += info["blinds"][on]
            for k in on:
                if any(info[q][k] for q in L.BAD):
                    res[job[k]] = None
                    live[k] = 0
            for k, (won, _) in exact.successor_terminal_status(info, live):
                win = float(won)
                outcome = (win if seen[k] is None else seen[k], win) if self.terminal_pairs else win
                if self.terminal_progress:
                    if not self.terminal_pairs:
                        raise ValueError("terminal progress requires paired terminal outcomes")
                    outcome = (*outcome, int(self.buf[0][k, 10]))
                res[job[k]] = outcome
                live[k] = 0
            target = 1 if self.terminal_pairs else self.deep
            due = (live.astype(bool) & (blinds >= target) & (self.buf[0][:, :10].argmax(1) == 3)).astype(np.uint8)
            if self.terminal_pairs:
                due &= np.array([v is None for v in seen], np.uint8)
            elif self.to_end:
                due.fill(0)
            while due.any():
                try:
                    for k, v in zip(*self.worth(model, dev, due), strict=True):
                        if self.terminal_pairs:
                            seen[k] = round(float(v), 4)
                        else:
                            res[job[k]] = round(float(v), 4)
                            live[k] = 0
                    break
                except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
                    for k in {int(x[0]) for x in e.details}:
                        res[job[k]] = None
                        live[k] = due[k] = 0


@torch.no_grad()
def positions(f, count, *, every=False):
    z = np.load(f)
    z = {k: z[k] for k in z.files}
    head = json.loads(str(z["head"]))
    rng = np.random.default_rng([int(pathlib.Path(f).stem), 21])
    source_sha = L.sha(f)
    actual = bool(head.get("training_tapes"))
    before, roots = {}, []
    off, M = np.r_[0, np.cumsum(z["n"])], z["moves"]

    def visit(on, g, t, core, buf, see):
        state = buf[0][on, :10].argmax(1)

        def new(q):
            return (
                state[q] == 3 and before.get(g[q], (0, 0))[0] == 2
                if not WORLDS
                else 3 <= state[q] <= 8 and not STAYS[before[g[q]][1]]
            )  # noqa: E731

        k = [q for q in range(len(on)) if new(q) and (every or rng.random() < (0.12 if WORLDS else 0.3))]
        for q in range(len(on)):
            before[g[q]] = int(state[q]), int(M[off[g[q]] + t[q]][0])
        if not k:
            return
        lanes = on[k]
        prints, scripts = core.policy_fingerprints(lanes, *buf), core.recorded_scripts([int(i) for i in lanes])
        for q, x, y in zip(k, scripts, prints):
            ob = buf[0][on[q]]
            seed = head["first"] + int(z["index"][g[q]])
            step = int(t[q])
            tape = M[off[g[q]] : off[g[q] + 1]]
            source_plan = recorded_plan(tape, step) if actual else None
            if actual and source_plan is None:
                continue
            roots.append(
                dict(
                    source_sha=source_sha,
                    source_step=step,
                    source_actor=head.get("model"),
                    source_native=head.get("native"),
                    incumbent="recorded_combined" if actual else "raw_network",
                    recorded_plan=source_plan,
                    deck=L.DECKS[seed % 15],
                    seed=seed,
                    source=pathlib.Path(f).stem,
                    why="plan",
                    at=L._count(x),
                    ante=int(ob[10]),
                    state=int(ob[:10].argmax()),
                    kind=S.KIND[int(ob[:10].argmax())],
                    cash=float(ob[12]),
                    action=0,
                    picks=[],
                    script=x,
                    fingerprint=[int(v) for v in y],
                    game_won=bool(z["won"][g[q]]),
                )
            )

    R.replay(z, head, range(len(z["n"])), visit)
    return roots if count is None else [roots[k] for k in rng.permutation(len(roots))[:count]]


def main():
    out, dev, count, deep, files = (
        pathlib.Path(sys.argv[1]),
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        sys.argv[5:],
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rec = exact.native_receipt_fields(exact.native_binary_sha(L.sim))
    model = L.network(rec, dev)
    a = Plans(320, rec, 5) if dev == "cuda" else Plans(96, rec)
    a.deep = deep
    torch.manual_seed(5)
    if dev == "cuda":
        a.encoder = lb.HalfPrecision
    else:
        from cpu_encoder import encoder

        a.encoder = encoder(model, "bf16", 1)
    a.corrected(model)
    existing = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    if any(r.get("plan_schema") != PLAN_SCHEMA for r in existing):
        raise ValueError("use a new output file for public-prefix evidence")
    have = {(r["root"]["seed"], r["root"]["at"]) for r in existing}
    begin, total, size = time.monotonic(), 0, 16 if dev == "cuda" else 6
    for f in files:
        while not pathlib.Path(f).exists():
            time.sleep(20)
        roots = [r for r in positions(f, count) if (r["seed"], r["at"]) not in have]
        print(f, len(roots), round(time.monotonic() - begin), "s", flush=True)
        for s in range(0, len(roots), size):
            part = roots[s : s + size]
            a.take(part)
            assert min(a.ids) >= 0
            jobs = [(i, h) for i in range(len(part)) for h in [0.01] + [1.0] * 16 + [2.0] * 16]
            plans = {
                i: {key(root["recorded_plan"]): key(root["recorded_plan"])}
                for i, root in enumerate(part)
                if root["recorded_plan"] is not None
            }
            for (i, h), p in zip(jobs, a.draw(model, dev, jobs)):
                if p is None:
                    continue
                if h == 0.01 and i not in plans:
                    plans[i] = {key(p): p}
                elif i in plans and len(plans[i]) <= (8 if WORLDS else PLANS):
                    plans[i].setdefault(key(p), p)
            plans = {i: list(v.values()) for i, v in plans.items() if len(v) > 1}
            mean = lambda i, p, w: L.gain([got[i, plans[i][0], x] for x in w], [got[i, p, x] for x in w])[0]  # noqa: E731
            if WORLDS:
                got = a.outcomes(model, dev, [(i, p, w) for i, v in plans.items() for p in v for w in range(WORLDS)])
                with out.open("a") as h:
                    h.writelines(
                        json.dumps(
                            dict(
                                plan_schema=PLAN_SCHEMA,
                                evidence_scope="raw_network_continuation_proxy_screen_only",
                                root=part[i],
                                screened=[[p, [got[i, p, w] for w in range(WORLDS)]] for p in v],
                            )
                        )
                        + "\n"
                        for i, v in plans.items()
                    )
                total += len(part)
                if s // size % 10 == 0:
                    print(total, round(time.monotonic() - begin), "s", flush=True)
                continue
            got = a.outcomes(model, dev, [(i, p, w) for i, v in plans.items() for p in v for w in range(FIRST)])
            some = {i: [v[0], *sorted(v[1:], key=lambda p: -mean(i, p, range(FIRST)))[:3]] for i, v in plans.items()}
            got.update(
                a.outcomes(
                    model, dev, [(i, p, w) for i, v in some.items() for p in v for w in range(FIRST, FIRST + MORE)]
                )
            )
            two = {i: [v[0], max(v[1:], key=lambda p: mean(i, p, range(FIRST + MORE)))] for i, v in some.items()}
            got.update(
                a.outcomes(
                    model,
                    dev,
                    [(i, p, w) for i, v in two.items() for p in v for w in range(FIRST + MORE, FIRST + MORE + LAST)],
                )
            )
            with out.open("a") as h:
                h.writelines(
                    json.dumps(
                        dict(
                            plan_schema=PLAN_SCHEMA,
                            evidence_scope="raw_network_continuation_proxy_screen_only",
                            root=part[i],
                            plans=v,
                            two=two[i],
                            names=[[N[m[0]] for m in p] for p in two[i]],
                            chosen=mean(i, two[i][1], range(FIRST + MORE)),
                            proof=L.gain(
                                *([got[i, p, w] for w in range(FIRST + MORE, FIRST + MORE + LAST)] for p in two[i])
                            ),
                            worlds=[[[got.get((i, p, w)) for w in range(FIRST + MORE + LAST)]] for p in v],
                        )
                    )
                    + "\n"
                    for i, v in plans.items()
                )
            total += len(part)
            if s // size % 4 == 0:
                print(total, round(time.monotonic() - begin), "s", flush=True)


if __name__ == "__main__":
    main()
