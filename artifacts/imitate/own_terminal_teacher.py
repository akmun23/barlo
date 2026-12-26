"""Paired terminal rollouts of our own policy, from verified public strategic roots.

No external demonstrations. Discovery and confirmation use different future worlds.
All branches use the same local continuation policy, and a timeout is never a loss.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import experiment_multihorizon as mh
import numpy as np
import torch
from antezero_agent.env import ACTIONS, DECKS, BalatroVecEnv, StartPool
from computed import Buffers, forward, greedy, load_policy, on_device
from imitate import cool, gpu
from puzzle_rollout_compute import action_logp
from puzzle_snapshots import checkpoint_plan

BASE = Path("artifacts/imitate")
MODEL = BASE / "b_25_last.pt"


def roots(n, seed):
    data = [json.loads(x) for x in gzip.open(BASE / "own_harvest_69000.jsonl.gz", "rt")]
    rng = np.random.default_rng(seed)
    buckets = {}
    for ep in data:
        if not ep["outcome"]["terminated"]:
            continue
        for r in ep["roots"]:
            if r["picks"]:
                continue
            buckets.setdefault((r["deck"], r["ante"], r["family"]), []).append(r)
    keys = [(d, a, f) for d in DECKS for a in range(1, 9) for f in ("blind", "shop")]
    # Round-robin across all decks and ante strata; independent source game per root.
    keys = [keys[i] for i in rng.permutation(len(keys))]
    used, out = set(), []
    for key in keys:
        for i in rng.permutation(len(buckets.get(key, []))):
            r = buckets[key][i]
            identity = (r["deck"], r["seed"])
            if identity not in used:
                out.append(r)
                used.add(identity)
                break
        if len(out) >= n:
            break
    return out


def action_index(arm):
    return arm if isinstance(arm, int) else arm[0]


def action_cards(arm):
    return () if isinstance(arm, int) else arm[1]


class Native:
    def __init__(self, rows, slots, threads=6):
        self.rows = rows
        self.pool = StartPool()
        self.ids = [-1] * len(rows)
        for script, req in checkpoint_plan(rows):
            counts = sorted({c for _, c in req})
            ids = dict(zip(counts, self.pool.add(script, counts), strict=True))
            for i, count in req:
                self.ids[i] = ids[count]
        self.env = BalatroVecEnv(slots, threads=threads, **self.options())
        self.core = self.env._core
        self.buf = (self.env._obs, self.env._sel, self.env._masks, self.env._specs, self.env._hctx)
        self.computed = self.computed_buffers(slots)
        self.n = slots
        self.public_computed = {}

    def options(self):
        return mh.options()

    def computed_buffers(self, slots):
        return Buffers(self.core, slots)

    def reset(self, requests, reseed, lanes=None):
        active = np.zeros(self.n, np.uint8)
        seeds = np.zeros(self.n, np.uint64)
        lanes = range(len(requests)) if lanes is None else list(lanes)
        if (
            len(lanes) != len(requests)
            or len(set(lanes)) != len(lanes)
            or any(not 0 <= lane < self.n for lane in lanes)
        ):
            raise ValueError("bad native reset lane allocation")
        for lane, (r, seed) in zip(lanes, requests, strict=True):
            if self.ids[r] < 0:
                raise ValueError("unreplayable root")
            self.env.set_start(int(lane), self.pool, self.ids[r], reseed)
            active[lane] = 1
            seeds[lane] = seed
        self.core.reset_active(seeds, active, *self.buf)
        return active

    def input_rows(self, active):
        on = np.flatnonzero(active)
        return on, [a[on] for a in self.buf], self.computed.rows(active, on)

    def verify(self, on, r):
        fingerprints = self.core.policy_fingerprints(np.asarray(on, np.int64), *self.buf)
        return [list(fp) == self.rows[i]["fingerprint"] for fp, i in zip(fingerprints, r, strict=True)]

    @torch.no_grad()
    def shortlist(self, model, dev):
        res = {}
        for start in range(0, len(self.rows), self.n):
            inds = [i for i in range(start, min(start + self.n, len(self.rows))) if self.ids[i] >= 0]
            if not inds:
                continue
            active = self.reset([(i, 69_991_000_000) for i in inds], False)
            on, b, comp = self.input_rows(active)
            ok = self.verify(on, inds)
            obs, sel, mask, spec, hctx = b
            x = torch.from_numpy(np.concatenate([obs, sel], 1)).to(dev)
            legal = torch.from_numpy(mask).to(dev).bool()
            c = on_device(dev, comp, hctx)
            o = forward(model, x, obs, c, amp=False)
            scores = action_logp(model, o[0], o[3].float(), legal).cpu().numpy()
            vmap = model.sel_vmap.cpu().numpy()
            for j, i in enumerate(inds):
                if not ok[j]:
                    continue
                incumbent = self.rows[i]["action"]
                allowed = [int(a) for a in np.flatnonzero(mask[j]) if vmap[a] < 0 or spec[j, vmap[a], 1] < 0]
                if incumbent not in allowed:
                    continue
                ranked = sorted(allowed, key=lambda a: scores[j, a], reverse=True)
                # Retain high-policy candidates plus the structurally different exit/select action.
                exits = [a for a in ranked if ACTIONS[a] in ("SELECT_BLIND", "SKIP_BLIND", "END_SHOP")]
                candidates = list(dict.fromkeys([incumbent] + exits + ranked[:3]))[:4]
                if len(candidates) > 1:
                    res[i] = candidates
                    self.public_computed[i] = tuple(arr[j].copy() for arr in comp)
        return res

    @torch.no_grad()
    def grade(self, model, dev, tasks, trace=None):
        # A task is (root, candidate, shared future-seed).
        results = {}
        for start in range(0, len(tasks), self.n):
            batch = tasks[start : start + self.n]
            active = self.reset([(i, s) for i, _, s in batch], True)
            on, b, comp = self.input_rows(active)
            valid = self.verify(on, [i for i, _, _ in batch])
            # Hidden resampling must not change ANY computed actor observation either.
            for j, (i, a, s) in enumerate(batch):
                if (
                    not valid[j]
                    or not b[2][j, action_index(a)]
                    or not all(
                        np.array_equal(arr[j], ref) for arr, ref in zip(comp, self.public_computed[i], strict=True)
                    )
                ):
                    active[j] = 0
                    results[i, a, s] = None
            first = True
            steps = 0
            while active.any():
                on = np.flatnonzero(active)
                act = np.full(self.n, -1, np.int32)
                picks = np.full((self.n, 5), -1, np.int32)
                if first:
                    act[on] = [action_index(batch[j][1]) for j in on]
                    for j in on:
                        cards = action_cards(batch[j][1])
                        picks[j, : len(cards)] = cards
                else:
                    comp = self.computed.rows(active, on)
                    if getattr(self, "ranker", None) is None:
                        act[on], picks[on] = greedy([model], dev, *(a[on] for a in self.buf), comp)
                    else:
                        decks = [DECKS.index(self.rows[batch[j][0]]["deck"]) for j in on]
                        if hasattr(self.ranker, "native_context"):
                            self.ranker.native_context(self.core, on)
                        act[on], picks[on] = self.ranker.act(model, dev, *(a[on] for a in self.buf), comp, decks)
                if trace is not None:
                    for j in on:
                        trace(batch[j], int(act[j]), tuple(int(k) for k in picks[j] if k >= 0))
                info = self.core.step_active(act, picks, active, *self.buf)
                bad = on[info["illegal"][on].astype(bool)]
                if len(bad):
                    if not first:
                        raise RuntimeError("continuation proposed illegal action")
                    for j in bad:
                        results[batch[j]] = None
                    active[bad] = 0
                    on = on[~info["illegal"][on].astype(bool)]
                over = on[(info["terminated"] | info["truncated"])[on].astype(bool)]
                for lane in over:
                    i, a, s = batch[lane]
                    results[i, a, s] = (
                        [bool(info["won"][lane]), int(info["ante"][lane])] if info["terminated"][lane] else None
                    )
                active[over] = 0
                first = False
                steps += 1
                if steps > 10000:
                    raise RuntimeError("native termination bound did not trigger")
            print(json.dumps(dict(progress=min(start + self.n, len(tasks)), total=len(tasks))), flush=True)
        return results

    @torch.no_grad()
    def grade_refill(self, model, dev, tasks, trace=None):
        """One deterministic <=4*n task window, refilling completed lanes.

        The caller journals the whole window atomically; interrupted work is
        discarded and starts at the identical window boundary on resume.
        Every newly sampled root is independently verified before its forced
        ordered macro, including all computed actor observations.
        """
        if len(tasks) > 4 * self.n or len(set(tasks)) != len(tasks):
            raise ValueError("invalid refill task window")
        live = np.zeros(self.n, np.uint8)
        jobs = np.full(self.n, -1, np.int64)
        steps = np.zeros(self.n, np.int64)
        cursor, results = 0, {}
        act = np.full(self.n, -1, np.int32)
        picks = np.full((self.n, 5), -1, np.int32)
        while live.any() or cursor < len(tasks):
            first = np.zeros(self.n, bool)
            refill = np.flatnonzero(~live.astype(bool))[: len(tasks) - cursor]
            if len(refill):
                batch = tasks[cursor : cursor + len(refill)]
                jobs[refill] = np.arange(cursor, cursor + len(refill))
                cursor += len(refill)
                steps[refill] = 0
                reset = self.reset([(i, s) for i, _, s in batch], True, lanes=refill)
                on, b, comp = self.input_rows(reset)
                if not np.array_equal(on, refill):
                    raise RuntimeError("native refill rows changed order")
                valid = self.verify(on, [i for i, _, _ in batch])
                for j, lane in enumerate(refill):
                    i, a, s = batch[j]
                    if (
                        not valid[j]
                        or not b[2][j, action_index(a)]
                        or not all(
                            np.array_equal(arr[j], ref) for arr, ref in zip(comp, self.public_computed[i], strict=True)
                        )
                    ):
                        results[i, a, s] = None
                    else:
                        live[lane] = 1
                        first[lane] = True
            on = np.flatnonzero(live)
            if not len(on):
                continue
            act.fill(-1)
            picks.fill(-1)
            for lane in on[first[on]]:
                _, a, _ = tasks[jobs[lane]]
                act[lane] = action_index(a)
                cards = action_cards(a)
                picks[lane, : len(cards)] = cards
            continuing = live.copy()
            continuing[first] = 0
            go = np.flatnonzero(continuing)
            if len(go):
                comp = self.computed.rows(continuing, go)
                ranker = getattr(self, "ranker", None)
                if ranker is None:
                    act[go], picks[go] = greedy([model], dev, *(a[go] for a in self.buf), comp)
                else:
                    decks = [DECKS.index(self.rows[tasks[jobs[j]][0]]["deck"]) for j in go]
                    if hasattr(ranker, "native_context"):
                        ranker.native_context(self.core, go)
                    act[go], picks[go] = ranker.act(model, dev, *(a[go] for a in self.buf), comp, decks)
            if trace is not None:
                for j in on:
                    trace(tasks[jobs[j]], int(act[j]), tuple(int(k) for k in picks[j] if k >= 0))
            info = self.core.step_active(act, picks, live, *self.buf)
            steps[on] += 1
            for lane in on[info["illegal"][on].astype(bool)]:
                if not first[lane]:
                    raise RuntimeError("continuation proposed illegal action")
                results[tasks[jobs[lane]]] = None
                live[lane] = 0
            on = np.flatnonzero(live)
            for lane in on[(info["terminated"] | info["truncated"])[on].astype(bool)]:
                results[tasks[jobs[lane]]] = (
                    [bool(info["won"][lane]), int(info["ante"][lane])] if info["terminated"][lane] else None
                )
                live[lane] = 0
            if np.any(steps > 10000):
                raise RuntimeError("native termination bound did not trigger")
        if set(results) != set(tasks):
            raise RuntimeError("refill window did not account for every task")
        return results

    def close(self):
        self.env.close()


def successor_terminal_status(info, active):
    """An exact complete batch or an explicit failure, never a fake loss."""
    if active.ndim != 1 or active.dtype != np.uint8 or not np.isin(active,(0,1)).all():
        raise ValueError("successor terminal active lanes malformed")
    live = np.flatnonzero(active)

    def column(name):
        if name not in info or np.asarray(info[name]).shape != active.shape:
            raise ValueError(f"successor terminal status missing/malformed: {name}")
        return np.asarray(info[name])[live]
    for name in ("illegal", "capacity_overflow", "unsupported_public_evidence", "truncated"):
        v = column(name)
        if not np.isin(v, (0, 1)).all() or v.any():
            raise ValueError(f"successor terminal batch invalid: {name}")
    terminated, won = column("terminated"), column("won")
    ante = column("ante")
    if not np.isin(terminated, (0,1)).all() or not np.isin(won,(0,1)).all() or (won.astype(bool) & ~terminated.astype(bool)).any():
        raise ValueError("successor terminal status contradictory")
    done = terminated.astype(bool)
    if not np.issubdtype(ante.dtype, np.integer) or not np.isin(ante[done], np.arange(0,10)).all():
        raise ValueError("successor invalid terminal ante")
    return [(int(lane), [bool(w), int(a)]) for lane,w,a in zip(live[done],won[done],ante[done],strict=True)]


def require_no_dead_end(info,active):
    dead=np.asarray(info.get("dead_end"))
    if dead.shape!=active.shape or not np.isin(dead[active.astype(bool)],(0,1)).all() or dead[active.astype(bool)].any():
        raise ValueError("simulator dead-end unavailable, never terminal loss")


class SuccessorReplayNative(Native):
    """Shared exact public replay/transition core; no continuation policy."""

    def __init__(self, rows, slots, *, receipt, threads=2):
        import antezero_sim as sim
        from harvest_coverage import require_v3_actor_contract
        from label_journal import sha
        from successor_actor import CANONICAL_ACTIONS, CANONICAL_SELECTORS, validate_native

        require_v3_actor_contract()
        validate_native(sim, CANONICAL_ACTIONS, CANONICAL_SELECTORS, receipt, sha(next(Path(sim.__file__).parent.glob("*.so"))))
        self.receipt = json.loads(json.dumps(receipt))
        super().__init__(rows, slots, threads)
        if self.env._cards.shape != (slots,24) or tuple(self.env.actions) != CANONICAL_ACTIONS or tuple(self.env.sel_verbs) != CANONICAL_SELECTORS:
            self.close()
            raise ValueError("successor terminal env actor contract differs")

    def options(self):
        from successor_actor import exact_options
        return exact_options(mh.options())

    def computed_buffers(self, slots):
        from successor_actor import Buffers as ExactBuffers
        return ExactBuffers(self.core, slots)

    def verify_packet(self, active, root_ids):
        on, b, packet = self.input_rows(active)
        if len(on) != len(root_ids) or not all(self.verify(on, root_ids)):
            raise ValueError("successor terminal replayed public root differs")
        for j,i in enumerate(root_ids):
            if i not in self.public_computed or not all(np.array_equal(z[j],ref) for z,ref in zip(packet.arrays(),self.public_computed[i],strict=True)):
                raise ValueError("successor terminal public packet differs after reset/reseed")
        return on,b,packet

    def forced_arms(self, active, tasks):
        from successor_actor import WIDTH, pad_macro
        act = np.full(self.n,-1,np.int32)
        picks = np.full((self.n,WIDTH),-1,np.int32)
        for lane,task in zip(np.flatnonzero(active),tasks,strict=True):
            arm=task[1]
            act[lane]=action_index(arm)
            picks[lane]=pad_macro(action_index(arm),action_cards(arm))
        return act,picks

    def checked_info(self, active, act, picks, packet):
        from successor_actor import decision_disposition
        on=np.flatnonzero(active)
        disp=decision_disposition(self.buf[2][on],self.buf[3][on],self.buf[4][on],packet.zone_counts,act[on],picks[on])
        return self.core.step_active(act,picks,active,*self.buf),disp

    def checked_step(self, active, act, picks, packet):
        info,_=self.checked_info(active,act,picks,packet)
        return successor_terminal_status(info,active)

    def preflight_arms(self, arms):
        tasks=[(i,a) for i,cs in arms.items() for a in cs]
        if len(set(tasks))!=len(tasks):
            raise ValueError("successor duplicate preflight arm")
        for start in range(0,len(tasks),self.n):
            batch=tasks[start:start+self.n]
            active=self.reset([(i,0) for i,_ in batch],False)
            _,_,packet=self.verify_packet(active,[i for i,_ in batch])
            self.checked_step(active,*self.forced_arms(active,batch),packet)
        return set(tasks)

    def _grade_tasks(self, tasks, choose, trace=None, *, terminal_trace=None):
        from successor_actor import WIDTH
        if len(set(tasks)) != len(tasks) or not tasks:
            raise ValueError("successor terminal invalid task batch")
        results={}
        for start in range(0,len(tasks),self.n):
            batch=tasks[start:start+self.n]
            active=self.reset([(i,s) for i,_,s in batch],True)
            on,b,packet=self.verify_packet(active,[i for i,_,_ in batch])
            act,picks=self.forced_arms(active,batch)
            for _ in range(10001):
                if trace is not None:
                    for lane in on:
                        trace(batch[lane],int(act[lane]),tuple(int(p) for p in picks[lane] if p>=0))
                done=self.checked_step(active,act,picks,packet)
                for lane,outcome in done:
                    results[batch[lane]]=outcome
                    if terminal_trace is not None:
                        terminal_trace(batch[lane],lane)
                    active[lane]=0
                if not active.any():
                    break
                on,b,packet=self.input_rows(active)
                a,p=choose(b,packet,[batch[lane] for lane in on])
                if a.shape!=(len(on),) or p.shape!=(len(on),WIDTH) or a.dtype!=np.int32 or p.dtype!=np.int32:
                    raise ValueError("successor continuation action contract differs")
                act=np.full(self.n,-1,np.int32)
                picks=np.full((self.n,WIDTH),-1,np.int32)
                act[on]=a
                picks[on]=p
            else:
                raise ValueError("successor terminal continuation exceeded bound")
        if set(results)!=set(tasks):
            raise ValueError("successor terminal incomplete batch")
        return results

    def grade_refill(self, *args, **kwargs):
        raise ValueError("successor refill scheduler not qualified")


class SuccessorNative(SuccessorReplayNative):
    """Exact learned continuation; unchanged checkpoint-based route."""

    def __init__(self, rows, slots, *, receipt, model_path, threads=2):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ValueError("successor terminal checkpoint absent")
        super().__init__(rows,slots,receipt=receipt,threads=threads)

    @torch.no_grad()
    def grade(self, model, dev, tasks, trace=None):
        from successor_actor import actor, validate_model_mapping
        validate_model_mapping(model)

        def choose(b,packet,live_tasks):
            a,p,*_=actor(model,dev,*b,packet)
            return a.detach().cpu().numpy().astype(np.int32),p.detach().cpu().numpy().astype(np.int32)

        return self._grade_tasks(tasks,choose,trace)


class BootstrapNative(SuccessorReplayNative):
    """No learned checkpoint. Actual admission remains independently gated."""

    def __init__(self, rows, slots, *, receipt, policy_receipt, episodes, config, threads=2):
        # Never construct an environment on unqualified native/public ABI.
        from harvest_coverage import require_v3_actor_contract
        from mechanic_evidence import verify_native_source
        from successor_bootstrap_receipt import policy_module
        from successor_journal import require_active_bootstrap_policy
        require_v3_actor_contract()
        require_active_bootstrap_policy(policy_receipt["policy_kind"])
        self.policy_module=policy_module(policy_receipt["policy_kind"])
        self.policy_module.validate_identity(receipt["native"],config,policy_receipt)
        if not rows or len(episodes)!=len(rows):
            raise ValueError("bootstrap exact source episode set missing")
        super().__init__(rows,slots,receipt=receipt,threads=threads)
        try:
            self.policy_receipt=json.loads(json.dumps(policy_receipt))
            self.config=config
            for i,episode in enumerate(episodes):
                verify_native_source(self,i,episode)
        except BaseException:
            self.close()
            raise

    def checked_step(self, active, act, picks, packet):
        info,_=self.checked_info(active,act,picks,packet)
        done=successor_terminal_status(info,active)
        require_no_dead_end(info,active)
        lanes=np.flatnonzero(active).tolist()
        flags=np.asarray(info.get("approximate_rng_order"))
        exact=np.asarray(self.core.hypothetical_rng_order_approximations(lanes))
        if flags.shape!=active.shape or flags.dtype!=np.bool_ or exact.shape!=(len(lanes),) or exact.dtype!=np.bool_ or not np.array_equal(flags[lanes],exact):
            raise ValueError("bootstrap approximate RNG-order provenance differs")
        self._approximate_rng_order=flags.copy()
        return done

    def grade(self,tasks,trace=None,*,evidence_trace,approximation_trace,generation):
        from harvest_coverage import require_v3_actor_contract
        from successor_bootstrap_teacher import record_selection
        from successor_journal import (
            _bootstrap,
            _require_bootstrap_cohort,
            digest,
            require_active_bootstrap_policy,
            require_bootstrap_approximation,
            require_bootstrap_purpose,
        )
        require_v3_actor_contract()
        _require_bootstrap_cohort(generation)
        require_active_bootstrap_policy(generation["policy_kind"])
        require_bootstrap_purpose(generation["purpose"])
        require_bootstrap_approximation(generation)
        if not _bootstrap(generation) or generation["policy_receipt_sha"]!=digest(self.policy_receipt) or generation["actor_receipt_sha"]!=digest(self.receipt):
            raise ValueError("bootstrap label-quality generation differs")
        if generation["policy_kind"]!=self.policy_receipt["policy_kind"]:
            raise ValueError("bootstrap continuation policy kind differs")
        self.policy_module.validate_identity(self.receipt["native"],self.config,self.policy_receipt)
        if not callable(evidence_trace) or not callable(approximation_trace):
            raise ValueError("bootstrap continuation evidence sink required")

        def select(b,packet,live_tasks):
            a,p,decisions=self.policy_module.choose(*b,packet,self.config)
            # Unresolved alternatives are not demonstrated bad. Preserve the
            # selected heuristic's actual observed terminal result only.
            record_selection(live_tasks,a,p,decisions,evidence_trace)
            return a,p

        return self._grade_tasks(tasks,select,trace,terminal_trace=lambda task,lane:approximation_trace(task,bool(self._approximate_rng_order[lane])))


def worlds(i, stage, n):
    return [72_000_000_000 + stage * 100_000_000 + i * 100 + k for k in range(n)]


def score(rows, i, a, seeds):
    return [rows.get((i, a, s)) for s in seeds]


def choose_confirm(discovery, candidates, n):
    out = {}
    for i, arms in candidates.items():
        w = worlds(i, 0, n)
        vals = [score(discovery, i, a, w) for a in arms]
        if any(any(x is None for x in r) for r in vals):
            continue
        # Terminal clears are primary; do not promote a non-winning arm only for a later ante.
        wins = [sum(x[0] for x in r) for r in vals]
        j = int(np.argmax(wins))
        if wins[j] > wins[0]:
            out[i] = [arms[0], arms[j]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, default=120)
    p.add_argument("--discovery", type=int, default=4)
    p.add_argument("--confirm", type=int, default=8)
    p.add_argument("--slots", type=int, default=384)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--out", default=str(BASE / "own_terminal_teacher.json"))
    args = p.parse_args()
    t0 = time.monotonic()
    selected = roots(args.roots, args.seed)
    native = Native(selected, args.slots)
    dev = torch.device("cuda")
    cool()
    torch.set_num_threads(2)
    with gpu():
        model, _ = load_policy(str(MODEL), native.env.groups, str(dev))
        model.eval()
        arms = native.shortlist(model, dev)
        print(json.dumps(dict(roots=len(selected), eligible=len(arms), arms=sum(map(len, arms.values())))), flush=True)
        todo = [(i, a, w) for i, choices in arms.items() for w in worlds(i, 0, args.discovery) for a in choices]
        discovery = native.grade(model, dev, todo)
        finalist = choose_confirm(discovery, arms, args.discovery)
        todo = [(i, a, w) for i, choices in finalist.items() for w in worlds(i, 1, args.confirm) for a in choices]
        confirmation = native.grade(model, dev, todo)
    native.close()
    report = []
    for i, cs in finalist.items():
        s = worlds(i, 1, args.confirm)
        x, y = [score(confirmation, i, a, s) for a in cs]
        if any(v is None for v in x + y):
            continue
        plus = sum(b[0] and not a[0] for a, b in zip(x, y, strict=True))
        minus = sum(a[0] and not b[0] for a, b in zip(x, y, strict=True))
        report.append(
            dict(
                root=selected[i],
                actions=cs,
                names=[ACTIONS[a] for a in cs],
                discovery=[score(discovery, i, a, worlds(i, 0, args.discovery)) for a in cs],
                confirmation=[x, y],
                plus=plus,
                minus=minus,
            )
        )
    out = dict(
        args=vars(args),
        selected=len(selected),
        eligible=len(arms),
        finalists=len(finalist),
        confirmed=len(report),
        gains=sum(r["plus"] for r in report),
        harms=sum(r["minus"] for r in report),
        seconds=time.monotonic() - t0,
        roots=report,
    )
    dest = Path(args.out)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(dest)
    print(json.dumps({k: v for k, v in out.items() if k != "roots"}), flush=True)


if __name__ == "__main__":
    main()
