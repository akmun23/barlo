"""Terminal-win PPO and paired Gold evaluation with the qualified successor actor."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
import time
from array import array
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

import antezero_sim
import numpy as np
import paired_fp32_eval as panels
import puzzle_bank as bank
import successor_actor as exact
import torch
from antezero_agent.env import DECKS
from label_batch import numpy_moves
from own_terminal_teacher import SuccessorNative
from successor_native_canary import require_actor_contract, successor_terminal_status


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def qualified_receipt():
    (binary,) = Path(antezero_sim.__file__).parent.glob("*.so")
    receipt = exact.native_receipt_fields(digest(binary))
    require_actor_contract(receipt)
    return receipt


class Starts:
    """Only cell-to-offset lists and game identities stay resident."""

    def __init__(self, roots, spool, refused=()):
        self.refused = set(refused)
        self.spool = spool
        self.offsets = defaultdict(lambda: array("Q"))
        self.headers = {}
        for offset, root in bank.indexed(roots, spool):
            header = root["script"].split("\n", 1)[0].split()
            group = self.headers.setdefault(root["seed"], header[1])
            if header != ["seed", group, "deck", root["deck"], "stake", "8"]:
                raise ValueError("bank game header differs")
            if offset in self.refused:
                continue
            for cell in root["cells"]:
                self.offsets[cell].append(offset)
        if not self.headers:
            raise ValueError("no bank decisions")

    def reject(self, root):
        # Unsupported public hidden history belongs to the recorded start.
        # A permanently refused rare cell must not starve the rest of the bank.
        offset = root["_offset"]
        if offset not in self.refused:
            self.refused.add(offset)
            for cell in root["cells"]:
                offsets = self.offsets[cell]
                offsets.remove(offset)
                if not offsets:
                    del self.offsets[cell]

    def draw(self, coverage, rng, n):
        # Schedule the whole batch as if each start succeeded. Commit only
        # completed episodes to coverage, so refusals never earn practice.
        pending = coverage.copy()
        roots = []
        for _ in range(n):
            least = min(pending[c] for c in self.offsets)
            cell = rng.choice([c for c in self.offsets if pending[c] == least])
            offset = rng.choice(self.offsets[cell])
            root = bank.at_offset(self.spool, offset)
            root["_offset"] = offset
            pending.update(root["cells"])
            roots.append(root)
        return roots


def start_games(native, fresh, worlds):
    """Bank lanes first, followed by full games. Compare both resets to the bank."""
    live = np.zeros(native.n, np.uint8)
    seeds = np.zeros(native.n, np.uint64)
    for i, (deck, seed) in enumerate(fresh, len(worlds)):
        native.env.set_deck(i, deck, 8)
        seeds[i], live[i] = seed, 1
    native.core.reset_active(seeds, live, *native.buf)
    refusals = []
    for i, seed in enumerate(worlds):
        try:
            active = native.reset([(i, 0)], False, lanes=[i])
            on, b, packet = native.input_rows(active)
            root = native.rows[i]
            if (
                not all(native.verify(on, [i]))
                or b[4][0].tolist() != root["hctx"]
                or packet.zone_counts[0].tolist() != root["zone_counts"]
                or int(b[0][0, 10]) != root["ante"]
            ):
                raise ValueError("recorded public decision differs")
            native.public_computed[i] = tuple(z[0] for z in packet.arrays())
            if native.redraw([(i, seed)], [i]):
                refusals.append(i)
                continue
            native.verify_packet(active, [i])
            live[i] = 1
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow):
            continue
    return live, refusals


def finish(info, live, outcomes):
    if info["illegal"][live.astype(bool)].any():
        raise RuntimeError("illegal successor action")
    for key in ("truncated", "unsupported_public_evidence", "capacity_overflow", "dead_end"):
        live[np.asarray(info[key], bool)] = 0
    for lane, (win, ante) in successor_terminal_status(info, live):
        outcomes[lane] = (win, min(ante, 8))
        live[lane] = 0


@torch.no_grad()
def play(native, model, dev, live, *, sample):
    """Keep immutable CPU batches in acting order, including every public array."""
    outcomes = [None] * native.n
    steps = []
    while live.any():
        try:
            if sample:
                on, inputs, packet = native.input_rows(live)
                result = exact.actor(model, dev, *inputs, packet, sample=True)
            else:
                on, inputs, packet, result = native.computed.decide(model, dev, native.buf, live)
        except (exact.UnsupportedPublicEvidence, exact.CapacityOverflow) as e:
            live[[row[0] for row in e.details]] = 0
            continue
        a, picks = numpy_moves(result)
        if sample:
            old = result[2].cpu()
            baseline = model.value(result[4]).clamp(0, 1).cpu()
            steps.append((on, inputs, packet, a, picks, old, baseline))
        actions = np.full(native.n, -1, np.int32)
        cards = np.full((native.n, exact.WIDTH), -1, np.int32)
        actions[on], cards[on] = a, picks
        finish(native.core.step_active(actions, cards, live, *native.buf), live, outcomes)
    return outcomes, steps


def replay(model, dev, step):
    _, inputs, packet, a, picks, old, _ = step
    forced = tuple(torch.as_tensor(x, device=dev, dtype=torch.long) for x in (a, picks))
    _, _, lp, entropy, value = exact.actor(model, dev, *inputs, packet, forced=forced)
    return lp - old.to(dev), entropy, value


def check_parity(delta):
    error = float(delta.detach().abs().max())
    if not math.isfinite(error) or error > 2e-5:
        raise RuntimeError(f"sampled/forced successor log-probability mismatch: {error}")
    return error


def learn(model, opt, dev, steps, outcomes, target_kl):
    """Two clipped passes. Check the actual change on the full cohort after each step."""
    valid = np.array([x is not None for x in outcomes])
    wins = torch.tensor([float(x[0]) if x else 0.0 for x in outcomes], device=dev)
    count = sum(int(valid[s[0]].sum()) for s in steps)
    stats = dict(kl=0.0, clip_fraction=0.0, entropy=None, value_loss=None, parity_error=0.0, kl_stop=False)
    if not count:
        return stats
    for epoch in range(2):
        opt.zero_grad(set_to_none=True)
        metrics = torch.zeros(2, device=dev)
        for step in steps:
            on, *_, baseline = step
            keep = valid[on]
            if not keep.any():
                continue
            delta, entropy, value = replay(model, dev, step)
            if epoch == 0:
                stats["parity_error"] = max(stats["parity_error"], check_parity(delta))
            y = wins[on[keep]]
            advantage = y - baseline[keep].to(dev)
            ratio = delta[keep].exp()
            policy = -torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2))
            critic = model.value_loss(value[keep], y)
            loss = (policy + 0.5 * critic).sum() / count
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite successor PPO loss")
            loss.backward()
            metrics += torch.stack((entropy[keep].sum(), critic.sum())).detach() / count
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        before = copy.deepcopy((model.state_dict(), opt.state_dict()))
        opt.step()
        with torch.no_grad():
            changes = torch.cat([replay(model, dev, s)[0][valid[s[0]]] for s in steps if valid[s[0]].any()])
            kl = float((changes.expm1() - changes).mean())
            if not math.isfinite(kl) or not torch.isfinite(metrics).all():
                raise FloatingPointError("non-finite successor PPO statistics")
            stats["entropy"], stats["value_loss"] = metrics.tolist()
            if kl > target_kl:
                model.load_state_dict(before[0])
                opt.load_state_dict(before[1])
                opt.param_groups[0]["lr"] *= 0.5
                stats["kl_stop"] = True
                break
            stats.update(kl=kl, clip_fraction=float((changes.expm1().abs() > 0.2).float().mean()))
        del before
    return stats


@contextmanager
def atomic(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def exclusive(path):
    fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o600) if not path.is_dir() else os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def reserve(base, end, headers, owner, resume=False):
    """Serialize panel and run reservations, including unfinished runs and bank sources."""
    path = panels.OUT / f"successor_{base}.clean.json"
    if not 0 <= base < end <= 2**64:
        raise ValueError("invalid seed range")
    with exclusive(panels.OUT):
        first = base
        if resume:
            saved = json.loads(path.read_text())
            if saved["owner"] != owner or saved["bank_seeds"] != sorted(headers):
                raise ValueError("seed reservation belongs to another run")
            first = saved["seed_range"][1]
            if end <= first:
                return
        elif path.exists():
            raise ValueError("seed range already reserved")
        groups = panels.check_training_seeds(range(first, end), bank=headers)
        if any(groups[k] != name for k, name in headers.items()):
            raise ValueError("bank script seed differs from recorded seed")
        with atomic(path) as f:
            f.write(json.dumps(dict(owner=owner, seed_range=[base, end], bank_seeds=sorted(headers))).encode())


def update(model, opt, dev, starts, rng, coverage, settings, receipt, seed, number, path):
    n = settings["games"]
    replay_count = n // 2 if starts.offsets else 0
    roots = starts.draw(coverage, rng, replay_count)
    fresh = [(DECKS[(number * (n // 2) + i) % len(DECKS)], seed + i) for i in range(n - replay_count)]
    with closing(SuccessorNative(roots, n, receipt=receipt, model_path=path)) as native:
        live, refused = start_games(native, fresh, range(seed + len(fresh), seed + n))
        outcomes, steps = play(native, model, dev, live, sample=True)
    stats = learn(model, opt, dev, steps, outcomes, settings["target_kl"])
    for i in refused:
        starts.reject(roots[i])
    for root, outcome in zip(roots, outcomes[:replay_count], strict=True):
        if outcome is not None:
            coverage.update(root["cells"])
    full = [x[0] for x in outcomes[replay_count:] if x is not None]
    games = sum(x is not None for x in outcomes)
    return dict(
        stats,
        games=games,
        fresh_games=len(full),
        fresh_win_rate=sum(full) / len(full) if full else None,
        decisions=sum(len(s[0]) for s in steps),
        refusals=len(refused),
        withheld=n - games - len(refused),
        lr=opt.param_groups[0]["lr"],
    )


def save(out, model, config, receipt, opt, settings, coverage, completed, seed, rng, refused):
    with atomic(out) as f:
        torch.save(
            dict(
                model=model.state_dict(),
                config=config,
                successor_contract=receipt,
                optimizer=opt.state_dict(),
                settings=settings,
                coverage=dict(coverage),
                update=completed,
                refused=sorted(refused),
                next_seed=seed,
                random=rng.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if settings["device"] == "cuda" else None,
            ),
            f,
        )


def restore(state, opt, rng):
    opt.load_state_dict(state["optimizer"])
    rng.setstate(state["random"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])


def train(args, receipt, dev):
    out = args.out.resolve()
    if args.resume:
        state = torch.load(out, weights_only=True, map_location="cpu")
        settings = state["settings"]
        if settings["device"] != dev:
            raise ValueError("resume on the same device")
        path = out
    else:
        if out.exists():
            raise FileExistsError(out)
        if not args.bank or args.seed_base is None:
            raise ValueError("supply --bank and --seed-base for a new run")
        if args.games not in range(2, 33, 2) or not 0 < args.target_kl < 1:
            raise ValueError("use an even 2-32 games per update and a target KL between 0 and 1")
        path = args.start
        settings = dict(
            games=args.games,
            base=args.seed_base,
            device=dev,
            target_kl=args.target_kl,
            model=digest(path),
            banks=[[str(p.resolve()), digest(p)] for p in args.bank],
        )
        state = dict(update=0, next_seed=args.seed_base, coverage={}, refused=[])
    if args.updates <= state["update"]:
        raise ValueError("--updates must exceed completed updates")
    base, n = settings["base"], settings["games"]
    seed = state["next_seed"]
    if seed != base + state["update"] * n:
        raise ValueError("checkpoint seed position differs")
    torch.manual_seed(base)
    model, config = exact.load_successor(path, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, dev)
    model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    coverage, rng = Counter(state["coverage"]), random.Random(base)
    if args.resume:
        restore(state, opt, rng)
    completed = state["update"]
    refused = state["refused"]
    del state
    paths = []
    for name, expected in settings["banks"]:
        if args.resume and digest(name) != expected:
            raise ValueError(f"bank changed: {name}")
        paths.append(name)
    head = dict(native=receipt["native"], model=settings["model"], stake=8)
    with tempfile.TemporaryFile() as spool:
        starts = Starts(bank.decisions(paths, head), spool, refused)
        reserve(base, base + args.updates * n, starts.headers, str(out), args.resume)
        for number in range(completed, args.updates):
            t = time.monotonic()
            stats = update(model, opt, dev, starts, rng, coverage, settings, receipt, seed, number, path)
            seed += n
            save(out, model, config, receipt, opt, settings, coverage, number + 1, seed, rng, starts.refused)
            print(
                json.dumps(
                    dict(stats, update=number + 1, decisions_s=stats["decisions"] / (time.monotonic() - t)),
                    allow_nan=False,
                ),
                flush=True,
            )


def paired(rows):
    """Resample whole seeds together, since the decks share each seed."""
    complete = [(deck, seed, a, b) for deck, seed, a, b in rows if a is not None and b is not None]
    if not complete:
        raise ValueError("no complete evaluation pairs")
    clusters = defaultdict(list)
    for _, seed, a, b in complete:
        clusters[seed].append(int(b[0]) - int(a[0]))
    totals = np.array([(sum(v), len(v)) for v in clusters.values()])
    rng = np.random.default_rng(8145)
    boot = []
    for _ in range(100):
        sample = totals[rng.integers(len(totals), size=(100, len(totals)))].sum(1)
        boot.extend(sample[:, 0] / sample[:, 1])

    def summary(pairs):
        n = len(pairs)
        a = sum(x[0] for _, _, x, _ in pairs)
        b = sum(x[0] for _, _, _, x in pairs)
        return dict(pairs=n, base_wins=a, candidate_wins=b, delta_pp=100 * (b - a) / n if n else None)

    def antes(index):
        return [sum(r[index][1] > ante or r[index][0] for r in complete) for ante in range(1, 9)]

    return dict(
        summary(complete),
        withheld=len(rows) - len(complete),
        cluster_ci95_pp=(100 * np.quantile(boot, [0.025, 0.975])).tolist() if len(totals) > 1 else None,
        by_deck={d: summary([r for r in complete if r[0] == d]) for d in DECKS},
        cleared_by_ante=dict(base=antes(2), candidate=antes(3)),
    )


def evaluate(args, receipt, dev):
    if args.seeds < 2:
        raise ValueError("at least two evaluation seeds required")
    paths = [args.base, args.candidate]
    hashes = list(map(digest, paths))
    models = [
        exact.load_successor(p, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, dev)[0].eval()
        for p in paths
    ]
    if hashes != list(map(digest, paths)):
        raise ValueError("evaluation checkpoint changed while loading")
    reserve(args.seed_base, args.seed_base + args.seeds, {}, "evaluation")
    rows = []
    with closing(SuccessorNative([], len(DECKS), receipt=receipt, model_path=args.base)) as native:
        for seed in range(args.seed_base, args.seed_base + args.seeds):
            fresh = panels.panel(seed, len(DECKS))
            results = []
            for model in models:
                live, _ = start_games(native, fresh, [])
                results.append(play(native, model, dev, live, sample=False)[0])
            rows.extend((deck, seed, a, b) for (deck, _), a, b in zip(fresh, *results, strict=True))
    meta = dict(
        successor_contract=receipt,
        obs_schema=exact.VERSION,
        action_schema=exact.ACTION_TABLE_SHA,
        env_schema=receipt["native"],
        sim_commit=subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "engine"], text=True).strip(),
        engine_dirty=bool(subprocess.check_output(["git", "status", "--porcelain", "--", "engine"])),
        stake=8,
        seed_base=args.seed_base,
        seeds=args.seeds,
        base=hashes[0],
        candidate=hashes[1],
    )
    print(json.dumps(dict(meta=meta, **paired(rows)), allow_nan=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--updates", type=int, required=True, help="total updates including completed ones")
    run.add_argument("--start", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    run.add_argument("--bank", type=Path, nargs="+")
    run.add_argument("--seed-base", type=int)
    run.add_argument("--games", type=int, default=30)
    run.add_argument("--target-kl", type=float, default=0.01)
    test = commands.add_parser("eval")
    test.add_argument("base", type=Path)
    test.add_argument("candidate", type=Path)
    test.add_argument("--seed-base", type=int, required=True)
    test.add_argument("--seeds", type=int, default=60)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    receipt = qualified_receipt()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "train":
        with exclusive(args.out.resolve().with_suffix(args.out.suffix + ".lock")):
            train(args, receipt, dev)
    else:
        evaluate(args, receipt, dev)


if __name__ == "__main__":
    main()
