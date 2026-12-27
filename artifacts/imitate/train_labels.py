"""Train on independently confirmed own-game alternatives without forgetting the rest of play.

RESEARCH ONLY. For each decision the tested moves get a gain over the model's own move, measured in the same worlds and
shrunk towards nothing by how uncertain it is. The policy redistributes the old total probability mass of measured moves according to `old policy * exp(gain / BETA)`.
Decisions with nothing to teach hold it where it was. Games are kept apart: one in ten is only used to measure.
"""

import argparse
import collections
import copy
import json
import time
from contextlib import closing
from pathlib import Path

import antezero_sim
import numpy as np
import successor_actor as exact
import torch
from label_batch import (
    MECHANIC_SCHEMA,
    NAMES,
    mechanic_context,
    mechanic_keys,
    mechanic_move,
    numpy_moves,
    packet_prints,
    race_nomination,
    saved,
)
from own_terminal_teacher import SuccessorNative
from proposal_contract import PROPOSAL_SCHEMA
from selfplay_own import atomic, qualified_receipt
from short_contract import (
    CONFIRMATION,
    SCOUT_SCHEMA,
    SOURCE_SCHEMA,
    check_header,
    check_source,
    confirmation_receipt,
    estimate,
    held,
    world_seed,
)
from short_contract import VERSION as SHORT_VERSION
from successor_mechanic_candidates import family

#: Paired objective improvement that makes a move e times as likely.
BETA = 0.02
HELD_OUT = 10


def gains(row, objective="terminal", expected=96):
    """Only independently confirmed exact alternatives."""
    own = (row["root"]["action"], tuple(row["root"]["picks"]))
    rival = (row["screened_rival"][0], tuple(row["screened_rival"][1]))
    if rival == own:
        raise ValueError("confirmed rival equals incumbent")
    result = estimate(row["outcomes"]["own"], row["outcomes"]["rival"], objective, expected)
    return own, [(rival, result["mean"], result["variance"], True)] if result["direction"] != "abstain" else []


def spread(rows):
    """How much gains truly differ from move to move, by kind of decision: what is left of their size after chance."""
    size = collections.defaultdict(list)
    for r in rows:
        for _, mean, var, rival in r["gains"]:
            size[r["root"]["kind"], r["short"], rival].append((mean, var))
    out = {}
    for key, v in size.items():
        mean, var = np.array(v).T
        # The centre matters too: most moves are worse than the model's own.
        w = 1 / (var + np.var(mean) + 1e-6)
        centre = (w * mean).sum() / w.sum()
        out[key] = float(centre), float(max(np.mean(np.square(mean - centre) - var), 1e-5))
    return out


def verify_mechanic_audit(row):
    """Bind retained evidence to the exact selected macros and provenance."""
    root = row["root"]
    audit = root["mechanic_audit"]
    own = audit["incumbent"]
    if (own["action"] != NAMES[root["action"]] or own["picks"] != root["picks"]
            or not (set(audit["screened_exact"]) | set(audit["screened_survival_exact"])) <= set(audit["screened"]) <= set(audit["catalogue"])):
        raise ValueError("mechanic audit does not match root or catalogue")
    if "screened_rival" in row:
        rival = audit["rival"]
        action, picks = row["screened_rival"]
        if (rival is None or rival["action"] != NAMES[action] or rival["picks"] != picks
                or set(audit["selected"]) != mechanic_keys(own, rival, audit["context"])
                or not set(audit["selected"]) <= set(audit["screened"])):
            raise ValueError("mechanic audit does not match screened rival")
    elif audit["rival"] is not None or audit["selected"]:
        raise ValueError("unselected root contains a confirmed contrast")


def mechanic_coverage(rows, apart):
    """Count actual catalogue/attempt/confirmation, not mastery or mere exposure."""
    counts, exposed, seen_families = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for row, split in zip(rows, apart, strict=True):
        root, status = row["root"], row["status"]
        audit = root["mechanic_audit"]
        prefix = ("held" if split else "train", root["deck"], str(root["ante"]))
        catalogue, screened, exact, selected = map(set, (audit["catalogue"], audit["screened"], audit["screened_exact"], audit["selected"]))
        counts[(*prefix, "catalogue", "available" if audit["catalogue_available"] else "missing")] += 1
        seen_families[prefix].update(key.removeprefix("family:") for key in catalogue if key.startswith("family:"))
        for key in catalogue:
            counts[(*prefix, key, "catalogued")] += 1
            counts[(*prefix, key, "screened" if key in screened else "missing_screening")] += 1
            if key in exact:
                counts[(*prefix, key, "screened_exact")] += 1
            if key in audit["screened_survival_exact"]:
                counts[(*prefix, key, "screened_survival_exact")] += 1
            if key in selected:
                counts[(*prefix, key, "selected")] += 1
                outcome = {"rival": "confirmed_positive", "own": "confirmed_negative", "abstain": "abstained"}[status]
                counts[(*prefix, key, outcome)] += 1
            elif key in screened:
                counts[(*prefix, key, "missing_confirmation")] += 1
        for name in {j[1] for j in audit["context"]["jokers"] if j[1] is not None}:
            exposed[(*prefix, name)] += 1
    # Derive the action-family universe from the actor ABI, excluding old
    # slot-move verbs the candidate catalogue intentionally does not generate.
    expected = {family(n) for n in NAMES if not n.startswith(("JOKER_FRONT_", "JOKER_BACK_", "JOKER_RIGHT_"))}
    return dict(contrasts={"|".join(k): v for k, v in counts.items()},
                visible_joker_exposure_not_contrasts={"|".join(k): v for k, v in exposed.items()},
                families_not_catalogued_in_observed_cells={"|".join(k): sorted(expected - v) for k, v in seen_families.items()})


def verify_nomination(row, short, expected):
    """Recompute diagnostic nomination, with the incumbent in every race world."""
    q = row["root"]
    own = q["action"], tuple(q["picks"])
    rival = row["screened_rival"][0], tuple(row["screened_rival"][1])
    bank = {(arm[0], tuple(arm[1])): outcomes for arm, outcomes in row["race"]}
    if (len(bank) != len(row["race"]) or own == rival or own not in bank or rival not in bank
            or len(bank[own]) != expected or len(bank[rival]) != expected
            or row["race_nomination"] != race_nomination(bank[own], bank[rival], short)):
        raise ValueError("paired race nomination receipt differs")


def load(paths, objective, receipt, model_sha):
    from puzzle_bank import qualified_sources
    from seed_ledger import load as ledger_load
    from seed_ledger import portable_path

    rows, seen, world_used = [], set(), []
    ledger = ledger_load()
    for path in paths:
        with path.open() as f:
            head = json.loads(next(f))
        check_header(head, dict(native=receipt["native"], actor_receipt=receipt, model=model_sha, stake=8,
                                proposal_schema=PROPOSAL_SCHEMA, mechanic_schema=MECHANIC_SCHEMA, scout_schema=SCOUT_SCHEMA, source_schema=SOURCE_SCHEMA, source_qualification="current-native-actor-replay-v1", confirmation_schema=CONFIRMATION,
                                candidate_model=model_sha, continuation_model=model_sha))
        short = bool(head["short"])
        if head.get("horizon") or short != (objective != "terminal"):
            raise ValueError("different objective; use separate training runs")
        if short and head.get("short_schema") != SHORT_VERSION:
            raise ValueError("legacy short label does not separate terminal and milestone outcomes")
        source_paths = [Path(source["path"]) for source in head["sources"]]
        sources, groups = qualified_sources(source_paths, {k: head[k] for k in ("native", "model", "actor_receipt", "stake")})
        if head["sources"] != [{k: source[k] for k in ("path", "sha", "header")} for source in sources.values()]:
            raise ValueError("source content changed since labelling")
        world = head["world"]
        first, expected = head["rejoin"] + sum(head["rounds"]), int(head["confirm"])
        base, stride = world["base"], world["stride"]
        end = world_seed(base, stride, len(groups), 0)
        reserved = ledger["runs"].get(str(base))
        if (stride != first + expected or expected < 8 or groups != world["groups"] or end != world["end"]
                or world["owner"] != "label-diagnostic:" + portable_path(path)
                or reserved is None or reserved["owner"] != world["owner"] or reserved["seed_range"] != [base, end]
                or reserved["bank_seeds"] or any(base < b and a < end for a, b in world_used)):
            raise ValueError("missing, changed or reused diagnostic world bank")
        world_used.append((base, end))
        group_index = {lineage: i for i, lineage in enumerate(groups)}
        by_sha = {source["sha"]: source for source in sources.values()}
        for r in saved(path):
            q = r["root"]
            source = by_sha[q["source_sha"]]
            if (r.get("native") != receipt["native"] or not q.get("replayed_packet") or "source_action" not in q or "source_picks" not in q or check_source(q, source, source["groups"]) != {k: q[k] for k in ("source_sha", "lineage")}
                    or q["world_group"] != group_index[q["lineage"]]):
                raise ValueError(f"{path}: root source or diagnostic group differs")
            key = q["lineage"], tuple(q["fingerprint"])
            if key in seen:
                raise ValueError("duplicate puzzle root across label files")
            seen.add(key)
            verify_mechanic_audit(r)
            r["short"] = short
            r["status"] = "skipped"
            if "result" in r:
                verify_nomination(r, short, sum(head["rounds"]))
                a, b = r["outcomes"]["own"], r["outcomes"]["rival"]
                if r["confirmation"] != confirmation_receipt(a, b, expected, first, short):
                    raise ValueError("paired confirmation receipt differs")
                validated = estimate(a, b, objective, expected)
                if validated != r["confirmed"][objective]:
                    raise ValueError("paired confirmation estimate differs")
                r["status"] = validated["direction"]
            r["own"], r["gains"] = gains(r, objective, expected) if "result" in r else ((q["action"], tuple(q["picks"])), [])
            rows.append({k: r[k] for k in ("root", "short", "own", "gains", "status")})
    prior = spread([r for r in rows if not held(r["root"]["lineage"], HELD_OUT)])
    for r in rows:
        shrunk = []
        for move, mean, var, rival in r["gains"]:
            centre, true = prior.get((r["root"]["kind"], r["short"], rival), (0., 1e-5))
            shrunk.append((move, (mean * true) / (true + var), mean, rival))
        r["gains"] = shrunk
    return rows, prior


def inputs_of(rows, receipt, model_path, slots=64):
    """What the model is given in every decision, from replaying its game."""
    parts = []
    for at in range(0, len(rows), slots):
        roots = [r["root"] for r in rows[at:at + slots]]
        with closing(SuccessorNative(roots, len(roots), receipt=receipt, model_path=model_path)) as native:
            on, b, packet = native.input_rows(native.reset([(i, 0) for i in range(len(roots))], False))
            if (not all(native.verify(on, list(range(len(roots)))))
                    or [x.hex() for x in packet_prints(packet)] != [r["replayed_packet"] for r in roots]):
                raise ValueError("replayed decision/current packet differs from the labelled one")
            for obs, root in zip(b[0], roots, strict=True):
                audit = root["mechanic_audit"]
                context = mechanic_context(obs)
                if context != audit["context"] or any(mechanic_move(obs, (NAMES.index(move["action"]), tuple(move["picks"])), context) != move
                                                       for move in (audit["incumbent"], audit["rival"]) if move is not None):
                    raise ValueError("replayed public mechanic evidence differs")
            parts.append([np.array(a) for a in (*b, *packet.arrays())])
    return [np.concatenate(c) for c in zip(*parts, strict=True)]


def likelihood(model, dev, data, rows, moves, *, trace=None):
    """Log-probability of each of `moves`, one of them for every entry of `rows`."""
    rows = np.asarray(rows)
    pick = [c[rows] for c in data]
    forced = (torch.tensor([m[0] for m in moves], device=dev),
              torch.tensor(np.array([exact.pad_macro(*m) for m in moves]), device=dev, dtype=torch.long))
    return exact.actor(model, dev, *pick[:5], exact.Packet(*pick[5:]), forced=forced, trace=trace)[2]


def collapsed_kl(before, now, gain):
    """Forward KL on (incumbent, rival, every other macro).

    Exact ordered joint log probabilities are mutually exclusive. Retain the
    old mass of the measured pair; tilt only its conditional probabilities.
    Other macros form a single bucket, not assumed individually equivalent.
    Float64 and log(-expm1(log_mass)) avoid cancellation near probability one.
    """
    if before.shape != now.shape or before.shape != gain.shape or before.ndim != 2 or before.shape[1] != 2:
        raise ValueError("expected one incumbent and one rival per root")
    before, now, gain = before.detach().double(), now.double(), gain.double()

    def split(lp):
        raw_mass = torch.logsumexp(lp, dim=1, keepdim=True)
        # The input actor emits FP32 log probabilities. Allow numerical mass
        # at one (or rounding just above one), with a finite complement log.
        mass = raw_mass.clamp(max=-torch.finfo(lp.dtype).eps)
        return lp - raw_mass, mass, torch.log(-torch.expm1(mass))

    _, old_mass, old_other = split(before)
    current, new_mass, new_other = split(now)
    target = torch.log_softmax(before + gain / BETA, dim=1) + old_mass
    q = torch.cat((target, old_other), dim=1)
    r = torch.cat((current + new_mass, new_other), dim=1)
    return (q.exp() * (q - r)).sum(dim=1).mean()


def paired_preference(logp, confidence, execution_weight=0.25):
    """Separately normalized preference and positive ordered execution for proven pairs."""
    if logp.ndim != 2 or logp.shape[1] != 2 or confidence.shape != logp.shape[:1]:
        raise ValueError("invalid paired objective shape")
    if (not torch.isfinite(logp).all() or not torch.isfinite(confidence).all()
            or not ((confidence > 0) & (confidence <= 1)).all() or execution_weight < 0):
        raise ValueError("invalid paired proof confidence")
    losing, winning = logp.unbind(1)
    return ((torch.nn.functional.softplus(losing - winning) - execution_weight * winning) * confidence).sum() / confidence.sum()


def _distribution_kl(teacher, student):
    if teacher.shape != student.shape or not torch.equal(teacher <= -1e8, student <= -1e8):
        raise ValueError("different legal distribution support")
    teacher = teacher.detach()
    return (teacher.exp() * (teacher - student)).sum(-1)


def distribution_retention(teacher, student, *, start=0):
    """Retain legal action and pointer distributions at the same forced prefixes including STOP.

    Average selected pointer prefixes per root, independently of permutation length.
    `start` excludes the earlier preference rows in a shared actor batch.
    """
    if (teacher.keys() != student.keys() or not torch.equal(teacher["pointer_rows"], student["pointer_rows"])
            or not 0 <= start < len(teacher["action_logp"])):
        raise ValueError("different trace paths or no retention roots")
    actions = _distribution_kl(teacher["action_logp"][start:], student["action_logp"][start:]).mean()
    selected = teacher["pointer_rows"] >= start
    if not selected.any():
        return actions
    active = teacher["pointer_active"][selected]
    if not torch.equal(active, student["pointer_active"][selected]):
        raise ValueError("different teacher prefix lengths")
    pointers = _distribution_kl(teacher["pointer_logp"][selected], student["pointer_logp"][selected])
    return actions + ((pointers * active).sum(1) / active.sum(1).clamp(min=1)).mean()


@torch.no_grad()
def greedy_macros(model, dev, data, ids):
    """The actual actor's sequential greedy action and ordered picks, not a joint-LP ranking."""
    pick = [c[np.asarray(ids)] for c in data]
    actions, picks = numpy_moves(exact.actor(model, dev, *pick[:5], exact.Packet(*pick[5:]), sample=False))
    return [(int(a), exact.unpack_macro(int(a), p)) for a, p in zip(actions, picks, strict=True)]


def macro_choice(greedy, incumbent, rival):
    if greedy == incumbent:
        return "incumbent"
    if greedy == rival:
        return "rival"
    return "neither"


def chosen(r, rng):
    """The incumbent and the independently confirmed rival, no adaptive-race labels."""
    return [r["own"], *(g[0] for g in r["gains"])], [0.0, *(g[1] for g in r["gains"])]


@torch.no_grad()
def measure(model, dev, data, rows, ids, size=48):
    """Conditional diagnostic only: selected significant roots, not an unbiased gain estimate."""
    out = collections.defaultdict(list)
    total = collections.Counter(rows[i]["root"]["kind"] for i in ids)
    total["all"] = len(ids)
    ids = [i for i in ids if any(g[3] for g in rows[i]["gains"])]
    for at in range(0, len(ids), size):
        batch = ids[at:at + size]
        rival = [next(g for g in rows[i]["gains"] if g[3]) for i in batch]
        lp = likelihood(model, dev, data, [*batch, *batch], [*(rows[i]["own"] for i in batch), *(g[0] for g in rival)]).view(2, -1)
        greedy = greedy_macros(model, dev, data, batch)
        for i, g, better, move in zip(batch, rival, (lp[1] > lp[0]).tolist(), greedy, strict=True):
            choice = macro_choice(move, rows[i]["own"], g[0])
            for key in (rows[i]["root"]["kind"], "all"):
                out[key].append((better, choice, g[2]))
    report = {key: dict(total=n, selected=0, abstained_or_skipped=n) for key, n in total.items()}
    for key, v in sorted(out.items()):
        known = [gain if choice == "rival" else 0.0 for _, choice, gain in v if choice != "neither"]
        greedy_counts = collections.Counter(choice for _, choice, _ in v)
        report[key].update(selected=len(v), abstained_or_skipped=total[key] - len(v),
                           selected_pairwise_rival_preference_fraction=round(sum(better for better, _, _ in v) / len(v), 3),
                           selected_greedy={choice: greedy_counts[choice] for choice in ("incumbent", "rival", "neither")},
                           selected_greedy_known_signed_mean=round(float(np.mean(known)), 4) if known else None,
                           selected_observed_possible_mean=round(float(np.mean([max(gain, 0.) for _, _, gain in v])), 4))

    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path, nargs="+")
    p.add_argument("--start", type=Path, default=Path("artifacts/imitate/own_successor.pt"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=8, help="decisions with tested moves per step; as many again hold the policy")
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--objective", choices=("terminal", "survival", "capacity"), default="terminal")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    dev, rng, t0 = "cuda" if torch.cuda.is_available() else "cpu", np.random.default_rng(0), time.monotonic()
    receipt = qualified_receipt()
    rows, prior = load(args.labels, args.objective, receipt, exact.sha(args.start))
    apart = np.array([held(r["root"]["lineage"], HELD_OUT) for r in rows], dtype=bool)
    taught = np.array([bool(r["gains"]) for r in rows], dtype=bool)
    teach, hold, test = np.flatnonzero(~apart & taught), np.flatnonzero(~apart & ~taught), np.flatnonzero(apart)
    coverage = collections.Counter(("held" if split else "train", r["root"]["deck"], str(r["root"]["ante"]), r["root"]["kind"], r["status"])
                                   for split, r in zip(apart, rows, strict=True))
    print(json.dumps(dict(objective=args.objective, decisions=len(rows), teach=len(teach), hold=len(hold), held_out=len(test),
                          lineage_groups=len({r["root"]["lineage"] for r in rows}),
                          coverage={"|".join(k): v for k, v in coverage.items()}, mechanic_coverage=mechanic_coverage(rows, apart), seconds=round(time.monotonic() - t0),
                          prior={" ".join(map(str, k)): [round(100 * v[0], 2), round(100 * v[1] ** .5, 2)] for k, v in prior.items()})), flush=True)
    if len(teach) < args.batch:
        raise ValueError("too few independently confirmed training roots")
    data = inputs_of(rows, receipt, args.start)
    model, config = exact.load_successor(args.start, antezero_sim.balatro_obs_layout()[0], antezero_sim, receipt, dev)
    model.eval()
    old = copy.deepcopy(model).requires_grad_(False)
    print(json.dumps(dict(epoch=0, held_selected_diagnostic=measure(model, dev, data, rows, test))), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps = args.epochs * (len(teach) // args.batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 50) * max(0.05, 1 - k / steps))
    for epoch in range(1, args.epochs + 1):
        total = collections.Counter()
        order = rng.permutation(teach)
        for at in range(0, len(order) - args.batch + 1, args.batch):
            ids, moves, target = [], [], []
            for i in order[at:at + args.batch]:
                m, gain = chosen(rows[i], rng)
                if len(m) != 2:
                    raise ValueError("expected one independently confirmed rival")
                ids += [i] * len(m)
                moves += m
                target += gain
            still = rng.choice(hold, min(len(hold), 2 * args.batch), replace=False)
            ids += [*still]
            moves += [rows[i]["own"] for i in still]
            old_trace, new_trace = {}, {}
            with torch.no_grad():
                before = likelihood(old, dev, data, ids, moves, trace=old_trace)
            now = likelihood(model, dev, data, ids, moves, trace=new_trace)
            n = len(target)
            gain = torch.tensor(target, device=dev, dtype=before.dtype).view(-1, 2)
            learn = collapsed_kl(before[:n].view(-1, 2), now[:n].view(-1, 2), gain)
            # Retain entire legal distributions along the old policy prefixes, not just joint macro mass.
            keep = distribution_retention(old_trace, new_trace, start=n) if len(still) else now.sum() * 0
            loss = learn + args.hold * keep
            if not torch.isfinite(loss):
                raise FloatingPointError("the loss is not finite")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            plan.step()
            total.update(learn=learn.item(), keep=keep.item(), steps=1)
        print(json.dumps(dict(epoch=epoch, learn=round(total["learn"] / total["steps"], 4), keep=round(total["keep"] / total["steps"], 4),
                              held_selected_diagnostic=measure(model, dev, data, rows, test), seconds=round(time.monotonic() - t0))), flush=True)
    with atomic(args.out) as f:
        torch.save(dict(model=model.state_dict(), config=config, successor_contract=receipt,
                        training_objective="confirmed-pair-kl-forced-prefix-retention-v2"), f)


if __name__ == "__main__":
    main()
