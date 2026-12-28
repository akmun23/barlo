"""The judge in play (judge_fit.py): where it expects more of a scored hand than of the model's own move, that hand in the model's own order."""

import hashlib
import itertools
import pathlib

import moves
import numpy as np
import successor_actor as exact
import torch
from successor_mechanic_candidates import _key, copy_orders, copy_targets, group

N = exact.CANONICAL_ACTIONS
ANY = N.index("PLAY")
isplay = np.array([x.startswith("PLAY") for x in N])
PLAYS = np.flatnonzero(isplay)
KINDS = ["PLAY", "DISCARD", "USE_CONS", "SELL_JOKER", "SELL_CONS", "REORDER_JOKERS"]
SALES = np.array([k for k, x in enumerate(N) if x.startswith(("SELL_JOKER", "SELL_CONS"))])
kind = np.array(
    [
        KINDS.index(k) if (k := "PLAY" if x.startswith("PLAY") else x.rstrip("0123456789").rstrip("_")) in KINDS else -1
        for x in N
    ]
)


def body(n):
    return torch.nn.Sequential(
        torch.nn.Linear(n, 128),
        torch.nn.GELU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(128, 64),
        torch.nn.GELU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(64, 1),
    )


def copy_repairs(obs):
    """New public order proposals only where a known inactive copy has a partner.

    This is not a forced reorder. The existing learned judge evaluates the
    alternatives with native previews, including other legal choices.
    """
    jokers = group(obs, "jokers")
    jokers = jokers[jokers[:, 0] > 0]
    keys = tuple(_key(row) for row in jokers)
    debuffed = tuple(bool(row[6]) for row in jokers)
    current = copy_targets(keys, debuffed)
    if not current or all(x is not None for x in current.values()):
        return ()
    old = sum(x is not None for x in current.values())
    return tuple(
        order
        for order in copy_orders(keys, debuffed)
        if sum(x is not None for x in copy_targets(keys, debuffed, order).values()) > old
    )


class Judge:
    def __init__(self, path, margin, device="cuda"):
        self.device = device
        J = path if isinstance(path, dict) else torch.load(path, map_location=device, weights_only=False)
        J = (
            __import__("judged").judge_part(__import__("judged").read(path)) if "head" in J else J
        )  # the judge inside the one model
        self.margin = float(margin)
        self.nets = []
        self.rng = np.random.default_rng(0)
        self.copy_review = False
        self.name = (
            "joined"
            if isinstance(path, dict)
            else f"{pathlib.Path(path).name}:{margin}:{hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:12]}"
        )
        self.worth = "s" in J  # worth_fit.py: it sees the cards themselves; judge_fit.py: only the computed scores
        for w in J["nets"]:
            n = (moves.Worth(J["s"], J["f"]) if self.worth else body(len(J["mu"]))).to(device).eval()
            n.load_state_dict(w)
            self.nets.append(n)
        if not self.worth:
            self.mu, self.sd = (torch.tensor(J[k], device=device).float() for k in ("mu", "sd"))

    def __call__(self, model, b, packet, c, o, legal, spec, a, p, what=None):
        """{row: (judged gain, action, picks)} for own moves a, p (numpy) and the forward pass o."""
        if self.worth:
            best = self.weigh(model, b, packet, c, o, legal, spec, a, p, what)
            other = {
                j: (x, m[0], exact.pad_macro(*m).astype(np.int32), 0.0)
                for j, (x, m) in best.items()
                if isinstance(m, tuple)
            }
            return {
                **self.macro(model, b, packet, c, o, legal, spec, {j: v for j, v in best.items() if j not in other}),
                **other,
            }
        v = model.value(o[1].float())
        ro = o[3].float()
        ro = ro[:, 0] if ro.dim() == 3 else ro
        rows, facts = [], []
        for j in np.flatnonzero((b[0][:, 1] > 0) & (kind[a] >= 0) & (b[2][:, ANY] > 0)):
            m, val = packet.plays[j], packet.values[j]
            on = np.flatnonzero(m > 0)
            if not len(on):
                continue
            mine = sum(1 << int(x) for x in p[j] if x >= 0) if isplay[a[j]] else -1
            at = np.flatnonzero(m == mine) if mine > 0 else []
            own = (*val[at[0]], 1.0) if len(at) else (0.0, 0.0, 0.0)
            best = on[np.lexsort((-val[on, 0], -val[on, 1]))]
            top = val[best[0]]
            for k in best[:8]:
                if m[k] != mine:
                    rows.append((j, int(m[k])))
                    facts.append([*val[k], *own, *top, int(m[k]).bit_count(), int((p[j] >= 0).sum()), kind[a[j]]])
        if not rows:
            return {}
        q = torch.tensor(np.array(facts, np.float32), device=self.device)
        r = torch.tensor([x[0] for x in rows], device=self.device)
        f = torch.cat(
            [
                q[:, :9],
                v[r][:, None],
                (q[:, 1] - q[:, 3])[:, None],
                (q[:, 0] - q[:, 2])[:, None],
                ((q[:, 1] > 0.98) & (q[:, 3] < 0.5)).float()[:, None],
                torch.nn.functional.one_hot(q[:, 9].long(), 6).float(),
                ro[r],
                c["glob"][r].float(),
            ],
            1,
        )
        f = ((f - self.mu) / self.sd).clamp(-6, 6)
        g = torch.stack([n(f)[:, 0] for n in self.nets]).mean(0).cpu().numpy()
        best = {}
        for (j, m), x in zip(rows, g):
            if x > self.margin and x > best.get(j, (0,))[0]:
                best[j] = float(x), m
        return self.macro(model, b, packet, c, o, legal, spec, best)

    def weigh(self, model, b, packet, c, o, legal, spec, a, p, what=None):
        """what(rows, moves): the best hand in the table after a sale or a new order of the jokers (whatif.py); without it only hands are weighed."""
        every = {}
        see, r, act, picks, sets = (
            moves.View(model, o, c, legal, spec, b[0], packet.plays, packet.values),
            [],
            [],
            [],
            [],
        )
        for j in np.flatnonzero((b[0][:, 1] > 0) & (moves.KIND[a] >= 0) & (b[2][:, ANY] > 0)):
            m, val = packet.plays[j], packet.values[j]
            on = np.flatnonzero(m > 0)
            if not len(on):
                continue
            q = [int(x) for x in p[j] if x >= 0]
            mine = sum(1 << x for x in q) if isplay[a[j]] else -1
            r.append(j)
            act.append(ANY if isplay[a[j]] else int(a[j]))
            picks.append(q)
            sets.append(-1)
            for k in on[np.lexsort((-val[on, 0], -val[on, 1]))][:8]:
                if m[k] != mine:
                    r.append(j)
                    act.append(ANY)
                    picks.append([x for x in range(24) if int(m[k]) >> x & 1])
                    sets.append(int(m[k]))
        if not r:
            return {}
        after = [None] * len(r)
        extra = [(k, a[j]) for k, j in enumerate(r) if sets[k] == -1 and moves.KIND[a[j]] not in (0, 1)] if what else []
        if what:
            more = []
            for j in dict.fromkeys(r):
                close = self.close(b[0][j], packet.values[j][packet.plays[j] > 0])
                if not b[2][j, exact.JOKER_ACTION]:
                    repair = ()
                else:
                    repair = copy_repairs(b[0][j]) if self.copy_review else ()
                if not close and not repair:
                    continue
                if close:
                    more += [(j, int(x), ()) for x in SALES[b[2][j, SALES] > 0] if x != a[j]]
                if b[2][j, exact.JOKER_ACTION]:
                    native = (
                        tuple(int(x) for x in q if x >= 0)
                        for q, ok, z in zip(packet.order_picks[j], packet.order_valid[j], packet.order_selector[j])
                        if ok and z == exact.JOKER_SELECTOR and (np.diff(q[q >= 0]) < 0).any()
                    )
                    orders = dict.fromkeys((*native, *repair))
                    more += [(j, exact.JOKER_ACTION, q) for q in orders]
            seen = what(
                [r[k] for k, _ in extra] + [x[0] for x in more],
                [(act[k], tuple(picks[k])) for k, _ in extra] + [x[1:] for x in more],
            )
            for (k, _), v in zip(extra, seen):
                after[k] = v
            for x, v in zip(more, seen[len(extra) :]):
                if v is not None:
                    r.append(x[0])
                    act.append(x[1])
                    picks.append(list(x[2]))
                    sets.append(x[1:])
                    after.append(v)
        f, s = see.moves(r, act, picks, after), see.state[torch.tensor(r, device=self.device)]
        g = torch.stack([n(s, f) for n in self.nets]).mean(0).cpu().numpy()
        base, best = {}, {}
        for j, m, x in zip(r, sets, g):
            if m == -1:
                base[j] = x
                continue
            if not isinstance(m, tuple):
                every.setdefault(j, []).append((float(x - base[j]), m))
            if x - base[j] > max(self.margin, best.get(j, (0,))[0]):
                best[j] = float(x - base[j]), m
        self.every = every
        return best  # every: all hands weighed, for review_hands.py

    @staticmethod
    def close(obs, values):
        """Where a sale or another order can decide the blind: the last hand, and no hand that surely beats it."""
        return obs[13] <= 1 or len(values) and values[:, 1].max() < 0.98 and obs[13] <= 2

    def macro(self, model, b, packet, c, o, legal, spec, best):
        """Which of the ways to play these cards the model itself finds likeliest: name of the hand and order of the cards."""
        if not best:
            return {}
        rows = list(best)
        lpa = (
            exact.action_logp(model, o[0].float(), o[3].float(), legal)[torch.tensor(rows, device=self.device)]
            .cpu()
            .numpy()
        )
        todo = []
        for k, j in enumerate(rows):
            q = [x for x in range(24) if best[j][1] >> x & 1]
            for w in sorted(PLAYS[b[2][j, PLAYS] > 0], key=lambda w: -lpa[k, w]):
                try:
                    exact.decision_disposition(
                        b[2][j : j + 1],
                        b[3][j : j + 1],
                        b[4][j : j + 1],
                        packet.zone_counts[j : j + 1],
                        np.array([w], np.int32),
                        exact.pad_macro(int(w), q).astype(np.int32)[None],
                    )
                except ValueError:
                    continue
                every = list(itertools.permutations(q))
                every = every if len(every) <= 24 else [every[x] for x in self.rng.permutation(len(every))[:24]]
                todo += [(j, int(w), exact.pad_macro(int(w), x)) for x in every]
                break
        if not todo:
            return {}
        r, act = (torch.tensor([x[k] for x in todo], device=self.device).long() for k in (0, 1))
        p = torch.tensor(np.array([x[2] for x in todo]), device=self.device).long()
        vi = model.sel_vmap[act]
        lo, hi, el = spec[r].gather(1, vi[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        lp = exact.choose(
            model, o, c, r, act, vi, lo, hi, el, b[4], forced_order=p, max_steps=max(exact.LIMITS[0], int(hi.max()))
        )[1].tolist()
        out = {}
        for (j, w, x), v in zip(todo, lp):
            if j not in out or v > out[j][3]:
                out[j] = best[j][0], w, x.astype(np.int32), v
        return out


ORDER = (exact.JOKER_ACTION, exact.HAND_ACTION)


def useful(model, b, packet, c, o, legal, spec, a, p):
    """Where the model would lay jokers or cards in the order they are already in (895 of 895 such moves left the game byte for byte the same): its likeliest move of another kind."""
    j = [i for i in range(len(a)) if a[i] in ORDER and (np.diff(p[i][p[i] >= 0]) > 0).all()]
    if not j:
        return {}
    k = torch.tensor(j, device=legal.device)
    allowed = legal[k].clone()
    allowed[:, list(ORDER)] = False
    j = [i for i, ok in zip(j, allowed.any(1).tolist()) if ok]
    k = torch.tensor(j, device=legal.device).long()
    if not j:
        return {}
    allowed = legal[k].clone()
    allowed[:, list(ORDER)] = False
    x, q, *_ = exact.macros(
        model,
        tuple(z[k] if torch.is_tensor(z) else tuple(y[k] for y in z) for z in o),
        c.rows(k)
        if hasattr(c, "rows")
        else {n: (tuple(y[k] for y in v) if isinstance(v, tuple) else v[k]) for n, v in c.items()},
        allowed,
        spec[k],
        np.asarray(b[4])[j],
    )
    x, q = x.tolist(), q.cpu().numpy().astype(np.int32)
    return {i: (0.0, x[n], q[n]) for n, i in enumerate(j)}
