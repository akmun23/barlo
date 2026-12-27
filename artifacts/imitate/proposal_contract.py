"""Bounded public proposal diversity for label screening, not policy overrides."""

PROPOSAL_SCHEMA = "public-declared-class-order-v1"


def select_plays(own, arms, worth, classes, versions):
    """One high-rated choice per known class plus top sets, and ordered contrasts.

    Scores rate card sets, not permutations. Orders therefore remain separate
    empirical alternatives. Unknown classes are never given a fabricated name.
    """
    by_set = {}
    for action, picks in arms:
        key = sum(1 << x for x in picks)
        # Equivalent declared actions of the *same ordered tuple*, not merely
        # the same set, add no scoring decision.
        variants = by_set.setdefault(key, {})
        if tuple(picks) not in variants or action == own[0]:
            variants[tuple(picks)] = (action, tuple(picks))
    own_mask = sum(1 << x for x in own[1]) if own[0] in {a for a, _ in arms} else None
    ranked = sorted(by_set, key=lambda m: (m in worth, worth.get(m, (0.0, 0.0)), -m), reverse=True)
    selected, covered = [], set()
    for mask in ranked:
        declared = classes.get(mask)
        declared = {declared} if isinstance(declared, str) else set(declared or ())
        if declared - covered:
            covered.update(declared)
            selected.append(mask)
    selected = list(dict.fromkeys([*ranked[:versions], *selected, *([own_mask] if own_mask in by_set else [])]))
    out = []
    for mask in selected:
        choices = by_set[mask]
        orders = sorted(choices)
        baseline = own[1] if mask == own_mask and own[1] in choices else orders[0]
        if mask != own_mask or baseline != own[1]:
            out.append(choices[baseline])
        alternatives = [order for order in orders if order != baseline and (mask != own_mask or order != own[1])]
        if alternatives:
            # One deliberately different legal order per selected set. The
            # race measures it; this distance is not a score prediction.
            distance = lambda order: (sum(a != b for a, b in zip(order, baseline, strict=True)), order)  # noqa: E731
            out.append(choices[max(alternatives, key=distance)])
    return out, dict(classes=len(covered), sets=len(selected), order_contrasts=sum(len(by_set[m]) > 1 for m in selected))


def select_orders(own, action, legal, previews):
    """At most two nonidentity reorders, including a neutral/unknown contrast."""
    legal = {tuple(p) for a, p in legal if a == action and tuple(p) != tuple(sorted(p))}
    if own[0] == action:
        legal.discard(tuple(own[1]))
    known = {tuple(order): gain for order, gain in previews if tuple(order) in legal}
    out = []
    if known:
        out.append(max(known, key=lambda order: (known[order], order)))
        neutral = [order for order, gain in known.items() if gain == 0 and order not in out]
        if neutral:
            out.append(max(neutral))
    # A missing/flat preview is not evidence that scoring, copy or lifecycle
    # effects are equivalent. Keep an actual legal contrast for rollout.
    if len(out) < 2:
        unmeasured = sorted(legal - set(known) - set(out))
        if unmeasured:
            out.append(unmeasured[-1])
    return [(action, order) for order in out], dict(legal=len(legal), neutral=sum(known[o] == 0 for o in out if o in known),
                                                    unmeasured=sum(o not in known for o in out))
