"""Pure loss and deployed-greedy reporting contracts; no game run or training."""
import numpy as np
import torch
import train_labels as tl


def test_collapsed_kl_detects_third_macro_leak_and_is_order_invariant():
    before = torch.tensor([[.4, .4]], dtype=torch.float64).log()
    logits = torch.tensor([[.1, .1, .8]], dtype=torch.float64).log().requires_grad_()
    now = logits.log_softmax(-1)[:, :2]
    gain = torch.zeros_like(before)
    loss = tl.collapsed_kl(before, now, gain)
    assert loss.item() > .8
    loss.backward()
    assert torch.allclose(logits.grad, torch.tensor([[-.3, -.3, .6]], dtype=logits.dtype))
    assert torch.allclose(loss, tl.collapsed_kl(before.flip(1), now.flip(1), gain.flip(1)))
    assert abs(tl.collapsed_kl(before, before, gain).item()) < 1e-12


def test_collapsed_kl_tilt_retains_old_pair_mass():
    before = torch.tensor([[.25, .35]], dtype=torch.float64).log()
    gain = torch.tensor([[0., .03]], dtype=torch.float64)
    ideal = (before + gain / tl.BETA).softmax(1) * .6
    assert abs(tl.collapsed_kl(before, ideal.log(), gain).item()) < 1e-12
    assert tl.collapsed_kl(before, (ideal * .5).log(), gain) > .1


def test_collapsed_kl_finite_at_near_zero_and_one():
    for probs in ([1e-100, 2e-100, 1.], [.4, .6, 1e-15], [.4, .6, 0.]):
        before = torch.tensor([probs[:2]], dtype=torch.float64).log()
        logits = torch.tensor([[max(p, 1e-300) for p in probs]], dtype=torch.float64).log().requires_grad_()
        loss = tl.collapsed_kl(before, logits.log_softmax(-1)[:, :2], torch.tensor([[0., .01]]))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_greedy_reports_exact_order_or_neither(monkeypatch):
    action = tl.exact.CANONICAL_ACTIONS.index("PLAY")
    orders = [(0, 1), (1, 0), (0, 2)]
    picks = np.stack([tl.exact.pad_macro(action, order) for order in orders])
    def actor(*args, **kwargs):
        assert kwargs == {"sample": False}
        return torch.full((3,), action), torch.from_numpy(picks)
    monkeypatch.setattr(tl.exact, "actor", actor)
    monkeypatch.setattr(tl.exact, "Packet", lambda *a: a)
    got = tl.greedy_macros(None, "cpu", [np.zeros((3, 1))] * 5, [0, 1, 2])
    incumbent, rival = (action, orders[0]), (action, orders[1])
    assert [tl.macro_choice(m, incumbent, rival) for m in got] == ["incumbent", "rival", "neither"]



def test_mechanic_contrast_receipt_preserves_picks_and_hides_faces():
    import antezero_sim
    import label_batch as lb
    from antezero_agent.env import IDS
    from successor_mechanic_candidates import group

    _, width = antezero_sim.balatro_obs_layout()
    obs = np.zeros(width, np.float32)
    obs[1], obs[10] = 1, 3
    h = group(obs, "hand")
    h[0, [0, 1, 2, 3, 4, 5]] = [1, IDS["center"]["m_steel"] + 1, 13, 1, 3, 2]
    h[1, [0, 1, 2, 3, 7]] = [1, IDS["center"]["m_glass"] + 1, 11, 2, 1]
    js = group(obs, "jokers")
    js[0, [0, 1]] = [1, IDS["center"]["j_blueprint"] + 1]
    js[1, [0, 1, 7]] = [1, IDS["center"]["j_brainstorm"] + 1, 1]
    context = lb.mechanic_context(obs)
    assert context["jokers"][0][1] == "j_blueprint"
    assert context["jokers"][1] == [1, None, []]
    play = lb.NAMES.index("PLAY")
    own, rival = (play, (0, 1)), (play, (1, 0))
    reorder = (lb.exact.JOKER_ACTION, (1, 0))
    audit, candidates = lb.mechanic_audit(obs, own, [own, rival, reorder], [rival], context)
    assert audit["incumbent"]["picks"] == [0, 1]
    assert audit["incumbent"]["targets"][1] == []
    assert audit["incumbent"]["targets"][0][0] == "m_steel"
    assert "contrast:played_order" in audit["catalogue"] and "contrast:copy_joker_order" in audit["catalogue"]
    assert "m_glass" not in str(audit) and "j_brainstorm" not in str(audit)
    lb.finish_mechanic_audit(audit, candidates, own, {(0, own): [[1, 4, 1, 0]], (0, rival): [[0, 4, 1, 0]]}, 0, rival)
    root = dict(action=play, picks=[0, 1], mechanic_audit=audit, deck="b_red", ante=3)
    row = dict(root=root, screened_rival=[play, [1, 0]], status="own")
    tl.verify_mechanic_audit(row)
    counts = tl.mechanic_coverage([row], [False])
    assert counts["contrasts"]["train|b_red|3|contrast:played_order|confirmed_negative"] == 1
    assert counts["contrasts"]["train|b_red|3|contrast:copy_joker_order|missing_screening"] == 1
    assert counts["visible_joker_exposure_not_contrasts"]["train|b_red|3|j_blueprint"] == 1
    assert audit["rival"]["picks"] == [1, 0]
    import pytest
    with pytest.raises(ValueError):
        tl.verify_mechanic_audit(dict(row, screened_rival=[play, [0, 1]]))


def test_mechanic_coverage_reports_screened_not_confirmed_and_schema():
    import pytest
    from label_batch import MECHANIC_SCHEMA
    from short_contract import check_header

    audit = dict(catalogue_available=True, catalogue=["family:PLAY", "family:DISCARD"], screened=["family:PLAY", "family:DISCARD"],
                 screened_exact=["family:PLAY"], screened_survival_exact=[], selected=["family:PLAY"], context={"jokers": []})
    row = dict(root=dict(deck="b_blue", ante=4, mechanic_audit=audit), status="abstain")
    c = tl.mechanic_coverage([row], [True])["contrasts"]
    assert c["held|b_blue|4|family:PLAY|abstained"] == 1
    assert c["held|b_blue|4|family:DISCARD|missing_confirmation"] == 1
    with pytest.raises(ValueError):
        check_header({}, {"mechanic_schema": MECHANIC_SCHEMA})



def test_nomination_receipt_is_not_confirmation_or_cash_training():
    import pytest
    from label_batch import race_nomination
    from short_contract import SCOUT_SCHEMA, check_header, estimate

    endpoint = [3, 3, 2, 13, 7.5, 8.0, 9]
    own = [0, 3, 1, 0, 1, 4., .2, .3, endpoint, [1, 0, 1, "blind_clear"], True]
    rival = [0, 3, 1, 0, 1, 7., .19, .29, endpoint, [1, 0, 1, "blind_clear"], True]
    a, b = [own] * 8, [rival] * 8
    nomination = race_nomination(a, b, True)
    assert nomination["reason"] == "economic_scout" and nomination["paired"]["cash"] == 3
    assert estimate(a, b, "survival", 8)["direction"] == "abstain"
    assert estimate(a, b, "capacity", 8)["direction"] == "abstain"
    root = dict(action=0, picks=[1])
    row = dict(root=root, screened_rival=[1, [1]], race=[[[0, [1]], a], [[1, [1]], b]], race_nomination=nomination)
    tl.verify_nomination(row, True, 8)
    with pytest.raises(ValueError):
        tl.verify_nomination(row, True, 9)
    with pytest.raises(ValueError):
        tl.verify_nomination(dict(row, race_nomination={"reason": "confirmed"}), True, 8)
    with pytest.raises(ValueError):
        check_header({}, {"scout_schema": SCOUT_SCHEMA})
    assert race_nomination([None]*8, b, True)["reason"] == "incomplete_screening"


def test_direct_preference_gradient_at_vanishing_prior_pair_mass():
    for mass in (1., 1e-4, 1e-8, 1e-10):
        lp = torch.tensor([[mass * .9, mass * .1]]).log().requires_grad_()
        tl.paired_preference(lp, torch.tensor([.8])).backward()
        assert torch.allclose(lp.grad, torch.tensor([[.9, -1.15]]), atol=1e-5)
    action = torch.tensor(-2., requires_grad=True)
    pointer = torch.tensor([-1., -15.], requires_grad=True)
    tl.paired_preference((action + pointer)[None, :], torch.tensor([.5])).backward()
    assert torch.isclose(action.grad, torch.tensor(-.25)) and pointer.grad[0] > .99 and pointer.grad[1] < -1.24


def test_full_retention_detects_compensating_joint_drift_and_selects_anchors():
    teacher = {"action_logp": torch.log(torch.tensor([[.7, .3], [.8, .2]])), "pointer_rows": torch.tensor([1]),
               "pointer_active": torch.ones((1, 1), dtype=torch.bool), "pointer_logp": torch.log(torch.tensor([[[.25, .75]]]))}
    student = {**teacher, "action_logp": torch.log(torch.tensor([[.3, .7], [.4, .6]])),
               "pointer_logp": torch.log(torch.tensor([[[.5, .5]]]))}
    assert torch.isclose(teacher["action_logp"][1, 0] + teacher["pointer_logp"][0, 0, 0],
                         student["action_logp"][1, 0] + student["pointer_logp"][0, 0, 0])
    assert tl.distribution_retention(teacher, student, start=1) > .4
    assert tl.distribution_retention(teacher, teacher) == 0
    assert tl.distribution_retention(teacher, {**teacher, "action_logp": student["action_logp"]}, start=1) > 0
