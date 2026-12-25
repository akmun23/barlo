"""Research-only parity of host bucket scheduling and greedy rollout outputs."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("antezero_agent")

import experiment_multihorizon as mh  # noqa: E402
import puzzle_rollout_compute as roll  # noqa: E402
from antezero_agent.models.policy import Policy  # noqa: E402
from puzzle_views import first_views  # noqa: E402


@pytest.fixture
def native_batch():
    torch.manual_seed(19)
    groups, views = first_views(["b_red"] * 6)
    model = Policy(groups, d=32, layers=1, heads=4, deck_emb=True).eval()
    with torch.no_grad():
        model.sel_q[2].weight.normal_(std=0.1)
    return model, tuple(np.stack(z) for z in zip(*views, strict=True))


def tensors(outputs):
    return [t for v in outputs for t in (v if isinstance(v, tuple) else (v,))]


@pytest.mark.parametrize("buckets", [1, 2, 4])
@torch.no_grad()
def test_host_bucket_plan_matches_stock_exactly(native_batch, buckets):
    model, (obs, sel, _, _, _) = native_batch
    # Exercise tag and special-deck token lengths even in this short fixture.
    off, _, _ = model.g["deck"]
    obs[1, off + 4] = 1
    obs[1, model.g["tags"][0]] = 1
    x = torch.from_numpy(np.concatenate([obs, sel], 1))
    assert np.array_equal(roll.host_token_lengths(model, obs), model.row_lens(x).numpy())
    model.len_buckets = buckets
    ref, got = model(x, extra=True), roll.host_forward(model, x, obs)
    assert all(torch.equal(a, b) for a, b in zip(tensors(ref), tensors(got), strict=True))


@torch.no_grad()
def test_greedy_rollout_preserves_order_and_only_requests_shop_values(native_batch):
    model, (obs, sel, mask, spec, hctx) = native_batch
    # The critic gate is tested independently of game-phase transitions. Mark
    # two observations as requested leaves while keeping the same actor inputs
    # and legal mask for both implementations.
    obs[::5, mh.SHOP] = 1
    x = torch.from_numpy(np.concatenate([obs, sel], 1))
    sp, hc = torch.from_numpy(spec).long(), torch.from_numpy(hctx).long()
    a, _, v, pk, _, _ = model.act(x, torch.from_numpy(mask).bool(), sp, hc, hctx, greedy=True)
    out = model(x, extra=True)
    feat = torch.cat([out[3][:, 0].float(), v.float()[:, None], x[:, :48]], 1)
    calls = []

    def win(z):
        calls.append(len(z))
        return z.mean(1).sigmoid()

    ref = win(feat).numpy()
    calls.clear()
    result = roll.greedy_rollout(SimpleNamespace(model=model, dev=torch.device("cpu")),
                                 SimpleNamespace(win=win), obs, sel, mask, spec, hctx, shop=mh.SHOP, amp=False)
    aa, pp, ww = result
    leaves = obs[:, mh.SHOP] == 1
    assert calls == [int(leaves.sum())]
    assert np.array_equal(aa, a.numpy()) and np.array_equal(pp, pk.numpy())
    assert np.isnan(ww[~leaves]).all()
    np.testing.assert_array_equal(ww[leaves], ref[leaves])


@torch.no_grad()
def test_shared_actor_preserves_collection_features_and_logp(native_batch):
    model, (obs, sel, mask, spec, hctx) = native_batch
    net = SimpleNamespace(model=model, dev=torch.device("cpu"))
    x = torch.from_numpy(np.concatenate([obs, sel], 1))
    legal = torch.from_numpy(mask).bool()
    a, _, v, pk, _, _ = model.act(x, legal, torch.from_numpy(spec).long(),
                                    torch.from_numpy(hctx).long(), hctx, greedy=True)
    ref = model(x, extra=True)
    feat = torch.cat([ref[3][:, 0].float(), v.float()[:, None], x[:, :48]], 1)
    lp = model.action_dist(ref[0], ref[3], legal)[0].numpy()
    aa, pp, _, ff, ll = roll.greedy_actor(net, obs, sel, mask, spec, hctx,
                                            amp=False, features=True, logp=True)
    np.testing.assert_array_equal(aa, a.numpy())
    np.testing.assert_array_equal(pp, pk.numpy())
    torch.testing.assert_close(ff, feat, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ll, lp, rtol=1e-5, atol=1e-5)
    _, _, _, ff, ll = roll.greedy_actor(net, obs, sel, mask, spec, hctx, amp=False)
    assert ff is None and ll is None

@torch.no_grad()
def test_logged_distribution_is_the_one_that_chose_the_action(native_batch, monkeypatch):
    model, buffers = native_batch
    original = roll.action_logp
    calls = []

    def track(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(roll, "action_logp", track)
    a, _, _, _, lp = roll.greedy_actor(SimpleNamespace(model=model, dev=torch.device("cpu")),
                                        *buffers, amp=False, features=False, logp=True)
    assert len(calls) == 1
    np.testing.assert_array_equal(a, lp.argmax(1))
    np.testing.assert_array_equal(lp, calls[0].numpy())
