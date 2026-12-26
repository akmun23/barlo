"""Preserve valid-token math, parameter identity and the stock gradient path."""
import pytest

torch=pytest.importorskip('torch')
pytest.importorskip('antezero_agent.models.policy')


def test_compact_valid_tokens_and_parameter_identity():
    from antezero_agent.models.layers import FastEncoder, FastEncoderLayer

    from barlo.cpu_eval import CompactCPUEncoder

    torch.manual_seed(8)
    stock=FastEncoder(FastEncoderLayer(32,4),2).eval()
    wrapper=CompactCPUEncoder(stock)
    assert list(stock.state_dict())==list(wrapper.state_dict())
    assert all(a is b for a,b in zip(stock.parameters(),wrapper.parameters()))
    x=torch.randn(4,9,32)
    pad=torch.tensor([[False]*9,[False]*4+[True]*5,[False]*7+[True]*2,[False]*2+[True]*7])
    with torch.no_grad():
        expected=stock(x,pad)
        actual=wrapper(x,pad)
        torch.testing.assert_close(actual[~pad],expected[~pad],rtol=1e-6,atol=1e-6)
        torch.testing.assert_close(wrapper(x[:1],pad[:1]),stock(x[:1],pad[:1]),rtol=0,atol=0)
    torch.testing.assert_close(wrapper(x,pad),stock(x,pad),rtol=0,atol=0)


def test_greedy_eval_real_model_parity(monkeypatch):
    """Only runs with the verified local published weights; never downloads."""
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    from antezero_agent.env import BalatroEnv, env_kwargs
    from antezero_agent.models import load as load_model

    from barlo import cpu_eval
    from barlo.cpu_eval import enable_cpu_eval_compaction, greedy_eval_step
    from barlo.eval import DEFAULTS
    from barlo.models.registry import get_entry, resolve_cache_path
    entry = get_entry('barlo-general')
    weights = resolve_cache_path(entry)
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != entry.sha256:
        pytest.skip('verified general model not present in the local cache')
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'models/barlo_general/config.json').read_text())
    opts = env_kwargs({**DEFAULTS, **config})
    envs = [BalatroEnv(**opts) for _ in range(4)]
    try:
        for i, env in enumerate(envs):
            env.set_deck('b_red', 8)
            env.reset(options={'seed_str':str(46440200+i)})
        model, _ = load_model(weights, envs[0].groups, 'cpu')
        model.float().eval()
        assert enable_cpu_eval_compaction(model, torch.device('cpu'))
        picked = unpicked = mixed = False
        picker_sizes = []
        original_picker = cpu_eval._greedy_picker

        def capture_picker(*args):
            picker_sizes.append(len(args[1]))
            return original_picker(*args)

        monkeypatch.setattr(cpu_eval, "_greedy_picker", capture_picker)
        for _ in range(48):
            os = [env._obs() for env in envs]
            x = torch.from_numpy(np.stack([np.concatenate((env.obs_buffer,o['selection'])) for env,o in zip(envs,os)]))
            mask = torch.from_numpy(np.stack([env.action_masks() for env in envs]))
            spec = torch.from_numpy(np.stack([env.sel_specs() for env in envs])).long()
            hctx_np = np.stack([env.hand_ctx() for env in envs])
            hctx = torch.from_numpy(hctx_np).long()
            with torch.no_grad():
                a, _, v, pk, *_ = model.act(x,mask,spec,hctx,hctx_np,amp=False,greedy=True)
                before = len(picker_sizes)
                b, picks, value = greedy_eval_step(model,x,mask,spec,hctx,hctx_np)
            vi = model.sel_vmap[a]
            hi = spec.gather(1, vi.clamp(min=0)[:,None,None].expand(-1,1,3)).squeeze(1)[:,1]
            active = int(((vi>=0)&(hi>=0)).sum())
            assert picker_sizes[before:] == ([active] if active else [])
            mixed |= 0 < active < len(envs)
            assert torch.equal(a,b) and torch.equal(pk,picks) and torch.equal(v,value)
            picked |= bool((picks>=0).any())
            unpicked |= bool((picks<0).all())
            for i,env in enumerate(envs):
                _,_,term,tr,_=env.step((int(a[i]),[int(k) for k in pk[i] if k>=0]))
                if term or tr:
                    env.reset(options={'seed_str':str(46440300+i)})
        assert picked and unpicked and mixed
    finally:
        for env in envs:
            env.close()


def test_unverified_encoder_uses_stock_act():
    from barlo.cpu_eval import greedy_eval_step

    class Model:
        enc = object()
        training = False
        pick_cards = None

        def act(self, x, mask, spec, hctx, hctx_np, **kwargs):
            assert kwargs["greedy"] and not kwargs["amp"]
            return torch.tensor([2]), None, torch.tensor([3.0]), torch.full((1,5), -1), None, None

    a, picks, value = greedy_eval_step(Model(), torch.zeros(1,3), torch.ones(1,4,dtype=torch.bool),
                                       torch.zeros(1,1,3,dtype=torch.long), torch.zeros(1,2,dtype=torch.long), None)
    assert a.tolist() == [2] and picks.tolist() == [[-1]*5] and value.tolist() == [3.0]
