"""Successor packet and actor CPU tests. No trained checkpoint required."""
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
import successor_actor as s
import torch
from torch import nn


def zones(counts):
    return np.array([(*r, *([0]*7)) for r in counts], np.int32)


def resources(n):
    return np.tile(np.array([4,3,52,1,0,0,0,.7,.15,.15,0,0,1,0,2],np.float32),(n,1))


def packet(counts, orders=()):
    n = len(counts)
    q = np.full((n, s.PROPOSALS, 24), -1, np.int32)
    f = np.zeros((n, s.PROPOSALS, 6), np.float32)
    v = np.zeros((n, s.PROPOSALS), bool)
    sel = np.full((n, s.PROPOSALS), -1, np.int32)
    masks = np.zeros((n, s.PROPOSALS), np.int32)
    plays = np.zeros((n, s.PLAYS), np.int32)
    for row, col, kind, order in orders:
        q[row, col, :len(order)] = order
        f[row, col, 0], v[row, col], sel[row, col] = 2., True, kind
        masks[row, col], plays[row, 0] = 3, 3
    history = np.zeros((n,s.CONTEXT_SIZE),np.float32)
    s.context_view(history,"source_availability")[:] = 1
    s.context_view(history,"joker_memory")[:,0] = 1
    s.context_view(history,"hidden_slot_marks")[:,0] = 1
    s.context_view(history,"resource_context")[:]=resources(n)
    return s.Packet(np.zeros((n, s.GLOB), np.float32), np.zeros((n, s.ROWS, s.COLS), np.float32),
                    plays, np.zeros((n, s.PLAYS, 2), np.float32),
                    history, q, f, v, sel, masks, zones(counts)).validate()


def fixture(n):
    torch.manual_seed(9)
    actions, sels = list(s.CANONICAL_ACTIONS), list(s.CANONICAL_SELECTORS)
    vmap = torch.full((len(actions),), -1, dtype=torch.long)
    for i, a in enumerate(sels):
        vmap[actions.index(a)] = i
    ht, he = s.hs.verb_targets(sels)
    d = 2
    m = SimpleNamespace(actions=actions, sel_verbs=sels, sel_vmap=vmap,
                        sel_ht=torch.tensor(ht), sel_he=torch.tensor(he),
                        jmove_mask=torch.zeros(len(actions), dtype=torch.bool), jmove_gate=lambda a: torch.zeros(n, 1),
                        sel_verb_reorder_jokers=20, d=d, sel_verb=nn.Embedding(len(sels), d),
                        sel_q=nn.Linear(2*d, d), sel_k=nn.Identity(), sel_cond=nn.Identity(),
                        hand_emb=nn.Embedding(13, d), sel_stop=torch.zeros(d),
                        _prep_hand_info=lambda _: None, _eval_hand=lambda p, _: torch.full((len(p),), 12, dtype=torch.long),
                        computed=SimpleNamespace(pick=lambda f: torch.zeros(*f.shape[:-1], 1),
                                                 successor_order=s.OrderAdapter(),ordered_prefix=s.OrderedPrefix(d,s.WIDTH)))
    out = (torch.randn(n, len(actions)), None, torch.randn(n, 24, d), torch.randn(n, d),
           (torch.zeros(n, 1), torch.zeros(n, 1)), torch.randn(n, 20, d))
    return m, out


def root_inputs(n, action, selector, sizes):
    mask = torch.zeros(n, s.N_ACTIONS, dtype=torch.bool)
    mask[:, action] = True
    spec = torch.full((n, s.N_SELECTORS, 3), -1, dtype=torch.long)
    for i, (lo, hi, bits) in enumerate(sizes):
        spec[i, selector] = torch.tensor([lo, hi, bits])
    ctx = np.zeros((n, 32), np.int32)
    return mask, spec, ctx


def test_width_exact_routes_fresh_actor():
    n=2
    m,out=fixture(n)
    mask,spec,ctx=root_inputs(n,s.JOKER_ACTION,s.JOKER_SELECTOR,[(5,5,31)]*n)
    c=packet([(8,5)]*n).device("cpu",ctx)
    for sample in (False,True):
        a,pk,lp,_=s.macros(m,out,c,mask,spec,ctx,sample=sample)
        assert (pk[:,5:]==-1).all()
        assert all(sorted(row[:5].tolist())==list(range(5)) for row in pk)
        assert torch.equal(s.macros(m,out,c,mask,spec,ctx,forced=(a,pk))[2],lp)

@pytest.mark.parametrize("size", [2, 3])
def test_ordered_witness_and_small_discard_marginal(size):
    m, out = fixture(2)
    action, selector = s.CANONICAL_ACTIONS.index("DISCARD"), s.CANONICAL_SELECTORS.index("DISCARD")
    mask, spec, ctx = root_inputs(2, action, selector, [(1, 5, 255)] * 2)
    c = packet([(8, 0)] * 2).device("cpu", ctx)
    order = torch.full((2, s.WIDTH), -1)
    target = [6, 1, 4][:size]
    order[0, :size], order[1, :size] = torch.tensor(target), torch.tensor(target[::-1])
    r, act, vi = torch.arange(2), torch.full((2,), action), torch.full((2,), selector)
    for k in range(2):  # both rows show the same cards
        out[2][k], out[3][k] = out[2][0], out[3][0]

    witness, lp, _ = s.choose(m, out, c, r, act, vi, *spec[r, vi].unbind(1), ctx, forced_order=order)
    assert torch.equal(witness, order)
    assert lp[0] != lp[1]
    marginal = s.discard_set_logp(m, out, c, r, act, vi, *spec[r, vi].unbind(1), ctx, order, size)
    paths = torch.from_numpy(np.stack([s.pad_macro(action, p) for p in permutations(target)])).long()
    lane = torch.zeros(len(paths), dtype=torch.long)
    act_path, vi_path = act[lane], vi[lane]
    path_lp = s.choose(m, out, c, lane, act_path, vi_path, *spec[lane, vi_path].unbind(1),
                       ctx, forced_order=paths)[1]
    assert torch.allclose(marginal, torch.logsumexp(path_lp, dim=0).expand(2))
    assert torch.all(marginal <= 1e-6)


def test_native_small_discard_permutations_same_transition():
    from antezero_agent.env import ACTIONS, BalatroVecEnv

    from barlo.eval import research_options

    cases = [(deck, size) for deck in ("b_black", "b_erratic", "b_painted") for size in (2, 3)]
    n = sum(2 if size == 2 else 6 for _, size in cases)
    env = BalatroVecEnv(n, threads=1, record=True, **s.exact_options(research_options()))
    try:
        core = env._core
        buf = (env._obs, env._sel, env._masks, env._specs, env._hctx)
        seeds = np.full(n, 271000041001, np.uint64)
        groups, start = [], 0
        for deck, size in cases:
            count = 2 if size == 2 else 6
            group = list(range(start, start + count))
            groups.append((size, group))
            for i in group:
                env.set_deck(i, deck, 8)
            start += count
        active = np.ones(n, np.uint8)
        core.reset_active(seeds, active, *buf)
        action = np.full(n, ACTIONS.index("SELECT_BLIND"), np.int32)
        picks = np.full((n, s.WIDTH), -1, np.int32)
        assert not core.step_active(action, picks, active, *buf)["illegal"].any()
        action.fill(ACTIONS.index("DISCARD"))
        for size, group in groups:
            bits = int(env._specs[group[0], s.CANONICAL_SELECTORS.index("DISCARD"), 2])
            slots = [j for j in range(s.WIDTH) if bits & (1 << j)][:size]
            assert len(slots) == size
            for j, order in zip(group, permutations(slots), strict=True):
                picks[j, :size] = order
        info = core.step_active(action, picks, active, *buf)
        assert not info["illegal"].any() and not info["truncated"].any()
        scripts = core.recorded_scripts(list(range(n)))
        for _, group in groups:
            for j in group[1:]:
                assert all(np.array_equal(x[group[0]], x[j]) for x in buf)
                assert all(np.array_equal(x[group[0]], x[j]) for x in info.values())
                assert scripts[group[0]] == scripts[j]
    finally:
        env.close()


def test_greedy_prefix_subset_mass_is_not_set_probability():
    first = torch.tensor([0.5, 0.5])
    continuation = torch.tensor([1.0, 0.0])
    exact = torch.logsumexp(first.log() + continuation.log(), dim=0).exp()
    greedy_prefix_proxy = first.sum() * continuation[0]
    assert exact == 0.5 and greedy_prefix_proxy == 1.0


@pytest.mark.parametrize("action,selector,size", [(s.JOKER_ACTION, 20, 7), (s.HAND_ACTION, 32, 24)])
def test_full_permutation_order_prefix_and_grad(action, selector, size):
    m, out = fixture(1)
    mask, spec, ctx = root_inputs(1, action, selector, [(size, size, (1 << size)-1)])
    counts = [(size, 7)] if selector == 32 else [(8, size)]
    target = list(reversed(range(size)))
    c = packet(counts, [(0, 0, selector, target)]).device("cpu", ctx)
    a, p, lp, _ = s.macros(m, out, c, mask, spec, ctx, sample=True)
    assert sorted(p[0, :size].tolist()) == list(range(size))
    _, _, exact_lp, _ = s.macros(m, out, c, mask, spec, ctx, forced=(a, p))
    assert torch.equal(lp, exact_lp)
    (-exact_lp.mean()).backward()
    assert torch.isfinite(m.sel_q.weight.grad).all()
    assert m.computed.ordered_prefix.position.grad.abs().sum()>0
    assert m.computed.ordered_prefix.ordinal.weight.grad.abs().sum()>0
    m.computed.successor_order.pick.weight.data[0, 0] = 100
    _, preferred, _, _ = s.macros(m, out, c, mask, spec, ctx)
    assert preferred[0, :size].tolist() == target
    # Legal identity and unknown permutation still possible, not forced by table.
    identity = torch.from_numpy(s.pad_macro(action, range(size))[None]).long()
    assert torch.isfinite(s.macros(m, out, c, mask, spec, ctx, forced=(a, identity))[2]).all()
    malformed = identity.clone()
    malformed[0, 1] = malformed[0, 0]
    with pytest.raises(ValueError, match="invalid ordered"):
        s.macros(m, out, c, mask, spec, ctx, forced=(a, malformed))


def test_bell_explicit_play_and_death_order():
    m, out = fixture(1)
    ctx = np.zeros((1, 32), np.int32)
    ctx[0, :3] = [1024 | 2, 1024 | 4 | 512, 1024 | 6]
    ctx[0, 24:30] = [3, 0, 0, 0, 1, 5]
    c = packet([(3, 2)]).device("cpu", ctx)
    # Death target pair: the locked card can occur on either side, always included.
    act = s.CANONICAL_ACTIONS.index("USE_CONS_0")
    for order in ([0, 1], [1, 0]):
        legal, spec, _ = root_inputs(1, act, 2, [(2, 2, 7)])
        pk = torch.from_numpy(s.pad_macro(act, order)[None]).long()
        assert torch.isfinite(s.macros(m, out, c, legal, spec, ctx, forced=(torch.tensor([act]), pk))[2]).all()
    pk = torch.from_numpy(s.pad_macro(act, [0, 2])[None]).long()
    with pytest.raises(ValueError, match="invalid ordered"):
        s.macros(m, out, c, legal, spec, ctx, forced=(torch.tensor([act]), pk))
    legal, spec, _ = root_inputs(1, 0, 0, [(1, 3, 7)])
    for order in ([1], [0, 1], [1, 0]):
        pk = torch.from_numpy(s.pad_macro(0, order)[None]).long()
        assert torch.isfinite(s.macros(m, out, c, legal, spec, ctx, forced=(torch.tensor([0]), pk))[2]).all()
    pk = torch.from_numpy(s.pad_macro(0, [0])[None]).long()
    with pytest.raises(ValueError, match="invalid ordered"):
        s.macros(m, out, c, legal, spec, ctx, forced=(torch.tensor([0]), pk))


def native_receipt_fixture():
    native = SimpleNamespace(
        balatro_selection_limits=lambda:s.LIMITS,
        balatro_public_context_schema=lambda:[x for x in s.CONTEXT_LAYOUT if x[0] != "source_availability"],
        balatro_actor_zone_limits=lambda:s.ZONE_LIMITS,
        balatro_hands=lambda:s.NATIVE_HAND_NAMES,
        balatro_action_names=lambda:s.CANONICAL_ACTIONS,
        balatro_action_selection_map=lambda:s.NATIVE_SELECTOR_MAP,
        balatro_fool_center_map=s.fool_center_map,
    )
    actions, selectors = list(s.CANONICAL_ACTIONS),list(s.CANONICAL_SELECTORS)
    sha="a"*64
    meta=s.native_receipt_fields(sha)
    return native,actions,selectors,sha,meta


def test_native_contract_and_overflow_not_loss():
    native,actions,selectors,sha,receipt = native_receipt_fixture()
    s.validate_native(native, actions, selectors, receipt, sha)
    with pytest.raises(ValueError, match="contract"):
        s.validate_native(native, actions, selectors, dict(receipt, picks=5), sha)
    with pytest.raises(s.CapacityOverflow, match="hand=25 > 24"):
        packet([(25, 2)])
    flags = np.array([[0, 0, 1, 0, 1, 0]], np.uint8)
    with pytest.raises(ValueError, match="overflow"):
        s.transition_flags(flags, [True])
    with pytest.raises(ValueError, match="width"):
        s.unpack_macro(0, np.zeros(5, np.int32))
    with pytest.raises(ValueError, match="macro"):
        s.pad_macro(0, range(6))
    with pytest.raises(ValueError, match="permutation"):
        packet([(8, 7)], [(0, 0, 20, [0, 2, 1])])

def test_single_combined_packet_and_exact_native_mask_provenance():
    source = packet([(3, 2)] * 2, [(0, 0, 20, [1, 0]), (1, 0, 20, [1, 0])])
    availability = s.context_view(source.history, "source_availability")
    availability[1, 1] = 0

    def contexts(lanes, counts, history):
        counts[:] = source.zone_counts[lanes]
        history[:] = source.history[lanes]

    def orders(lanes, plays, *tables):
        np.testing.assert_array_equal(plays, source.plays[lanes])
        for table, expected in zip(tables, source.arrays()[5:10], strict=True):
            table[:] = expected[lanes]

    obs = SimpleNamespace(
        actor_public_config=lambda: (True, False),
        computed=lambda active, g, i, p, v: p.__setitem__((slice(None), 0), 3),
        public_contexts_into=contexts,
        public_orders_into=orders,
    )
    b = s.Buffers(obs, 2)
    with pytest.raises(s.UnsupportedPublicEvidence, match="run-history-unknown") as e:
        b.rows(np.ones(2,np.uint8),[1,0])
    assert e.value.details == ((1,"run-history-unknown"),)
    assert e.value.contexts[1].shape == (673,)
    availability[1, 1] = 1
    p = b.rows(np.ones(2, np.uint8), [1, 0])
    assert p.order_valid.sum() == 2 and np.all(s.context_view(p.history, "source_availability") == 1)
    c = p.device("cpu", np.zeros((2,32), np.int32))
    assert "public_history" in c and "order" in c
    source.order_masks[0, 0] = 4
    with pytest.raises(ValueError, match="unqualified"):
        b.rows(np.ones(2, np.uint8), [0, 1])


def test_fresh_actor_checkpoint_contract(monkeypatch):
    import antezero_sim
    from antezero_agent.models import policy
    groups,_=antezero_sim.balatro_obs_layout()
    monkeypatch.setattr(policy,"ACTIONS",list(s.CANONICAL_ACTIONS))
    monkeypatch.setattr(policy,"SEL_VERBS",list(s.CANONICAL_SELECTORS))
    original=policy.Policy(groups,d=8,layers=1,heads=2).state_dict()
    new=s.initialize_model(policy.Policy(groups,d=8,layers=1,heads=2))
    state=new.state_dict()
    restored=s.initialize_model(policy.Policy(groups,d=8,layers=1,heads=2),state)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in state.items())
    with pytest.raises(ValueError,match="shape"):
        s.initialize_model(policy.Policy(groups,d=8,layers=1,heads=2),original)


def test_exact_next_condition_differs_for_same_set_order():
    m,out=fixture(2)
    mask,spec,ctx=root_inputs(2,s.JOKER_ACTION,s.JOKER_SELECTOR,[(4,4,15)]*2)
    c=packet([(6,4)]*2).device("cpu",ctx)
    # Equal selected embeddings for slots0/1; all rows otherwise identical.
    out[5][:]=out[5][0].clone()
    out[5][:,1]=out[5][:,0].clone()
    out[5][:,2]=torch.tensor([1.,-1.])
    out[5][:,3]=torch.tensor([-1.,1.])
    out[3][:]=out[3][0].clone()
    with torch.no_grad():
        m.computed.ordered_prefix.ordinal.weight.zero_()
        m.computed.ordered_prefix.ordinal.weight[0,0]=1
        m.computed.ordered_prefix.ordinal.weight[1,1]=1
    captured=[]
    def capture(q):
        captured.append(q.detach().clone())
        return q
    m.sel_cond=capture
    orders=torch.from_numpy(np.stack([s.pad_macro(s.JOKER_ACTION,p) for p in ([0,1,2,3],[1,0,2,3])])).long()
    s.macros(m,out,c,mask,spec,ctx,forced=(torch.full((2,),s.JOKER_ACTION),orders))
    assert not torch.equal(captured[2][0],captured[2][1])
    # q0 and candidate keys are identical across rows, so this is the
    # actual third-pick logit contrast (common d**-0.5 omitted).
    delta=out[5][0,2:4]@(captured[2][0]-captured[2][1])
    assert delta[0]!=delta[1]


def test_fresh_small_encoder_exact_action_mask_and_occupancy(monkeypatch):
    import antezero_sim
    from antezero_agent.models import policy
    groups,size=antezero_sim.balatro_obs_layout()
    monkeypatch.setattr(policy,"ACTIONS",list(s.CANONICAL_ACTIONS))
    monkeypatch.setattr(policy,"SEL_VERBS",list(s.CANONICAL_SELECTORS))
    m=s.initialize_model(policy.Policy(groups,d=8,layers=1,heads=2)).eval()
    obs,sel=np.zeros((1,size),np.float32),np.zeros((1,44),np.float32)
    ctx=np.zeros((1,32),np.int32)
    p=packet([(0,0)])
    x=torch.from_numpy(np.concatenate([obs,sel],1))
    with torch.no_grad():
        c=p.device("cpu",ctx)
        out=s.successor_forward(m,x,obs,c)
        mask=torch.zeros((1,s.N_ACTIONS),dtype=torch.bool)
        mask[:,[s.CANONICAL_ACTIONS.index("CASH_OUT"),s.CANONICAL_ACTIONS.index("END_SHOP")]]=True
        expected=s.action_logp(m,out[0],out[3],mask)
        spec=np.tile(np.array([0,-1,0],np.int32),(1,s.N_SELECTORS,1))
        a,picks,lp,_,_=s.actor(m,"cpu",obs,sel,mask.numpy().astype(np.uint8),spec,ctx,p)
        assert a.item()==expected.argmax().item() and (picks==-1).all() and lp.item()==expected.max().item()
        bad=obs.copy()
        bad[0,m.g["counts"][0]]=1
        with pytest.raises(ValueError,match="occupancy"):
            s.actor(m,"cpu",bad,sel,mask.numpy().astype(np.uint8),spec,ctx,p)


def test_masked_context_is_verified_again_at_learner_boundary():
    p = packet([(3, 2)])
    memory = s.context_view(p.history, "joker_memory")
    memory[0, 0] = 0
    memory[0, 1] = 1
    with pytest.raises(ValueError, match="masked"):
        p.validate()
    memory[0, 0] = 1
    p.validate()
    memory[0, 1] = 3
    with pytest.raises(ValueError, match="masked"):
        p.validate()
    memory[0, 1] = 1
    history = s.context_view(p.history, "run_history")
    s.context_view(p.history,"source_availability")[0,1] = 0
    history[0, 0] = 1
    with pytest.raises(ValueError, match="masked"):
        p.validate()
    s.context_view(p.history, "source_availability")[0, 1] = 1
    p.validate()
    copy = s.context_view(p.history, "copy_history")
    copy[0, :3] = [.5, 0., 1.]
    copy[0, 26] = 1.  # visible exact evidence in third slot
    p.validate()
    copy[0, 0] = .25  # bad unknown probability, not .5 public prior
    with pytest.raises(ValueError, match="masked"):
        p.validate()
    copy[0, 0], copy[0, 3] = .5, .5  # outside visible hand capacity
    with pytest.raises(ValueError, match="masked"):
        p.validate()


def test_same_width_reordered_segment_receipt_rejected():
    assert s.CONTEXT_SIZE == 673
    native,actions,selectors,sha,meta = native_receipt_fixture()
    s.validate_native(native, actions, selectors, meta, sha)
    reordered = meta["context"][::-1]
    with pytest.raises(ValueError, match="contract"):
        s.validate_native(native, actions, selectors, dict(meta, context=reordered), sha)
    with pytest.raises(ValueError, match="contract"):
        s.validate_native(native, actions, selectors, dict(meta, context_columns=658), sha)


def test_public_pointer_hand_type_known_modifiers_debuffs_and_forced():
    from antezero_agent.models.policy import C_BASE, HAND_CENTERS, Policy
    ranks = torch.tensor([2,4,7,9,13])
    hf = torch.zeros((4,24,3), dtype=torch.long)
    hf[:,:,:][...,0] = C_BASE
    hf[:,:5,1] = ranks
    hf[:,:4,2] = 2  # Hearts
    hf[:,4,2] = 1  # physically Spades
    hf[1,4,0] = HAND_CENTERS["m_wild"]
    hf[2,4,0] = HAND_CENTERS["m_wild"]
    mods = torch.zeros((4,3), dtype=torch.bool)
    chosen = torch.zeros((4,24), dtype=torch.bool)
    chosen[0,:4] = True
    chosen[1:3,:5] = True
    # In row3 card4 is locked: it contributes even before ordered placement.
    chosen[3,:4] = True
    hctx = torch.zeros((4,32),dtype=torch.long)
    hctx[:,:4] = ranks[:4] | (1 << 10) | (1 << 5)
    hctx[:,4] = ranks[4] | (1 << 10) | (1 << 4)
    hctx[0,25] = 1  # publicly known Four Fingers (concealed Joker inventory)
    hctx[2,4] = ranks[4] | (1 << 10) | (15 << 4)  # real nondebuffed Wild
    hctx[3,4] = ranks[4] | (1 << 10) | (1 << 5) | (1 << 9)
    old = Policy._eval_hand(chosen, Policy._prep_hand_info((hf,mods)))
    new = s.public_hand_type(chosen,s.public_hand_info(hctx))
    assert old.tolist() == [11,6,6,11]
    assert new.tolist() == [6,11,6,6]
    # If raw visible features actually carry equivalent facts, the LUT agrees.
    mods[0,0] = True
    hf[1,4,0] = C_BASE
    hf[3,4,2] = 2
    chosen[3,4] = True
    assert torch.equal(new,Policy._eval_hand(chosen,Policy._prep_hand_info((hf,mods))))


def test_full_spec_and_cashout_native_actor_contract():
    mask = np.zeros((2, s.N_ACTIONS),np.uint8)
    spec = np.tile(np.array([0,-1,0],np.int32),(2,s.N_SELECTORS,1))
    # Cashout alongside a legal sale and non-target consumption.
    mask[0,[5,41,71]]=1
    # Another lane has both full reorder gates and legal PLAY.
    mask[1,[s.JOKER_ACTION,s.HAND_ACTION,0]]=1
    spec[1,20]=[7,7,127]
    spec[1,32]=[8,8,255]
    spec[1,0]=[1,5,255]
    s.validate_specs(mask,spec,zones([(0,2),(8,7)]))
    spec[0,0]=[1,5,3]
    with pytest.raises(ValueError,match="stale"):
        s.validate_specs(mask,spec,zones([(0,2),(8,7)]))
    spec[0,0]=[0,-1,0]
    spec[1,20]=[5,5,31]
    with pytest.raises(ValueError,match="order"):
        s.validate_specs(mask,spec,zones([(0,2),(8,7)]))
    flags=np.array([[1,0,0,0,0,0]],np.uint8)
    with pytest.raises(ValueError,match="illegal"):
        s.transition_flags(flags,[1])


@pytest.mark.parametrize("zone", range(len(s.ZONE_LIMITS)))
def test_native_actor_capacity_overflow_each_zone(zone):
    name, limit = s.ZONE_LIMITS[zone]
    counts = np.array([[w for _, w in s.ZONE_LIMITS]],np.int32)
    assert np.array_equal(s.validate_zone_counts(counts,1),counts)
    counts[0,zone] = limit+1
    with pytest.raises(s.CapacityOverflow, match=f"{name}={limit+1} > {limit}") as e:
        s.validate_zone_counts(counts,1,[7])
    assert e.value.details == ((7,name,limit+1,limit),)
    # Unsupported roots must stop before any computed/native actor input.
    def contexts(lanes, output, history):
        output[:] = counts
        history.fill(0)

    core = SimpleNamespace(actor_public_config=lambda:(True,False),public_contexts_into=contexts,
                           computed=lambda *a: pytest.fail("computed an overflow root"))
    with pytest.raises(s.CapacityOverflow,match=name):
        s.Buffers(core,1).rows(np.ones(1,np.uint8),[0])


def test_native_actor_zone_descriptor_and_config_are_exact():
    native,actions,selectors,sha,meta = native_receipt_fixture()
    s.validate_native(native,actions,selectors,meta,sha)
    for wrong in (dict(meta,reorder_mask=True),dict(meta,obs_hide_face_down=False),
                  dict(meta,actor_zones=meta["actor_zones"][::-1]),dict(meta,relation_encoding="raw-id")):
        with pytest.raises(ValueError,match="contract"):
            s.validate_native(native,actions,selectors,wrong,sha)
    native.balatro_actor_zone_limits=lambda:s.ZONE_LIMITS[:-1]
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,actions,selectors,meta,sha)
    with pytest.raises(ValueError,match="occupancy"):
        s.validate_zone_counts([[24,20]],1)
    assert s.exact_options({}) == {"reorder_mask":False,"obs_hide_face_down":True}
    with pytest.raises(ValueError,match="reorder_mask"):
        s.exact_options({"reorder_mask":True})


def test_forced_source_dispositions_are_not_dropped_or_misclassified():
    n=6
    m=np.zeros((n,s.N_ACTIONS),np.uint8)
    sp=np.tile(np.array([0,-1,0],np.int32),(n,s.N_SELECTORS,1))
    ctx=np.zeros((n,32),np.int32)
    ctx[1:4,:2]=[1024|2,1024|4|512]
    ctx[1:4,24:30]=[2,0,0,0,1,2]
    # Cashout sole action; mandatory singleton PLAY; two-card mandatory
    # order choice; explicit ordered Death; forced implicit DISCARD; action choice.
    m[0,5]=1
    m[1,0]=1
    sp[1,0]=[1,1,2]
    ctx[1,29]=1
    m[2,0]=1
    sp[2,0]=[2,2,3]
    ctx[2,28]=2
    m[3,71]=1
    sp[3,2]=[2,2,3]
    m[4,1]=1
    sp[4,1]=[0,0,0]
    m[5,[5,41]]=1
    a=np.array([5,0,0,71,1,5],np.int32)
    p=np.stack([s.pad_macro(act, order) for act,order in zip(a,[[],[1],[0,1],[1,0],[],[]],strict=True)])
    occupancy=zones([(0,2),(2,2),(2,2),(2,2),(1,2),(0,2)])
    assert s.decision_disposition(m,sp,ctx,occupancy,a,p)==[
        "deterministic-action","deterministic-selection","pointer-choice","pointer-choice",
        "deterministic-selection","action-choice"]
    bad=p.copy()
    bad[1]=s.pad_macro(0,[0])
    with pytest.raises(ValueError,match="pointer"):
        s.decision_disposition(m,sp,ctx,occupancy,a,bad)


def test_hidden_marks_exact_ranges_relation_semantics_and_unavailable():
    p = packet([(3,2)])
    available, raw = s.hidden_slot_view(p.history)
    raw[0,0]=[1,1,1,1,1,1,0,123] # known base, no edition/seal, suit/rank bit
    raw[0,1]=[1,1,1,1,1,1,0,123] # public equality to slot0
    p.validate()
    first=s.encoder_context(p.history)
    raw[0,:2,7]=999
    second=s.encoder_context(p.history)
    assert np.array_equal(first,second)
    assert raw[0,0,7]==999  # native raw evidence not mutated
    raw[0,1,7]=1000
    assert not np.array_equal(first,s.encoder_context(p.history))
    # Stone never reveals original pips; unsupported -1 is not a group.
    raw[0,2]=[1,7,1,1,0,0,0,-1]
    with pytest.raises(ValueError,match="hidden-slot"):
        p.validate() # flag still claims available, contradictory
    available[0]=0
    with pytest.raises(s.UnsupportedPublicEvidence,match="hidden-slot-posterior") as e:
        p.validate()
    assert e.value.details==((0,"hidden-slot-posterior-unsupported"),)
    assert s.hidden_slot_view(e.value.contexts[0][None])[1][0,2,7]==-1
    with pytest.raises(s.UnsupportedPublicEvidence):
        p.device("cpu",np.zeros((1,32),np.int32))
    raw[0,2,4]=1
    with pytest.raises(ValueError,match="hidden-slot"):
        p.validate()
    raw[0,2,4],raw[0,2,7],available[0]=0,0,1
    raw[0,31,0]=1 # outside every addressable actor hand
    with pytest.raises(ValueError,match="hidden-slot"):
        p.validate()


def test_clean_unsupported_root_preserved_before_compute_and_oracle_config_rejected():
    source = packet([(2, 2)])
    s.context_view(source.history, "hidden_slot_marks")[0, 0] = 0

    def contexts(lanes, counts, history):
        counts[:] = source.zone_counts[lanes]
        history[:] = source.history[lanes]

    core=SimpleNamespace(
        actor_public_config=lambda:(True,False),
        public_contexts_into=contexts,
        computed=lambda *a:pytest.fail("computed an unsupported hidden root"),
    )
    b=s.Buffers(core,1)
    with pytest.raises(s.UnsupportedPublicEvidence,match="hidden-slot-posterior") as e:
        b.rows(np.array([1],np.uint8),[0])
    assert len(e.value.contexts)==1
    for cfg in ((False,False),(True,True)):
        core.actor_public_config=lambda:cfg
        with pytest.raises(ValueError,match="exact public"):
            s.Buffers(core,1)
    with pytest.raises(ValueError,match="hide_face_down"):
        s.exact_options({"obs_hide_face_down":False})


def test_full_canonical_native_table_cannot_self_attest_swapped_slots():
    native,actions,selectors,sha,meta = native_receipt_fixture()
    assert tuple(actions) == s.CANONICAL_ACTIONS and tuple(selectors) == s.CANONICAL_SELECTORS
    s.validate_native(native,actions,selectors,meta,sha)
    # A caller-forged, internally consistent receipt is not independent proof.
    a=actions.copy()
    i,j = a.index("BUY_0"),a.index("BUY_1")
    a[i],a[j]=a[j],a[i]
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,a,selectors,dict(meta,actions=a),sha)
    a,v=actions.copy(),selectors.copy()
    i,j=a.index("USE_CONS_0"),a.index("USE_CONS_1")
    a[i],a[j]=a[j],a[i]
    v[2],v[3]=v[3],v[2]
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,a,v,dict(meta,actions=a,selectors=v),sha)
    native.balatro_action_names=lambda:a
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,actions,selectors,meta,sha)
    native.balatro_action_names=lambda:s.CANONICAL_ACTIONS
    bad=list(s.NATIVE_SELECTOR_MAP)
    bad[71],bad[72]=(71,3),(72,2)
    native.balatro_action_selection_map=lambda:bad
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,actions,selectors,meta,sha)


def test_model_dispatch_must_match_native_even_with_correct_action_names(monkeypatch):
    import antezero_sim
    from antezero_agent.models import policy
    groups,_=antezero_sim.balatro_obs_layout()
    monkeypatch.setattr(policy,"ACTIONS",list(s.CANONICAL_ACTIONS))
    monkeypatch.setattr(policy,"SEL_VERBS",list(s.CANONICAL_SELECTORS))
    m=policy.Policy(groups,d=8,layers=1,heads=2)
    s.validate_model_mapping(m)
    m.aslot[8],m.aslot[9]=m.aslot[9].clone(),m.aslot[8].clone()
    with pytest.raises(ValueError,match="aslot dispatch"):
        s.validate_model_mapping(m)
    m.aslot[8],m.aslot[9]=m.aslot[9].clone(),m.aslot[8].clone()
    m.sel_vmap[71]=3
    with pytest.raises(ValueError,match="selector dispatch"):
        s.validate_model_mapping(m)


def test_multi_action_root_must_validate_complete_actual_pointer_path():
    n=3
    m=np.zeros((n,s.N_ACTIONS),np.uint8)
    sp=np.tile(np.array([0,-1,0],np.int32),(n,s.N_SELECTORS,1))
    ctx=np.zeros((n,32),np.int32)
    ctx[:,:3]=[1024|2,1024|2,1024|4]
    ctx[:,24:30]=[3,0,0,0,1,3]
    # Two equal ranks exist, but the incumbent actually selects one rank2
    # and one rank4. A separate legal DISCARD cannot excuse the wrong declaration.
    m[0,[151,1]]=1
    sp[0,31]=[1,3,7]
    sp[0,1]=[1,3,7]
    # Death and PLAY both have a locked slot1 that must be explicitly placed.
    ctx[1:,1] |= 512
    m[1,[71,0]]=1
    sp[1,2]=[2,2,7]
    sp[1,0]=[1,3,7]
    m[2,[0,1]]=1
    sp[2,0]=[1,3,7]
    sp[2,1]=[0,2,5]
    a=np.array([151,71,0],np.int32)
    valid=np.stack([s.pad_macro(act,order) for act,order in zip(a,[[0,1],[0,1],[1]],strict=True)])
    occupancy=zones([(3,2)]*n)
    assert s.decision_disposition(m,sp,ctx,occupancy,a,valid)==["action-choice"]*n
    for row,bad_order in ((0,[0,2]),(1,[0,2]),(2,[0])):
        bad=valid.copy()
        bad[row]=s.pad_macro(a[row],bad_order)
        with pytest.raises(ValueError,match=f"pointer legality at rows.*{row}"):
            s.decision_disposition(m,sp,ctx,occupancy,a,bad)


def test_terminal_unsupported_evidence_invalidates_entire_batch():
    flags=np.array([[0,1,0,1,0,0],[0,0,1,0,0,1]],np.uint8)
    with pytest.raises(ValueError,match="unsupported public evidence"):
        s.transition_flags(flags,np.ones(2,np.uint8))
    with pytest.raises(ValueError,match="flags mismatch"):
        s.transition_flags(flags[:,:5],np.ones(2,np.uint8))
    np.testing.assert_array_equal(s.transition_flags(flags,np.array([1,0],np.uint8))[0],[0,1,0,1])


def test_resource_and_fool_contract_strict():
    p=packet([(3,2)])
    p.glob[0,s.FOOL]=31
    assert s.public_fool_center(p,0)==dict(s.fool_center_map())[31]
    s.context_view(p.history,"source_availability")[0,1]=0
    assert s.public_fool_center(p,0) is None
    with pytest.raises(s.UnsupportedPublicEvidence):
        p.validate()
    s.context_view(p.history,"source_availability")[0,1]=1
    p.glob[0,s.FOOL]=23
    with pytest.raises(ValueError,match="Fool"):
        p.validate()
    p.glob[0,s.FOOL]=0
    s.context_view(p.history,"resource_context")[0,7]=0
    with pytest.raises(ValueError,match="resource"):
        p.validate()
    native,a,b,sha,receipt=native_receipt_fixture()
    native.balatro_fool_center_map=lambda:[(0,0)]
    with pytest.raises(ValueError,match="contract"):
        s.validate_native(native,a,b,receipt,sha)


def test_mixed_order_tables_use_first_two_positive_masks_per_lane():
    p = packet([(4, 2), (3, 5)], [
        (0, 0, s.JOKER_SELECTOR, [1, 0]),
        (1, 0, s.HAND_SELECTOR, [2, 0, 1]),
    ])
    p.plays[1, :6] = [-1, 1, 0, 2, -1, 3]
    with pytest.raises(ValueError, match="unqualified"):
        p.validate()
    p.order_masks[1, 0] = 2
    p.validate()
    p.order_picks[1, 0, 1] = -1
    p.order_picks[1, 0, 3] = 0
    with pytest.raises(ValueError, match="permutation"):
        p.validate()


def test_relation_representatives_are_local_to_each_lane():
    p = packet([(5, 0), (5, 0)])
    _, marks = s.hidden_slot_view(p.history)
    marks[:, :5, 0] = 1
    marks[0, :5, 7] = [0, 7, 7, 9, 7]
    marks[1, :5, 7] = [9, 0, 7, 7, 9]
    p.validate()
    _, encoded = s.hidden_slot_view(s.encoder_context(p.history))
    np.testing.assert_array_equal(encoded[:, :5, 7] * s.HIDDEN_SLOTS,
                                  [[0, 2, 2, 4, 2], [1, 0, 3, 3, 1]])


def test_native_context_rows_follow_lane_order_and_reject_wrong_width():
    from antezero_agent.env import DECKS, BalatroVecEnv

    from barlo.eval import research_options

    env = BalatroVecEnv(3, threads=2, **s.exact_options(research_options()))
    try:
        for i in range(3):
            env.set_deck(i, DECKS[i], 8)
        core = env._core
        active = np.array([1, 0, 1], np.uint8)
        buf = env._obs, env._sel, env._masks, env._specs, env._hctx
        core.reset_active(np.arange(3, dtype=np.uint64) + 71, active, *buf)
        lanes = [2, 0]
        batch = s.Buffers(core, 3).rows(active, lanes)
        np.testing.assert_array_equal(batch.zone_counts, core.actor_zone_counts(lanes))
        segments = (core.tag_contexts(lanes), core.public_history_contexts_v1(lanes),
                    core.public_discard_contexts_v1(lanes), np.ones((2, 3)),
                    core.public_copy_contexts_v1(lanes), core.public_joker_memories(lanes),
                    core.public_hidden_slot_contexts_v1(lanes), core.public_resource_contexts_v1(lanes))
        expected = np.concatenate(segments, axis=1).astype(np.float32)
        assert batch.history.tobytes() == expected.tobytes()
        buffers = s.Buffers(core, 3)
        owned = buffers.rows(active, lanes)
        borrowed = buffers.rows(active, lanes, snapshot=False)
        for a, b in zip(owned.arrays(), borrowed.arrays(), strict=True):
            np.testing.assert_array_equal(a, b)
        buffers.rows(active, lanes[::-1], snapshot=False)
        assert owned.history.tobytes() == expected.tobytes()
        with pytest.raises(ValueError, match="shape"):
            core.public_contexts_into(lanes, batch.zone_counts, batch.history[:, :-1])
        with pytest.raises(ValueError, match="inactive"):
            s.Buffers(core, 3).rows(active, [2, 2])
    finally:
        env.close()


def test_order_proposal_ordered_prefix_unknown_stop_and_zero_adapter():

    proposals = torch.tensor([[[0, 1, 2, -1, -1], [1, 0, 2, -1, -1], [0, 2, 1, -1, -1]]])
    f = torch.tensor([[[.3, .1, 0., 0., 0., 0.], [.7, .2, 0., 0., 0., 0.], [.1, 0., 0., 0., 0., 0.]]])
    valid = torch.tensor([[True, True, False]])
    p = s.prefix_features(proposals, f, valid, torch.tensor([[0, 1]]))
    q = s.prefix_features(proposals, f, valid, torch.tensor([[1, 0]]))
    assert p[0, 2, 0] == f[0, 0, 0] and q[0, 2, 0] == f[0, 1, 0]
    assert p[0, 2, -1] == q[0, 2, -1] == 1 and not p[0, 4].any()
    stop = s.prefix_features(proposals, f, valid, torch.tensor([[0, 1, 2]]))
    assert stop[0, s.MAX_HAND, -1] == 1
    assert not s.prefix_features(proposals, f, valid, torch.tensor([[0, 2]])).any()
    assert not s.prefix_features(proposals, f, valid, torch.tensor([[0, -1]])).any()
    assert not s.gate_features(f[:, :0], valid[:, :0]).any()
    adapter = s.OrderProposalResidual()
    baseline = torch.randn(1, s.MAX_HAND + 1)
    assert torch.equal(baseline, baseline + adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]])))
    gate = torch.randn(1)
    assert torch.equal(gate, gate + adapter.gate_delta(f, valid))
    with torch.no_grad():
        adapter.pick.weight[0, 0] = 1.
    a = adapter.pick_delta(proposals, f, valid, torch.tensor([[0, 1]]))
    b = adapter.pick_delta(proposals, f, valid, torch.tensor([[1, 0]]))
    assert a[0, 2] != b[0, 2] and a[0, 4] == b[0, 4] == 0


def test_equal_card_features_distinct_physical_slot_and_prefix():
    prefix=s.OrderedPrefix(4,24)
    with torch.no_grad():
        prefix.ordinal.weight.zero_()
        prefix.ordinal.weight[0,0]=1
        prefix.ordinal.weight[1,1]=1
    token=torch.ones(2,4)
    state=prefix.start(token)
    first=torch.zeros(2,24,dtype=torch.bool)
    first[0,0]=first[1,1]=True
    second=first.flip(0)
    state=prefix.add(state,token,first,0)
    state=prefix.add(state,token,second,1)
    assert state[1][:,:2].tolist()==[[1.,2.],[2.,1.]]
    assert torch.equal(state[0][0],state[0][1])  # equal embedding/selected set
    assert not torch.equal(prefix.summary(state)[0],prefix.summary(state)[1])
    # The same next candidate keys can be ranked differently based on prefix.
    q=prefix.summary(state)
    keys=torch.tensor([[1.,-1.,0.,0.],[-1.,1.,0.,0.]])
    assert (q@keys.T).argmax(1).tolist()==[1,0]


def test_position_weighted_public_card_modifier_and_stop():
    prefix=s.OrderedPrefix(4,24)
    x=torch.eye(4)[:2]
    state=prefix.start(x)
    mark=torch.zeros(2,24,dtype=torch.bool)
    mark[0,0]=mark[1,1]=True
    state=prefix.add(state,x,mark,0)
    state=prefix.add(state,x.flip(0),mark.flip(0),1)
    assert not torch.equal(state[0][0],state[0][1])
    before=tuple(v.clone() for v in state)
    state=prefix.add(state,torch.full_like(x,99.),torch.zeros_like(mark),2)
    assert all(torch.equal(a,b) for a,b in zip(before,state,strict=True))
    prefix.summary(state).square().sum().backward()
    assert prefix.position.grad.abs().sum()>0 and prefix.ordinal.weight.grad.abs().sum()>0


def test_full_width_order_prefix_is_injective():
    # Exact ordinal bookkeeping, including full 24-card held reorder.
    prefix=s.OrderedPrefix(3,24)
    token=torch.ones(2,3)
    state=prefix.start(token)
    for i in range(24):
        mark=torch.zeros(2,24,dtype=torch.bool)
        mark[0,i]=mark[1,23-i]=True
        state=prefix.add(state,token,mark,i)
    assert torch.equal(state[1][0],torch.arange(1,25,dtype=torch.float32))
    assert torch.equal(state[1][1],state[1][0].flip(0))
    assert not torch.equal(state[1][0],state[1][1])


def test_decision_does_not_depend_on_the_batch():
    """Bonus-chip cards (Hiker) are tokens of their own; none may be cut off."""
    from antezero_agent.env import DECKS, BalatroVecEnv
    from antezero_agent.models import _make
    from computed import host_token_lengths

    from barlo.eval import research_options

    env = BalatroVecEnv(len(DECKS), threads=2, **s.exact_options(research_options()))
    config = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True, value_bins=8, value_range=[-2.0, 42.0])
    torch.manual_seed(3)
    model = s.initialize_model(_make(config, env.groups)).float().eval()
    try:
        for i, deck in enumerate(DECKS):
            env.set_deck(i, deck, 8)
        live = np.ones(env.n, np.uint8)
        env._core.reset_active(np.arange(env.n, dtype=np.uint64) + 91_500_000_000, live, env._obs, env._sel, env._masks, env._specs, env._hctx)
        obs = env._obs.copy()
        off, rows, cols = model.g["deck"]
        deck = obs[:, off:off + rows * cols].reshape(env.n, rows, cols)
        for i in range(env.n):  # more raised cards in each next row, so the last is the longest
            held = np.flatnonzero(deck[i, :, 0] > 0)[: 2 * i]
            deck[i, held, 16] += 5
        lens = host_token_lengths(model, obs)
        assert lens[-1] > lens[0] + 20
        x = torch.from_numpy(np.concatenate([obs, env._sel], 1))
        packet = s.Buffers(env._core, env.n).rows(live, np.arange(env.n))

        def logits(rows):
            part = s.Packet(*(z[rows] for z in packet.arrays()))
            with torch.no_grad():
                out = s.successor_forward(model, x[rows], obs[rows], part.device("cpu", env._hctx[rows]))[0]
            return out.masked_fill(~torch.from_numpy(env._masks[rows]).bool(), 0)  # illegal actions are never read

        together = logits(np.arange(env.n))
        alone = torch.cat([logits(np.array([i])) for i in range(env.n)])
        torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)
    finally:
        env.close()


def test_cpu_encoder_preserves_policy_and_registered_weights():
    pytest.importorskip("openvino")
    import antezero_sim as native
    from antezero_agent.env import BalatroVecEnv
    from antezero_agent.models import _make
    from cpu_encoder import encoder

    from barlo.eval import research_options

    n = 4
    env = BalatroVecEnv(n, threads=1, **s.exact_options(research_options()))
    try:
        torch.manual_seed(13)
        config = dict(arch="policy", d_model=48, layers=1, heads=4, deck_emb=True,
                      value_bins=8, value_range=[-2.0, 42.0])
        model = s.initialize_model(_make(config, env.groups)).float().eval()
        stock = model.enc
        state = tuple(model.state_dict())
        pool = native.StartPool()
        for i in range(n):
            sid, = pool.add(f"seed OV{i} deck b_red stake 8\nselect\n", [1])
            env._core.set_start(i, pool, sid, False)
        buf = env._obs, env._sel, env._masks, env._specs, env._hctx
        active = np.ones(n, np.uint8)
        env._core.reset_active(np.arange(n, dtype=np.uint64), active, *buf)
        packet = s.Buffers(env._core, n).rows(active, np.arange(n))
        backend = encoder(model, "f32", 1)
        with torch.no_grad():
            ref = s.actor(model, "cpu", *buf, packet)
            for _ in range(2):
                out = s._actor_from_valid_packet(model, "cpu", *buf, packet, encoder_type=backend)
                for a, b in zip(ref, out, strict=True):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
                assert model.enc is stock and tuple(model.state_dict()) == state
                assert model._research_encoder.add is None
    finally:
        env.close()


@pytest.mark.parametrize("size", [24, 32])
def test_wide_computed(size):
    """Native preview must only expose positions the actor can address."""
    import json

    import antezero_sim as sim
    from test_successor_gameplay import setup_root

    g = sim.Game("WIDEHAND", "b_red", 8)
    g.step("select")
    state = json.loads(g.state_json())
    while len(state["hand"]) < size:
        state["hand"].append(state["deck"].pop())
    state["hand_limit"] = state["hand_real_limit"] = size
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(state), allow_history_loss=True)
    if size > 24:
        with pytest.raises(ValueError, match="capacity overflow"):
            setup_root(pool, sid)
        return
    env, active, _ = setup_root(pool, sid)
    c = s.Buffers(env, 1).base
    env.computed(active, *c)
    assert np.any(c[2] > 0)
    assert np.all((c[2] == -1) | ((c[2] > 0) & (c[2] < (1 << 24))))


def test_action_specific_score_features_match_mixed_batch():
    import torch
    from computed import step_features

    torch.manual_seed(9)
    n = 6
    chosen = torch.rand(n, 1, 24) < .1
    forced = torch.randint(0, 1 << 24, (n,), dtype=torch.int32)
    plays = torch.randint(-1, 1 << 24, (n, 64), dtype=torch.int32)
    share, clear = torch.rand(n, 64), torch.rand(n, 64)
    play = torch.tensor([1., 0., 1., 0., 0., 0.])
    toss = torch.tensor([0., 1., 0., 1., 0., 1.])
    args = (chosen, forced, plays, share, clear, play, toss)
    mixed = step_features(*args)
    for indices in ([0, 2], [1, 3, 5], [4]):
        actual = step_features(*(v[indices] for v in args))
        torch.testing.assert_close(actual, mixed[indices], rtol=0, atol=0)


def test_packed_tokens_have_the_stock_outputs_and_gradients():
    """The packed encoder is the stock policy without the padding work."""
    from antezero_agent.models.layers import FastEncoder, FastEncoderLayer
    from computed import PackedEncoder

    torch.manual_seed(2026)
    ref = FastEncoder(FastEncoderLayer(32, 4), 2)
    packed = PackedEncoder(ref)
    lengths = np.array([4, 9, 6, 12])
    x = torch.randn(4, 12, 32, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    pad = torch.arange(12)[None] >= torch.tensor(lengths)[:, None]
    packed.configure(lengths, 12, x.device)
    a, b = ref(x, pad), packed(z, pad)
    torch.testing.assert_close(a[~pad], b[~pad], atol=2e-6, rtol=2e-5)
    a[~pad].square().mean().backward()
    grads = [p.grad.clone() for p in ref.parameters()]
    ref.zero_grad()
    b[~pad].square().mean().backward()
    torch.testing.assert_close(x.grad, z.grad, atol=2e-6, rtol=2e-5)
    for g, p in zip(grads, ref.parameters(), strict=True):
        torch.testing.assert_close(g, p.grad, atol=2e-6, rtol=2e-5)


def test_forced_distribution_trace_includes_stop_and_preserves_witness():
    n = 2
    model, out = fixture(n)
    action = s.CANONICAL_ACTIONS.index("DISCARD")
    selector = s.CANONICAL_SELECTORS.index("DISCARD")
    mask, spec, ctx = root_inputs(n, action, selector, [(1, 5, 255)] * n)
    mask[:, s.CANONICAL_ACTIONS.index("PLAY")] = True
    c = packet([(8, 0)] * n).device("cpu", ctx)
    picks = torch.from_numpy(np.stack([s.pad_macro(action, [2]), s.pad_macro(action, [3, 1])])).long()
    forced = torch.full((n,), action), picks
    trace = {}
    result = s.macros(model, out, c, mask, spec, ctx, forced=forced, trace=trace)
    assert all(torch.equal(a, b) for a, b in zip(result, s.macros(model, out, c, mask, spec, ctx, forced=forced), strict=True))
    assert trace["pointer_active"].sum(1).tolist() == [2, 3]
    selected = torch.where(picks[:, :trace["pointer_logp"].shape[1]] < 0, s.WIDTH, picks[:, :trace["pointer_logp"].shape[1]])
    reconstructed = trace["action_logp"][:, action] + (trace["pointer_logp"].gather(2, selected[..., None])[..., 0] * trace["pointer_active"]).sum(1)
    assert torch.equal(result[2], reconstructed)
    with pytest.raises(ValueError):
        s.macros(model, out, c, mask, spec, ctx, trace={})
    with pytest.raises(ValueError):
        s.macros(model, out, c, mask, spec, ctx, forced=forced, trace=trace)
