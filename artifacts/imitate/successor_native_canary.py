"""Explicit isolated native interface canary; no models, corpus, fit or qualification.

Run only against the requested preliminary native and matching isolated agent.
"""
import argparse
import hashlib
import json
from pathlib import Path

import antezero_sim as native
import computed
import numpy as np
import successor_actor as s
import torch
from antezero_agent.models.policy import Policy
from torch import nn


def actor_canary(expected_sha):
    binaries = list(Path(native.__file__).parent.glob('*.so'))
    assert len(binaries) == 1
    with binaries[0].open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    if sha != expected_sha:
        raise ValueError('not requested isolated native binary')
    torch.manual_seed(8)
    groups, width = native.balatro_obs_layout()
    model = Policy(groups, d=8, layers=1, heads=2).eval()
    model.computed = computed.Computed(model.d)
    model.computed.history = nn.Linear(s.CONTEXT_SIZE, model.d, bias=False)
    nn.init.zeros_(model.computed.history.weight)
    model.computed.successor_order = s.OrderAdapter()
    receipt = dict(version=s.VERSION, native=sha, limits=[5,20,24], actions=list(s.CANONICAL_ACTIONS),
                   selectors=list(s.CANONICAL_SELECTORS), action_table_sha=s.ACTION_TABLE_SHA, picks=24, flags=6,
                   context=s.context_schema(), context_columns=658, order_proposals=s.PROPOSALS, precision='fp32',
                   actor_zones=[list(x) for x in s.ZONE_LIMITS], reorder_mask=False, obs_hide_face_down=True,
                   relation_encoding=s.RELATION_ENCODING)
    s.validate_native(native,model.actions,model.sel_verbs,receipt,sha)
    s.validate_model_mapping(model)
    model = s.initialize_model(model,model.state_dict()).eval()
    pool = native.StartPool()
    sid = pool.add('seed CANARY1 deck b_red stake 8\nselect\n',[1])[0]
    core = native.BalatroCoreVecEnv(1,1,record=True,**s.exact_options({}))
    core.set_start(0,pool,sid,False)
    live = np.ones(1,np.uint8)
    data = (np.zeros((1,width),np.float32),np.zeros((1,44),np.float32),np.zeros((1,153),np.uint8),
            np.zeros((1,33,3),np.int32),np.zeros((1,32),np.int32))
    core.reset_active(np.array([1],np.uint64),live,*data)
    buf = s.Buffers(core,1)
    packet = buf.rows(live,[0])
    obs,sel,mask,spec,hctx = data
    size = int(packet.zone_counts[0,0])
    assert size > 5 and mask[0,s.HAND_ACTION] == 1
    np.testing.assert_array_equal(spec[0,s.HAND_SELECTOR],[size,size,(1<<size)-1])
    def run(*,forced=None,sample=False):
        with torch.no_grad():
            return s.actor(model,'cpu',*data,packet,forced=forced,sample=sample)
    for sample in (False,True):
        a,p,lp,_,_ = run(sample=sample)
        af,pf,lf,_,_ = run(forced=(a,p))
        assert torch.equal(a,af) and torch.equal(p,pf) and torch.equal(lp,lf)
        s.decision_disposition(mask,spec,hctx,packet.zone_counts,a.numpy().astype(np.int32),p.numpy().astype(np.int32))
    forced_a = np.array([s.HAND_ACTION],np.int32)
    forced_p = s.pad_macro(s.HAND_ACTION,reversed(range(size)))[None]
    a,p,lp,_,_ = run(forced=(torch.from_numpy(forced_a).long(),torch.from_numpy(forced_p).long()))
    assert torch.isfinite(lp).all() and np.array_equal(p.numpy(),forced_p)
    assert s.decision_disposition(mask,spec,hctx,packet.zone_counts,forced_a,forced_p) == ['action-choice']
    off,rows,cols = model.g['hand']
    before = obs[:,off:off+rows*cols].reshape(rows,cols)[:size,1:8].copy()
    flags = np.zeros((1,6),np.uint8)
    s.step_active(core,forced_a,forced_p,live,data,flags)
    assert not flags.any()
    after = obs[:,off:off+rows*cols].reshape(rows,cols)[:size,1:8]
    np.testing.assert_array_equal(after,before[::-1])
    packet = buf.rows(live,[0])
    assert not mask[0,s.HAND_ACTION] and mask[0,0]
    a2 = torch.tensor([0])
    p2 = torch.from_numpy(s.pad_macro(0,[0])[None]).long()
    _,_,lp2,_,_ = run(forced=(a2,p2))
    assert torch.isfinite(lp2).all()
    s.step_active(core,a2.numpy().astype(np.int32),p2.numpy().astype(np.int32),live,data,flags)
    assert not flags.any()
    return dict(status='PRELIMINARY-NOT-QUALIFIED',native=sha,full_held_order=size,
                exact_sample_greedy_forced=True,physical_order=True,play=True)


def capture_canary(expected_sha):
    """One fixed controlled native episode: no model or terminal label generation."""
    import harvest_coverage as h
    import mechanic_terminal_teacher as t
    from own_terminal_teacher import Native, SuccessorNative

    binary = next(Path(native.__file__).parent.glob('*.so'))
    with binary.open('rb') as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    if sha != expected_sha or h.V3_HARVEST_NATIVE is not None:
        raise ValueError('capture canary requires explicitly unqualified diagnostic binary')
    if tuple(native.balatro_action_names())!=s.CANONICAL_ACTIONS or tuple(map(tuple,native.balatro_action_selection_map()))!=s.NATIVE_SELECTOR_MAP:
        raise ValueError('diagnostic action ABI differs')
    try:
        h.require_v3_actor_contract()
    except ValueError:
        pass
    else:
        raise ValueError('diagnostic refuses enabled production gate')
    env = h.BalatroVecEnv(1,threads=1,**s.exact_options({**h.mh.options(),'record':True}))
    core = env._core
    b = (env._obs,env._sel,env._masks,env._specs,env._hctx)
    active = np.ones(1,np.uint8)
    names = s.CANONICAL_ACTIONS
    deck,seed = 'b_red',85550102
    c = h.CoverageV3()
    opened = ordered_once = False
    captured = {}
    try:
        assert env._cards.shape==(1,s.WIDTH)
        env.set_deck(0,deck,8)
        core.reset_active(np.array([seed],np.uint64),active,*b)
        computed_buf = s.Buffers(core,1)
        for _ in range(80):
            phase=h.PHASES[int(b[0][0,:len(h.PHASES)].argmax())]
            mask,spec=b[2][0],b[3][0]
            packet=computed_buf.rows(active,[0])
            if phase=='blind':
                a,p=names.index('SELECT_BLIND'),[]
            elif phase=='cashout':
                a,p=names.index('CASH_OUT'),[]
            elif phase=='hand':
                if not ordered_once and mask[s.HAND_ACTION] and packet.zone_counts[0,0]>5:
                    a,p=s.HAND_ACTION,list(reversed(range(int(packet.zone_counts[0,0]))))
                    ordered_once=True
                else:
                    a=names.index('PLAY')
                    if not opened:
                        choices=[k for k,m in enumerate(packet.plays[0]) if m>0]
                        k=max(choices,key=lambda k:(packet.values[0,k,1],packet.values[0,k,0]))
                        p=[j for j in range(s.WIDTH) if int(packet.plays[0,k])>>j&1]
                    else:
                        p=[next(j for j in range(s.WIDTH) if int(spec[0,2])>>j&1)]
            elif phase=='shop':
                choices=[int(a) for a in np.flatnonzero(mask) if names[a].startswith('OPEN_')]
                if not opened and not choices:
                    raise ValueError('fixed diagnostic first shop has no legal pack')
                a,p=(choices[0] if not opened else names.index('END_SHOP')),[]
                opened=True
            elif phase.endswith('_pack'):
                a,p=names.index('SKIP_PACK'),[]
            else:
                raise ValueError('unexpected diagnostic phase')
            assert mask[a],(phase,names[a])
            c.capture(core,b,0,deck,seed,a,p)
            if a==s.HAND_ACTION or phase.endswith('_pack'):
                captured.setdefault('order' if a==s.HAND_ACTION else 'pack',c.material[-1])
            info=core.step_active(np.array([a],np.int32),s.pad_macro(a,p)[None],active,*b)
            h.v3_transition_check(info,active)
            assert not info['illegal'][0] and not info['truncated'][0]
            if info['terminated'][0]:
                break
        else:
            raise ValueError('diagnostic 80-step bound exceeded')
        outcome=dict(won=bool(info['won'][0]),ante=int(info['ante'][0]),terminated=True,truncated=False)
        roots=c.finish(c.legacy)
        for r in roots:
            r['outcome']=outcome
        script=core.recorded_scripts([0])[0]
        ep=dict(deck=deck,seed=seed,roots=roots,final_script=script,outcome=outcome,
                decision_trace=c.trace,native_steps=int(info['steps'][0]),**h.coverage_v3_partition(script))
        h.v3_replay_episode(env,ep)
        assert set(captured)=={'order','pack'}, ('missing canary roots',list(captured))
        for broken in (dict(ep,roots=[r for r in roots if r!=captured['pack']]),
                       dict(ep,decision_trace=c.trace[:-1]),dict(ep,decision_trace=[*c.trace[:-1],[c.trace[-1][0],c.trace[-1][1]+[-1]]])):
            try:
                h.v3_replay_episode(env,broken)
            except ValueError:
                pass
            else:
                raise AssertionError('malformed actual trace accepted')
    finally:
        env.close()

    class DiagnosticNative(SuccessorNative):
        """Actual replay/checked_step only; production constructor remains blocked."""
        def __init__(self, rows):
            Native.__init__(self,rows,4,threads=1)
        def grade(self,*args,**kwargs):
            raise ValueError('diagnostic forbids terminal grading')

    # Bound exact candidate execution: never claim full native preflight if only
    # a subset is tested. Pack uses real plan_entries (actual canonical role).
    results={}
    for key,root in captured.items():
        replay=DiagnosticNative([root])
        try:
            act=replay.reset([(0,0)],False)
            on,rows,packet=replay.input_rows(act)
            assert replay.verify(on,[0])==[True]
            entry=t.v3_nominate(root,rows[0][0],rows[2][0],rows[3][0],packet,0)
            arms=entry['actions']
            results[key]=dict(arms=len(arms),preflight=0,max_picks=max(len(p) for _,p in arms))
            if len(arms)>128:
                continue
            replay.public_computed[0]=tuple(z[0].copy() for z in packet.arrays())
            if key=='pack':
                entries=t.v3_plan_entries(replay,ep['role'])
                assert len(entries)==1 and entries[0]['actions']==arms
            else:
                assert replay.preflight_arms({0:arms})=={(0,a) for a in arms}
            results[key]['preflight']=len(arms)
        finally:
            replay.close()
    return dict(status='DIAGNOSTIC-ONLY-UNQUALIFIED',native=sha,steps=len(c.trace),roots=len(roots),
                replay_exact=True,malformed_rejected=3,candidates=results,terminal_labels=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-sha',required=True)
    parser.add_argument('--capture',action='store_true',help='bounded no-model native capture/replay diagnostic')
    args = parser.parse_args()
    print(json.dumps((capture_canary if args.capture else actor_canary)(args.native_sha),sort_keys=True))
