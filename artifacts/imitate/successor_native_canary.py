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


def capture_canary(expected_sha, *, episode_only=False):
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

    if episode_only:
        # Same fixed self-generated 12-decision trace, no candidate sweep.
        assert ep["source_group"]=="HSPZBH22" and ep["split"]=="train" and len(c.trace)==12 and len(roots)==9
        return ep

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
            if len(arms)>192 or sum(r["preflight"] for r in results.values())+len(arms)>224:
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


def death_canary(expected_sha):
    """One pre-nominated TRAIN script only; fresh native evidence for both directions."""
    import collections
    import sqlite3
    import zlib

    import harvest_coverage as h
    from mechanic_coverage_audit import group
    from own_terminal_teacher import successor_terminal_status

    binary=next(Path(native.__file__).parent.glob('*.so'))
    with binary.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!=expected_sha or h.V3_HARVEST_NATIVE is not None:
        raise ValueError('Death canary requires explicitly unqualified diagnostic binary')
    # Exact pre-nominated public script, not a corpus scan; ignore every old
    # observation, fingerprint, action, score, label and outcome.
    source=Path('artifacts/imitate/clean_coverage_599cae91cb04e958_79900000000.sqlite3')
    seed,deck=79900000464,'b_erratic'
    expected_script='0a700333c47fa6b101127b9129d06e0dcf514e25230b556940724f88742e865a'
    with sqlite3.connect(f'file:{source}?mode=ro',uri=True) as db:
        (payload,)=db.execute('SELECT payload FROM games WHERE seed=? AND deck=?',(seed,deck)).fetchone()
    scripts={r['script'] for r in json.loads(zlib.decompress(payload))['roots']}
    script,= [q for q in scripts if hashlib.sha256(q.encode()).hexdigest()==expected_script]
    if h.coverage_v3_partition(script)['split']!='train':
        raise ValueError('Death diagnostic source not TRAIN')
    pool=native.StartPool()
    sid=pool.add(script,[len(script.splitlines())-1])[0]
    core=native.BalatroCoreVecEnv(1,1,record=True,**s.exact_options({}))
    core.set_start(0,pool,sid,False)
    width=native.balatro_obs_layout()[1]
    data=(np.zeros((1,width),np.float32),np.zeros((1,44),np.float32),np.zeros((1,153),np.uint8),
          np.zeros((1,33,3),np.int32),np.zeros((1,32),np.int32))
    live=np.ones(1,np.uint8)
    buf=s.Buffers(core,1)
    def reset():
        core.reset_active(np.array([1],np.uint64),live,*data)
        return buf.rows(live,[0])
    packet=reset()
    obs,_,mask,spec,hctx=data
    legal=h.coverage_v3_legal(mask[0],spec[0])
    items=h.v3_public_items(obs[0],legal)
    actions=[(a,lo,hi,bits) for a,lo,hi,bits in legal if items.get(str(a))=='c_death' and lo==hi==2]
    if not actions:
        raise ValueError('fresh replay has no visible legal targeted Death')
    a,lo,hi,bits=actions[0]
    hand=group(obs[0],'hand')
    # Copy identity in shown rank/suit/enhancement/edition/seal; ignore any
    # hidden rows, latent identity, sell/score metadata or unobserved values.
    def key(row):
        return tuple(map(int,row[1:6]))
    def counts():
        return collections.Counter(key(row) for row in group(obs[0],'hand') if row[0] and not row[7])
    targets=[i for i in range(s.WIDTH) if bits>>i&1 and hand[i,0] and not hand[i,7]]
    pair=None
    for i in targets:
        for j in targets:
            if i>=j or key(hand[i])==key(hand[j]):
                continue
            try:
                for order in ((i,j),(j,i)):
                    s.decision_disposition(mask,spec,hctx,packet.zone_counts,np.array([a],np.int32),s.pad_macro(a,order)[None])
            except ValueError:
                continue
            pair=(i,j)
            break
        if pair is not None:
            break
    if pair is None:
        raise ValueError('fresh Death lacks distinct public legal source/target pair')
    before=counts()
    source_keys=[key(hand[i]) for i in pair]
    exact=[v.copy() for v in (*data,*packet.arrays())]
    for order,ks in ((pair,source_keys),(pair[::-1],source_keys[::-1])):
        p=reset()
        for now,ref in zip((*data,*p.arrays()),exact,strict=True):
            np.testing.assert_array_equal(now,ref)
        pk=s.pad_macro(a,order)[None]
        s.decision_disposition(mask,spec,hctx,p.zone_counts,np.array([a],np.int32),pk)
        info=core.step_active(np.array([a],np.int32),pk,live,*data)
        assert successor_terminal_status(info,live)==[]
        expected=before.copy()
        expected[ks[0]]+=1
        expected[ks[1]]-=1
        np.testing.assert_equal(counts(),+expected)
    return dict(status='DIAGNOSTIC-ONLY-UNQUALIFIED',native=sha,source_script=expected_script,source_split='train',
                action=s.CANONICAL_ACTIONS[a],ordered_arms=[list(pair),list(pair[::-1])],preflight=2,physical_copy_both=True,terminal_labels=0)


def continuation_canary(expected_sha):
    """One fixed TRAIN late-loss, actual independent panels, temporary journal only."""
    import collections
    import sqlite3
    import tempfile
    from contextlib import closing

    import successor_journal as j
    from mechanic_terminal_teacher import v3_complete_graph, v3_nominate
    from own_terminal_teacher import Native, SuccessorNative
    from own_unified_preferences import SuccessorRows, successor_logps, successor_root_evidence

    ep=capture_canary(expected_sha,episode_only=True)
    if ep['outcome']['won'] or ep['split']!='train':
        raise ValueError('fixed diagnostic must be an own TRAIN late loss')
    root=dict(max(ep['roots'],key=lambda r:r['decision_index']))
    if root['family']!='hand' or root['decision_index']!=len(ep['decision_trace'])-1:
        raise ValueError('fixed diagnostic lacks final hand root')
    class DiagnosticNative(SuccessorNative):
        """Only a temporary explicit diagnostic; actual grade loop with strict bound."""
        def __init__(self, rows):
            Native.__init__(self,rows,4,threads=1)
            self.decision_counts=collections.Counter()
        def grade(self,model,dev,tasks,trace=None):
            if trace is not None:
                raise ValueError('diagnostic owns bounded trace')
            def bounded(task,*_):
                self.decision_counts[task]+=1
                if self.decision_counts[task]>8 or len(self.decision_counts)>64:
                    raise ValueError('diagnostic continuation bound exceeded')
            return super().grade(model,dev,tasks,trace=bounded)

    r=DiagnosticNative([root])
    try:
        live=r.reset([(0,0)],False)
        on,b,packet=r.input_rows(live)
        assert r.verify(on,[0])==[True]
        if int(b[0][0,13])!=1 or int(b[0][0,14])<0:
            raise ValueError('fixed diagnostic final root must have one remaining hand')
        # Both selected first actions are PLAY and consume that last hand;
        # choose only a publicly non-clearing candidate mask, no future RNG.
        a=(int(root['action']),tuple(root['picks']))
        if a[0]!=0:
            raise ValueError('fixed diagnostic incumbent must PLAY the last hand')
        entry=v3_nominate(root,b[0][0],b[2][0],b[3][0],packet,0)
        candidates=set(entry['actions'])
        choices=[]
        for k,m in enumerate(packet.plays[0]):
            mask=int(m)
            if mask<=0 or packet.values[0,k,1]!=0 or packet.values[0,k,0]>=1:
                continue
            p=tuple(i for i in range(s.WIDTH) if mask>>i&1)
            if len(p)>=2 and (0,p) in candidates and (0,p[::-1]) in candidates:
                choices.append((float(packet.values[0,k,0]),p[::-1]))
        if not choices:
            raise ValueError('fixed diagnostic has no two legal public low-capacity ordered PLAY macros')
        _,p=min(choices)
        z=(0,p)
        assert a!=z and a in candidates
        successor_root_evidence(root,b,packet,0)
        r.public_computed[0]=tuple(x[0].copy() for x in packet.arrays())
        assert r.preflight_arms({0:[a,z]})=={(0,a),(0,z)}
        # Tiny deterministic own architecture, no loaded/saved checkpoint.
        torch.manual_seed(8)
        model=Policy(r.env.groups,d=8,layers=1,heads=2).eval()
        model.computed=computed.Computed(model.d)
        model.computed.history=nn.Linear(s.CONTEXT_SIZE,model.d,bias=False)
        nn.init.zeros_(model.computed.history.weight)
        model.computed.successor_order=s.OrderAdapter()
        receipt=dict(version=s.VERSION,native=expected_sha,limits=[5,20,24],actions=list(s.CANONICAL_ACTIONS),
                     selectors=list(s.CANONICAL_SELECTORS),action_table_sha=s.ACTION_TABLE_SHA,picks=24,flags=6,
                     context=s.context_schema(),context_columns=658,order_proposals=s.PROPOSALS,precision='fp32',
                     actor_zones=[list(x) for x in s.ZONE_LIMITS],reorder_mask=False,obs_hide_face_down=True,
                     relation_encoding=s.RELATION_ENCODING)
        s.validate_native(native,model.actions,model.sel_verbs,receipt,expected_sha)
        s.validate_model_mapping(model)
        model=s.initialize_model(model,model.state_dict()).eval()
        def model_identity():
            d=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()):
                ar=v.detach().cpu().contiguous().numpy()
                d.update(j.encode([k,ar.shape,ar.dtype.str]).encode())
                d.update(ar.tobytes())
            return d.hexdigest()
        frozen=model_identity()
        script_sha=hashlib.sha256(root['script'].encode()).hexdigest()
        # Independent diagnostic worlds, never the canonical production V3
        # role stages. No production bound_files/generation_identity bypass.
        stages=[8598,8599]
        plan=dict(coverage_version=3,continuation='exact-successor-actor',ranker_sha=None,
                  roots=[dict(root=root,actions=[a,z])],stages=stages,source_role='diagnostic-only')
        identity=dict(schema='diagnostic-only-no-reuse',purpose='no-update-interface-proof',native=expected_sha,role='diagnostic-only',
                      plan_sha=j.digest(plan),roots_sha=j.digest([root]),stages=stages,model=frozen,ranker=None,
                      actor_receipt_sha=j.digest(receipt),writer_sha=j.writer_source_digest(),source_sha=script_sha,
                      precision='cpu-fp32',slots=r.n,discovery=8,confirmation=24,
                      diagnostic_seed=8,architecture=dict(d=8,layers=1,heads=2),max_continuations=64,max_decisions_per_world=8,
                      source_group=ep['source_group'],source_split='train')
        # Keep every temporary result isolated from real source/labels. No
        # reusable checkpoint, no canonical BASE path, and no fit is possible.
        with tempfile.TemporaryDirectory(prefix='successor-diagnostic-') as td:
            path=Path(td)/'diagnostic.sqlite3'
            for phase in ('discovery','confirm'):
                j._grade_panel(r,model,plan,identity,path,phase,'cpu')
            with closing(sqlite3.connect(path)) as db:
                report=j.reconstruct_report(db,plan,identity)
                er=report['roots'][0]
                assert v3_complete_graph([a,z],er)==('complete',{a,z},{a,z})
                assert len(r.decision_counts)==64 and max(r.decision_counts.values())<=8
                # Corrupt/missing actual stored result must veto exactly.
                name,task=next(iter(db.execute('SELECT name,task FROM results')))
                for query,args in (('DELETE FROM results WHERE name=? AND task=?',(name,task)),
                    ('UPDATE results SET value=? WHERE name=? AND task=?',('[false,2.5]',name,task))):
                    db.execute('BEGIN')
                    try:
                        db.execute(query,args)
                        try:
                            j.reconstruct_report(db,plan,identity)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError('tampered actual diagnostic journal accepted')
                    finally:
                        db.rollback()
                assert j.reconstruct_report(db,plan,identity)==report
            # Exact reader data path: rebuild fresh native packet, validate
            # ordered source evidence, compare direct and shared reader LP.
            live=r.reset([(0,0)],False)
            _,b,packet=r.input_rows(live)
            assert all(r.verify(np.flatnonzero(live),[0]))
            successor_root_evidence(root,b,packet,0)
            rows=SuccessorRows(tuple(x.copy() for x in b),s.Packet(*(x.copy() for x in packet.arrays())),receipt)
            aa=[(int(q[0]),tuple(q[1])) for q in er['confirmation_actions']]
            ids=np.array([0,0])
            x=rows.at(ids)
            forced=(torch.tensor([q[0] for q in aa]),torch.from_numpy(np.stack([s.pad_macro(*q) for q in aa])).long())
            with torch.no_grad():
                direct=s.actor(model,'cpu',*x,forced=forced)[2]
                reader=successor_logps(model,'cpu',rows,ids,aa)
            assert torch.equal(direct,reader) and torch.isfinite(reader).all()
        assert model_identity()==frozen
        return dict(status='DIAGNOSTIC-ONLY-UNQUALIFIED',source_group=ep['source_group'],script_sha=script_sha,
                    original_picks=list(a[1]),ordered_arms=[list(a[1]),list(z[1])],worlds=32,continuations=64,
                    forced_reader_lp_exact=True,missing_and_malformed_rejected=2,max_steps=max(r.decision_counts.values()),
                    continuation_actor_steps=sum(v-1 for v in r.decision_counts.values()),model_unchanged=True,diagnostic_terminal_outcomes=64,terminal_labels=0)
    finally:
        r.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-sha',required=True)
    parser.add_argument('--capture',action='store_true',help='bounded no-model native capture/replay diagnostic')
    parser.add_argument('--death',action='store_true',help='exact pre-nominated TRAIN Death root replay')
    parser.add_argument('--continuation',action='store_true',help='temporary actual no-update writer/reader diagnostic')
    args = parser.parse_args()
    if sum((args.capture,args.death,args.continuation))>1:
        parser.error('choose one diagnostic')
    fn=continuation_canary if args.continuation else death_canary if args.death else capture_canary if args.capture else actor_canary
    print(json.dumps(fn(args.native_sha),sort_keys=True))
