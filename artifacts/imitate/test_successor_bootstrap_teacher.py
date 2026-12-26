"""Pure synthetic public packets: no games, model, checkpoint or labels."""

import numpy as np
import pytest
import successor_actor as exact
import successor_bootstrap_teacher as b
from mechanic_coverage_audit import INV, group
from test_successor_actor import packet
from test_successor_mechanic_candidates import center

idx=exact.CANONICAL_ACTIONS.index


class Board:
    def __init__(self,phase=1,n=3,j=0,orders=()):
        self.obs=np.zeros((1,8282),np.float32)
        self.sel=np.zeros((1,44),np.float32)
        self.mask=np.zeros((1,153),np.uint8)
        self.spec=np.tile(np.array([0,-1,0],np.int32),(1,33,1))
        self.hctx=np.zeros((1,32),np.int32)
        self.hctx[0,:n]=1024|2
        self.hctx[0,24:30]=[n,0,0,0,1,n]
        self.packet=packet([(n,j)],orders)
        self.scalar=group(self.obs[0],"scalars")[0]
        self.scalar[phase]=1
        self.scalar[10],self.scalar[12:15]=2,[10,2,1]
        group(self.obs[0],"hand")[:n,0]=1
        group(self.obs[0],"jokers")[:j,0]=1
        self.levels=group(self.obs[0],"hand_levels")
        self.levels[:,4]=1
    def enable(self,name,bounds=None):
        a=idx(name)
        self.mask[0,a]=1
        if bounds is not None:
            self.spec[0,b.VMAP[a]]=bounds
        return a
    def score_play(self,mask,share,clear,i=0):
        self.packet.glob[0,0]=1
        self.packet.plays[0,i]=mask
        self.packet.values[0,i]=[share,clear]
    def item(self,zone,slot,key,cost=0,sell=0):
        row=group(self.obs[0],zone)[slot]
        row[[0,1,9,10]]=[1,center(key),cost,sell]
        if zone in ("jokers","consumables","shop","vouchers","boosters","pack"):
            column=("hand","jokers","consumables","shop","vouchers","boosters","pack").index(zone)
            self.packet.zone_counts[0,column]=max(self.packet.zone_counts[0,column],slot+1)
    def choose(self):
        group(self.obs[0],"counts")[0,:9]=self.packet.zone_counts[0]
        acts,picks,dec=b.choose(self.obs,self.sel,self.mask,self.spec,self.hctx,self.packet)
        assert acts.dtype==picks.dtype==np.int32 and picks.shape==(1,24)
        assert exact.unpack_macro(int(acts[0]),picks[0])==dec[0].arm[1]
        return dec[0]


def test_exact_play_clear_and_order_unknown():
    q=Board()
    p=q.enable("PLAY",(1,3,7))
    q.enable("DISCARD",(1,3,7))
    q.score_play(1,.2,0)
    q.score_play(6,.9,.95,1)
    d=q.choose()
    assert d.arm==(p,(1,2)) and d.evidence=="native-canonical-play-preview"
    assert (p,(2,1)) in d.unknown  # same set is not exact same-order scoring


def test_discards_preserve_best_when_hands_insufficient():
    q=Board()
    p=q.enable("PLAY",(1,3,7))
    d=q.enable("DISCARD",(1,3,7))
    q.score_play(1,.2,0)
    q.packet.glob[0,29]=.4
    chosen=q.choose()
    assert chosen.arm==(d,(1,2)) and chosen.evidence=="heuristic-discard-preserve-capacity"
    q.scalar[14]=0
    q.mask[0,d]=0
    q.spec[0,b.VMAP[d]]=[0,-1,0]
    assert q.choose().arm==(p,(0,))


def test_common_world_order_preview_is_exact_permutation():
    order=(2,0,1)
    q=Board(orders=[(0,0,exact.HAND_SELECTOR,order)])
    p=q.enable("PLAY",(1,3,7))
    a=q.enable("REORDER_HAND",(3,3,7))
    q.score_play(3,.3,0)
    q.packet.order_features[0,0]=[.2,.1,.1,0,0,.01]
    chosen=q.choose()
    assert chosen.arm==(a,order) and chosen.evidence=="native-common-world-order-preview"
    q.packet.order_features[0,0,4]=.2
    assert q.choose().arm==(p,(0,1))


def test_skip_is_conservative_public_capability():
    q=Board(phase=0,n=0)
    select=q.enable("SELECT_BLIND")
    skip=q.enable("SKIP_BLIND")
    q.scalar[26]=1
    group(q.obs[0],"blind_tags")[0,0]=next(i for i,key in INV["tag"].items() if key=="tag_investment")
    q.packet.glob[0,[7,9,10,12,13]]=[1,2,.5,2,.98]
    assert q.choose().arm==(select,())
    q.packet.glob[0,10]=.98
    assert q.choose().arm==(skip,())
    q.packet.glob[0,7]=0
    assert q.choose().arm==(select,())


def test_shop_native_gain_not_unknown_as_zero():
    q=Board(phase=3,n=0)
    end=q.enable("END_SHOP")
    buy=q.enable("BUY_0")
    q.item("shop",0,"j_joker",cost=4)
    q.packet.glob[0,[7,9,10,12,13]]=[1,.5,.5,.5,.5]
    q.packet.items[0,54]=[.4,1.5,.9,1]
    assert q.choose().arm==(buy,())
    q.packet.items[0,54]=0
    d=q.choose()
    assert d.arm==(end,()) and (buy,()) in d.unknown

    q=Board(j=1)
    play=q.enable('PLAY',(1,3,7))
    sale=q.enable('SELL_JOKER_0')
    q.item('jokers',0,'j_golden',sell=3)
    q.scalar[17]=next(i for i,key in INV['blind'].items() if key=='bl_final_leaf')
    q.scalar[18]=1
    q.score_play(1,.02,0)
    d=q.choose()
    assert d.arm==(sale,()) and d.evidence=='heuristic-leaf-sale-restores-cards'
    assert d==q.choose()
    q.scalar[19]=1
    assert q.choose().arm==(play,(0,))
    q=Board(phase=0,n=0,j=1)
    select=q.enable('SELECT_BLIND')
    q.enable('SELL_JOKER_0')
    q.item('jokers',0,'j_chicot',sell=10)
    q.packet.glob[0,[7,9,10,12,13]]=[1,2,.98,2,.98]
    q.packet.items[0,24]=[-1,.3,.2,1]
    assert q.choose().arm==(select,())


def test_planet_main_hand_upgrade_or_sell_unused_for_cash():
    q=Board(phase=2,n=0)
    q.enable("CASH_OUT")
    sell=q.enable("SELL_CONS_0")
    use=q.enable("USE_CONS_0")
    q.scalar[12]=2
    q.levels[exact.NATIVE_HAND_NAMES.index("Pair"),3]=8
    q.item("consumables",0,"c_earth",sell=3)
    assert q.choose().arm==(sell,())
    q.item("consumables",0,"c_mercury",sell=3)
    assert q.choose().arm==(use,())


def test_unscored_directed_targets_not_false_scores():
    q=Board()
    cash=q.enable("CASH_OUT")
    death=q.enable("USE_CONS_0",(2,2,7))
    q.item("consumables",0,"c_death",sell=3)
    q.scalar[1]=0
    q.scalar[2]=1
    d=q.choose()
    assert d.arm==(cash,()) and (death,(0,1)) in d.unknown and (death,(1,0)) in d.unknown
    q.mask[0,cash]=0
    d=q.choose()
    assert d.evidence=="behavior-only-public-uncertain" and d.proxy_score is None and d.arm in d.unknown
    assert d.arm[0]==death and set(d.arm[1])<=set(range(3)) and len(d.arm[1])==2
    assert (death,(0,1)) in d.unknown and (death,(1,0)) in d.unknown and d.shortage is None


def test_equal_proxy_choices_explicit_tie():
    q=Board()
    p=q.enable("PLAY",(1,3,7))
    q.score_play(1,.4,.1)
    q.score_play(2,.4,.1,1)
    a=q.choose()
    assert a.tied==((p,(0,)),(p,(1,))) and a.arm==a.tied[0]


def test_deterministic_unscored_only_and_no_hidden_mismatch():
    q=Board(phase=0,n=0)
    a=q.enable("REROLL_BOSS")
    d=q.choose()
    assert d.arm==(a,()) and d.proxy_score is None and d.evidence=="deterministic-native-only"
    q=Board()
    q.enable("PLAY",(1,3,7))
    q.score_play(1,.2,0)
    group(q.obs[0],"hand")[0,7]=1
    with pytest.raises(ValueError,match="hidden evidence differs"):
        q.choose()


def test_code_config_identity_no_checkpoint():
    sha="a"*64
    a=b.identity(sha)
    assert a==b.identity(sha) and a["policy_kind"]=="native-bootstrap-v1" and "model_sha" not in a
    assert a["policy_sha"]!=b.identity(sha,b.Config(reserve=30))["policy_sha"]


def test_bootstrap_identity_reject_checkpoint_or_tampered_config():
    n='a'*64
    receipt=b.identity(n)
    b.validate_identity(n,b.DEFAULT,receipt)
    for wrong in (dict(receipt,model_sha='b'*64),dict(receipt,policy_sha='b'*64),b.identity(n,b.Config(reserve=30))):
        with pytest.raises(ValueError,match='identity differs'):
            b.validate_identity(n,b.DEFAULT,wrong)


def test_bootstrap_production_gates_before_replay_and_grade(monkeypatch):
    import harvest_coverage
    monkeypatch.setattr(harvest_coverage, "V3_ACTOR_QUALIFICATION", None)
    from own_terminal_teacher import BootstrapNative, SuccessorNative, SuccessorReplayNative

    assert issubclass(BootstrapNative,SuccessorReplayNative) and not issubclass(BootstrapNative,SuccessorNative)
    with pytest.raises(ValueError,match='not qualified'):
        BootstrapNative([],1,receipt={},policy_receipt={},episodes=[],config=b.DEFAULT)
    # On an engine that has not passed its checks, even a call
    # without any allocated native/checkpoint must fail before touching it.
    native=BootstrapNative.__new__(BootstrapNative)
    assert not hasattr(native,'model_path')
    with pytest.raises(ValueError,match='not qualified'):
        native.grade([],evidence_trace=lambda *_:None,approximation_trace=lambda *_:None,generation={})


def test_shared_continuation_loop_exact_active_lanes_and_no_model():
    from own_terminal_teacher import SuccessorReplayNative

    class MockReplay:
        n=2
        steps=0

        def reset(self,requests,reseed):
            assert requests==[(0,31),(0,32)] and reseed
            return np.ones(2,np.uint8)

        def verify_packet(self,active,root_ids):
            assert root_ids==[0,0]
            return np.flatnonzero(active),None,None

        def forced_arms(self,active,tasks):
            return np.array([a for _,(a,_),_ in tasks],np.int32),np.stack([exact.pad_macro(*a) for _,a,_ in tasks])

        def checked_step(self,active,act,picks,packet):
            self.steps+=1
            if self.steps==1:
                assert active.tolist()==[1,1] and act.tolist()==[exact.JOKER_ACTION]*2
                return [(0,[False,3])]
            assert active.tolist()==[0,1] and act.tolist()==[-1,2]
            assert (picks==-1).all()
            return [(1,[True,9])]

        def input_rows(self,active):
            assert active.tolist()==[0,1]
            return np.flatnonzero(active),None,None

    task=(0,(exact.JOKER_ACTION,tuple(reversed(range(7)))))
    tasks=[(*task,31),(*task,32)]
    trace=[]
    seen=[]

    def select(_,packet,live_tasks):
        seen.extend(live_tasks)
        return np.array([2],np.int32),np.stack([exact.pad_macro(2,())])

    assert SuccessorReplayNative._grade_tasks(MockReplay(),tasks,select,lambda *row:trace.append(row))=={tasks[0]:[False,3],tasks[1]:[True,9]}
    assert seen==[tasks[1]] and [t[0] for t in trace]==[tasks[0],tasks[1],tasks[1]]
    with pytest.raises(ValueError,match='action contract differs'):
        SuccessorReplayNative._grade_tasks(MockReplay(),tasks,lambda *_:(np.array([2]),np.zeros((1,5),np.int32)))


def test_learned_wrapper_preserves_shared_exact_actor_route(monkeypatch):
    import torch
    from own_terminal_teacher import SuccessorNative

    model,device,packet=object(),object(),object()
    arrays=[object() for _ in range(5)]
    actions=np.array([exact.JOKER_ACTION],np.int32)
    picks=exact.pad_macro(exact.JOKER_ACTION,tuple(reversed(range(7))))[None]
    seen=[]
    monkeypatch.setattr(exact,'validate_model_mapping',lambda m:seen.append(m))

    def actor(m,d,*args):
        assert m is model and d is device and args==(*arrays,packet)
        return torch.from_numpy(actions),torch.from_numpy(picks),None

    monkeypatch.setattr(exact,'actor',actor)
    native=SuccessorNative.__new__(SuccessorNative)
    tasks=[(0,(int(actions[0]),tuple(reversed(range(7)))),99)]

    def run(actual,choose,trace):
        assert actual==tasks and trace is None
        a,p=choose(arrays,packet,actual)
        assert np.array_equal(a,actions) and np.array_equal(p,picks)
        return {tasks[0]:[True,9]}

    native._grade_tasks=run
    assert native.grade(model,device,tasks)=={tasks[0]:[True,9]} and seen==[model]


def test_heuristic_trace_exact_selected_order_and_unresolved():
    from dataclasses import replace

    arm=(exact.JOKER_ACTION,tuple(reversed(range(7))))
    unknown=(exact.JOKER_ACTION,tuple(range(7)))
    decision=b.Decision(arm,.4,'heuristic', (arm,), (unknown,),2)
    task=(0,arm,55)
    a,p=np.array([arm[0]],np.int32),exact.pad_macro(*arm)[None]
    seen=[]
    b.record_selection([task],a,p,[decision],lambda *row:seen.append(row))
    assert seen==[(task,decision)] and seen[0][1].unknown==(unknown,)
    with pytest.raises(ValueError,match='evidence/action differs'):
        b.record_selection([task],a,p,[replace(decision,arm=unknown)],lambda *_:pytest.fail('false evidence'))


def test_typed_catalog_shortage_exact_behavior_only_not_quality(monkeypatch):
    from successor_mechanic_candidates import CandidateTargetShortage

    q=Board(phase=2)
    q.enable("CASH_OUT")
    q.enable("USE_CONS_0",(2,2,7))
    q.item("consumables",0,"c_death",sell=3)
    def shortage(root,*args):
        raise CandidateTargetShortage("USE_CONS_0","c_death",8193,8192,root,0)
    monkeypatch.setattr(b,"successor_candidate_arms",shortage)
    d=q.choose()
    assert d.arm in d.unknown and d.evidence=="behavior-only-public-uncertain" and d.proxy_score is None
    assert d.candidates is None and d.shortage==dict(kind="CandidateTargetShortage",action="USE_CONS_0",item="c_death",requested=8193,limit=8192,lower_bound=False)
    def invalid(*_):
        raise ValueError("unsupported public native state")
    monkeypatch.setattr(b,"successor_candidate_arms",invalid)
    with pytest.raises(ValueError,match="unsupported public"):
        q.choose()
