"""Actual staged public boss candidate contrasts, never clean roots or terminal labels."""

import json

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from harvest_coverage import coverage_v3_legal, v3_public_items
from mechanic_coverage_audit import INV, group
from own_terminal_teacher import successor_terminal_status
from successor_mechanic_candidates import VMAP, candidate_evidence, successor_candidate_arms
from test_successor_planet_candidates import setup_root

idx=exact.CANONICAL_ACTIONS.index
PLAY=idx('PLAY')
SELL=idx('SELL_JOKER_0')
SELECT=idx('SELECT_BLIND')


def stage(boss,jokers,ante=8,select=True,rank=None,one_hand=False):
    g=sim.Game('BOSSRULE','b_red',1)
    state=json.loads(g.state_json())
    state['ante'],state['blind_on_deck'],state['blind_choices']['Boss']=ante,'Boss',boss
    state['blind_states']={'Small':'Skipped','Big':'Skipped','Boss':'Upcoming'}
    g.load_state(json.dumps(state))
    keys=[c[0] for c in sim.centers()]
    for key in jokers:
        g.inject(f'inject_joker {keys.index(key)} 0 0')
    if not select:
        return g.state_json()
    assert 'select' in g.legal_codes()
    g.step_observed('select')
    if rank is None and not one_hand:
        # Acorn: never inspect the dumped concealed order.
        return g.state_json()
    state=json.loads(g.state_json())
    if rank is not None:
        for i,suit in enumerate(('Hearts','Diamonds')):
            r,letter=rank
            state['hand'][i].update(card=f'{suit[0]}_{letter}',rank=r,suit=suit,
                                    suit_nominal_original=(.003,.002)[i])
    if one_hand:
        state['hands_left']=1
    return json.dumps(state)


class Board:
    """Raw staged diagnostic. Native computed public inputs, never clean admission."""
    def __init__(self,state):
        pool=sim.StartPool()
        sid=pool.add_state(state,allow_history_loss=True)
        self.core,self.active,self.buf=setup_root(pool,sid)
        self.base=tuple(a.copy() for a in self.buf)
        self.counts=np.asarray(self.core.actor_zone_counts([0]),np.int32)
        self.inputs=exact.Buffers(self.core,1)
        assert self.core.public_history_complete([0])==[False]
        with pytest.raises(exact.UnsupportedPublicEvidence):
            self.inputs.rows(self.active,[0])
        self.preflights=0

    def arms(self,base):
        obs,_,mask,spec,hctx=[a[0] for a in self.buf]
        legal=coverage_v3_legal(mask,spec)
        self.core.computed(self.active,*self.inputs.base)
        root=dict(action=base[0],picks=base[1],ante=int(obs[10]),hctx=hctx.tolist(),
                  zone_counts=self.core.actor_zone_counts([0])[0],legal=legal,public_items=v3_public_items(obs,legal))
        arms=successor_candidate_arms(root,obs,self.inputs.base[2][0],self.inputs.base[3][0],mask,spec,VMAP)
        assert base in arms
        return set(arms)

    def reset(self):
        self.core.reset_active(np.ones(1,np.uint64),self.active,*self.buf)
        for a,b in zip(self.buf,self.base,strict=True):
            np.testing.assert_array_equal(a,b)

    def step(self,arm):
        a,p=arm
        self.preflights+=1
        assert self.preflights<=16, 'bounded per-root diagnostic'
        act=np.array([a],np.int32)
        picks=exact.pad_macro(a,p)[None]
        exact.decision_disposition(self.buf[2],self.buf[3],self.buf[4],
                                   np.asarray(self.core.actor_zone_counts([0]),np.int32),act,picks)
        info=self.core.step_active(act,picks,self.active,*self.buf)
        successor_terminal_status(info,self.active)
        return info

    @property
    def obs(self):
        return self.buf[0][0]


def test_verdant_leaf_actual_sale_or_play_candidates():
    b=Board(stage('bl_final_leaf',['j_golden'],rank=(14,'A')))
    keep,sell=(PLAY,(0,)),(SELL,())
    assert {keep,sell}<=b.arms(keep)
    assert candidate_evidence(b.obs,sell)['item']=='j_golden' and b.obs[19]==0
    assert group(b.obs,'hand')[0,6]==1
    assert b.step(keep)['hand_score'][0]==5
    b.reset()
    b.step(sell)
    assert b.obs[19]==1 and group(b.obs,'hand')[0,6]==0
    assert keep in b.arms(keep)
    assert b.step(keep)['hand_score'][0]==16


def test_crimson_heart_actual_public_suit_play_choices():
    b=Board(stage('bl_final_heart',['j_lusty_joker','j_greedy_joker'],rank=(10,'T')))
    arms=[(PLAY,(0,)),(PLAY,(1,))]
    assert set(arms)<=b.arms(arms[0])
    debuffed=group(b.obs,'jokers')[:2,6].copy()
    assert debuffed.sum()==1
    scores=[]
    for slot,arm in enumerate(arms):
        b.reset()
        scores.append(b.step(arm)['hand_score'][0])
        np.testing.assert_array_equal(group(b.obs,'jokers')[:2,6],1-debuffed)
        assert scores[-1]==(15 if debuffed[slot] else 60)
    assert sorted(scores)==[15,60]


def test_violet_vessel_single_vs_pair_actual_candidates():
    b=Board(stage('bl_final_vessel',['j_blueprint','j_blueprint','j_triboulet','j_photograph','j_hanging_chad'],rank=(13,'K'),one_hand=True))
    single,pair=(PLAY,(0,)),(PLAY,(0,1))
    assert {single,pair}<=b.arms(pair)
    assert b.obs[16]==300_000 and b.obs[13]==1
    a=b.step(single)
    assert a['hand_score'][0]==143360 and a['terminated'][0] and not a['won'][0]
    b.reset()
    a=b.step(pair)
    assert a['hand_score'][0]==3276800 and a['terminated'][0] and a['won'][0] and a['ante'][0]==9


def test_cerulean_bell_ordered_public_forced_candidates():
    state=stage('bl_final_bell',['j_photograph','j_hanging_chad'],rank=(12,'Q'))
    b=Board(state)
    force=[i for i,v in enumerate(b.buf[4][0,:24]) if int(v)&512]
    assert len(force)==1
    f=force[0]
    j=next(i for i in (0,1) if i!=f)
    d=json.loads(state)
    for i,enh in ((f,'m_mult'),(j,'m_glass')):
        d['hand'][i]['key']=enh
        d['hand'][i]['ability']['set']='Enhanced'
        d['hand'][i].update(card='H_Q' if i==f else 'D_Q',rank=12,suit='Hearts' if i==f else 'Diamonds',
                            suit_nominal_original=.003 if i==f else .002)
    b=Board(json.dumps(d))
    assert [i for i,v in enumerate(b.buf[4][0,:24]) if int(v)&512]==[f]
    a,z=(PLAY,(f,j)),(PLAY,(j,f))
    assert {a,z}<=b.arms(a)
    with pytest.raises(ValueError):
        exact.decision_disposition(b.buf[2],b.buf[3],b.buf[4],b.counts,np.array([PLAY],np.int32),
                                   exact.pad_macro(PLAY,[j])[None])
    scores=[]
    for arm in (a,z):
        b.reset()
        scores.append(b.step(arm)['hand_score'][0])
    assert min(scores)>0 and scores[0]!=scores[1]


def test_amber_acorn_public_inventory_and_unknown_order_candidates():
    keys=['j_joker','j_cavendish','j_golden']
    b=Board(stage('bl_final_acorn',keys,select=False))
    jokers=group(b.obs,'jokers')[:3]
    assert [INV['center'][int(row[1])] for row in jokers]==keys and not jokers[:,7].any()
    choice=(SELECT,())
    assert choice in b.arms(choice)
    b.step(choice)
    hidden=group(b.obs,'jokers')[:3]
    assert (hidden[:,7]==1).all()
    known=np.zeros(151,np.float32)
    known[0]=1
    # Memory columns use native Joker::index (Center::all_cards order),
    # not the alphabetical flat Joker IDs.
    joker_keys=[row[0] for row in sim.centers()][:150]
    for key in keys:
        known[1+joker_keys.index(key)]+=1
    np.testing.assert_array_equal(b.core.public_joker_memories([0])[0],known)
    with pytest.raises(exact.UnsupportedPublicEvidence):
        b.inputs.rows(b.active,[0])
    # The actual concealed order is unavailable. Use only a legal permutation
    # of visible slots; no hidden true Joker names in candidate evidence.
    a=(exact.JOKER_ACTION,(0,1,2))
    z=(exact.JOKER_ACTION,(2,1,0))
    candidates=b.arms(a)
    assert {a,z}<=candidates
    assert candidate_evidence(b.obs,a)['joker_order']==[None]*3
    masks=b.buf[2].copy()
    assert masks[0,exact.JOKER_ACTION]
    b.step(z)
    assert (group(b.obs,'jokers')[:3,7]==1).all()
    assert b.core.public_history_complete([0])==[False]
    np.testing.assert_array_equal(b.core.public_joker_memories([0])[0],known)
    b.reset()
    b.step(choice)
    b.step(a)
    assert (group(b.obs,'jokers')[:3,7]==1).all()


def test_chicot_keep_or_sell_before_wall_actual_candidates():
    b=Board(stage('bl_wall',['j_chicot','j_golden'],ante=2,select=False))
    keep,sell=(SELECT,()),(SELL,())
    assert {keep,sell}<=b.arms(keep)
    assert candidate_evidence(b.obs,sell)['item']=='j_chicot'
    b.step(keep)
    assert b.obs[19]==1 and b.obs[16]==1600
    b.reset()
    b.step(sell)
    assert keep in b.arms(keep)
    b.step(keep)
    assert b.obs[19]==0 and b.obs[16]==3200
