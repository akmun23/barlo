"""Pure public-packet regressions for independent bootstrap policy V2."""
from dataclasses import asdict

import numpy as np
import pytest
import successor_actor as exact
import successor_bootstrap_v2 as v2
from mechanic_coverage_audit import INV, group
from test_successor_bootstrap_teacher import Board


def choose(q):
    group(q.obs[0],"counts")[0,:9]=q.packet.zone_counts[0]
    a,p,d=v2.choose(q.obs,q.sel,q.mask,q.spec,q.hctx,q.packet)
    assert a.dtype==p.dtype==np.int32 and p.shape==(1,24)
    assert exact.unpack_macro(int(a[0]),p[0])==d[0].arm[1]
    return d[0]


def build(phase=3,j=0,cash=10):
    q=Board(phase=phase,n=0,j=j)
    q.scalar[12],q.scalar[21],q.scalar[24]=cash,5,25
    q.packet.glob[0,[7,9,10,12,13]]=[1,.5,.5,.5,.5]
    return q


def test_free_planet_not_skip_even_without_native_preview():
    q=build(phase=5,j=1)
    q.scalar[30]=1
    q.enable("SKIP_PACK")
    p=q.enable("PICK_0")
    q.item("pack",0,"c_earth")
    q.packet.items[0,70]=[-.8,.1,.1,1]
    assert choose(q).arm==(p,())
    q.packet.items[0,70]=0
    assert choose(q).arm==(p,())


def test_rank_planets_by_public_usage_and_composition():
    q=build(phase=5,j=1)
    q.scalar[30]=1
    q.enable("SKIP_PACK")
    q.enable("PICK_0")
    p=q.enable("PICK_1")
    q.item("pack",0,"c_earth")
    q.item("pack",1,"c_mercury")
    q.levels[exact.NATIVE_HAND_NAMES.index("Pair"),3]=8
    assert choose(q).arm==(p,())


def test_no_joker_churn_on_empty_slots_positive_sale_money():
    q=build(j=1)
    e=q.enable("END_SHOP")
    s=q.enable("SELL_JOKER_0")
    q.item("jokers",0,"j_runner",sell=4)
    q.packet.items[0,24]=[.03,.5,.5,1]
    assert choose(q).arm==(e,())
    # Proven robust improvement of a non-scaling card remains possible.
    q.item("jokers",0,"j_joker",sell=4)
    q.packet.items[0,24]=[.3,.8,.8,1]
    assert choose(q).arm==(s,())


def test_sale_can_fund_public_robust_replacement_but_not_erase_engine():
    q=build(j=2,cash=2)
    e=q.enable("END_SHOP")
    s=q.enable("SELL_JOKER_0")
    q.item("jokers",0,"j_joker",sell=3)
    q.item("shop",0,"j_cavendish",cost=5)
    q.packet.items[0,24]=[0,.5,.5,1]
    q.packet.items[0,54]=[.4,1,.8,1]
    assert choose(q).arm==(s,())
    q.item("jokers",0,"j_runner",sell=3)
    assert choose(q).arm==(e,())


def test_buy_use_not_same_native_preview_as_storage_or_sale():
    q=build(j=1)
    q.enable("END_SHOP")
    b=q.enable("BUY_0")
    u=q.enable("BUY_USE_0")
    q.item("shop",0,"c_mercury",cost=3)
    q.packet.items[0,54]=[.4,1,.8,1]
    assert choose(q).arm==(u,())
    q.mask[0,u]=0
    q.mask[0,b]=0
    s=q.enable("SELL_CONS_0")
    q.item("consumables",0,"c_mercury",sell=3)
    q.packet.items[0,44]=[.4,1,.8,1]  # USE preview, not sale
    assert choose(q).arm[0]!=s


def test_weak_affordable_reroll_below_old_reserve():
    q=build(j=1,cash=10)
    e=q.enable("END_SHOP")
    r=q.enable("REROLL")
    resource=exact.context_view(q.packet.history,"resource_context")[0]
    resource[13]=2
    assert choose(q).arm==(r,())
    q.scalar[12]=5
    assert choose(q).arm==(e,())
    q.scalar[39]=1
    assert choose(q).arm==(r,())


def test_weak_open_known_buffoon_with_affordability():
    q=build(j=0,cash=5)
    q.enable("END_SHOP")
    p=q.enable("OPEN_0")
    q.item("boosters",0,"p_buffoon_normal_1",cost=4)
    assert choose(q).arm==(p,())


def test_skip_requires_capacity_and_tag_beats_payout_opportunity():
    q=build(phase=0,j=2)
    a=q.enable("SELECT_BLIND")
    b=q.enable("SKIP_BLIND")
    q.scalar[26]=1
    group(q.obs[0],"blind_tags")[0,0]=next(i for i,k in INV["tag"].items() if k=="tag_investment")
    assert choose(q).arm==(a,())
    q.packet.glob[0,[9,10,12,13]]=[2,.99,2,.99]
    assert choose(q).arm==(b,())
    from antezero_agent.env import ROUND_CTX_FEATURES
    group(q.obs[0],"round_ctx")[0,ROUND_CTX_FEATURES.index("dollars_small")]=15
    assert choose(q).arm==(a,())


def test_order_only_proven_nonadverse_native_proposal():
    order=(2,0,1)
    q=Board(orders=[(0,0,exact.HAND_SELECTOR,order)])
    p=q.enable("PLAY",(1,3,7))
    a=q.enable("REORDER_HAND",(3,3,7))
    q.score_play(3,.3,0)
    q.packet.order_features[0,0]=[.2,.1,.1,0,0,.01]
    assert choose(q).arm==(a,order)
    q.packet.order_features[0,0,2]=-.1
    assert choose(q).arm==(p,(0,1))


def test_identity_exact_distinct_and_roundtrippable():
    native="a"*64
    r=v2.identity(native)
    assert r["policy_kind"]=="native-bootstrap-v2" and "model_sha" not in r
    assert r["policy_sha"]!=v2.v1.identity(native)["policy_sha"]
    assert v2.Config(**r["configuration"])==v2.DEFAULT
    assert asdict(v2.DEFAULT)==r["configuration"]
    v2.validate_identity(native,v2.DEFAULT,r)
    with pytest.raises(ValueError,match="identity differs"):
        v2.validate_identity(native,v2.DEFAULT,dict(r,source_sha="f"*64))
