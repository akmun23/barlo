"""Synthetic public packets only. No games, checkpoints or terminal panels."""
import harvest_coverage as h
import mechanic_terminal_teacher as t
import numpy as np
import pytest
import successor_actor as s
from mechanic_coverage_audit import group
from mechanic_requirements import source
from test_successor_actor import packet
from test_successor_mechanic_candidates import center, fixture

idx = s.CANONICAL_ACTIONS.index


def test_preassigned_horizons_roles_and_splits():
    seen = set()
    for i in range(500):
        script = f"seed H{i} deck b_red stake 8\n"
        part = h.coverage_v3_partition(script)
        assert part == h.coverage_v3_partition(script + "select\nplay 1\nselect\n")
        assert (part["source_group"], part["split"]) == source(script)
        seen.add((part["role"], part["split"], part["horizon"]))
        for ante, horizon in enumerate(("early", "early", "investment", "investment",
                                        "conversion", "conversion", "conversion", "finish"), 1):
            for phase in ("shop", "tarot_pack", "cashout", "hand", "blind"):
                root = dict(ante=ante, family=phase, action=idx("PLAY"), final_blind=False)
                eligible = horizon == part["horizon"] and phase in t.V3_PHASES[part["role"]]
                assert t.v3_role_root(part, root) == eligible
                assert t.v3_role_root(dict(part, outcome={"won": False}), dict(root, final_blind=True)) == eligible
    assert len(seen) == 2 * 3 * 4


def nominate(obs, ctx, public, choices, picks=(), phase="hand"):
    mask = np.zeros(s.N_ACTIONS, np.uint8)
    spec = np.tile(np.array([0, -1, 0], np.int32), (s.N_SELECTORS, 1))
    for name, bounds in choices.items():
        mask[idx(name)] = 1
        if bounds:
            spec[s.SEL_ACTIONS.index(idx(name))] = bounds
    legal = h.coverage_v3_legal(mask, spec)
    root = dict(action=idx(next(iter(choices))), picks=list(picks), ante=8, family=phase,
                legal=legal, public_items=h.v3_public_items(obs, legal),
                hctx=ctx.tolist(), zone_counts=public.zone_counts[0].tolist())
    return t.v3_nominate(root, obs, mask, spec, public, 0)


def test_packet_order_and_explicit_omission():
    obs, ctx, *_ = fixture(7, 2)
    order = (4, 1, 2, 0, 3, 6, 5)
    public = packet([(7, 2)], [(0, 0, s.HAND_SELECTOR, order)])
    entry = nominate(obs, ctx, public, {"REORDER_HAND": (7, 7, 127), "JOKER_FRONT_1": None},
                     tuple(range(7)))
    _, arms, catalog, reasons = t.v3_catalog(entry)
    assert (152, order) in arms and list(catalog) == arms
    assert set(reasons) == {idx("JOKER_FRONT_1")}
    entry["evidence"]["unrepresented_legal"].clear()
    with pytest.raises(ValueError, match="explicit reasons"):
        t.v3_catalog(entry)


def test_use_hold_sell_and_directed_public_targets():
    obs, ctx, *_ = fixture()
    group(obs, "consumables")[0, :2] = [1, center("c_death")]
    group(obs, "hand")[3, 1] = center("m_steel")
    public = packet([(7, 0)])
    public.zone_counts[0, 2] = 1
    entry = nominate(obs, ctx, public, {"CASH_OUT": None, "SELL_CONS_0": None,
                                       "USE_CONS_0": (2, 2, 127)}, phase="cashout")
    _, arms, catalog, reasons = t.v3_catalog(entry)
    use = idx("USE_CONS_0")
    assert not reasons and (idx("CASH_OUT"), ()) in arms
    assert catalog[idx("SELL_CONS_0"), ()]["item"] == "c_death"
    assert catalog[use, (3, 0)]["targets"][0][0] == "m_steel"
    assert catalog[use, (0, 3)]["targets"][1][0] == "m_steel"


def test_first_discard_and_play_order():
    obs, ctx, *_ = fixture(3, 1)
    group(obs, "jokers")[0, 1] = center("j_trading")
    ctx[2] = 1024 | 4
    public = packet([(3, 1)])
    public.plays[0, 0] = 3
    entry = nominate(obs, ctx, public, {"PLAY_PAIR": (1, 3, 7), "DISCARD": (1, 3, 7)}, (0, 1))
    _, arms, catalog, _ = t.v3_catalog(entry)
    assert (idx("PLAY_PAIR"), (1, 0)) in arms
    for i in range(3):
        assert "j_trading" in catalog[idx("DISCARD"), (i,)]["discard_engines"]


def test_forced_shop_is_no_comparison():
    obs, ctx, *_ = fixture()
    with pytest.raises(ValueError, match="catalog"):
        nominate(obs, ctx, packet([(7, 0)]), {"END_SHOP": None}, phase="shop")


@pytest.mark.parametrize("ante", [1, 8])
def test_shop_screening_and_source_isolation(ante):
    for i in range(500):
        script = f"seed S{i} deck b_red stake 8\n"
        part = h.coverage_v3_partition(script)
        if part["role"] == "build" and part["horizon"] == h.v3_horizon(ante):
            break
    obs, ctx, *_ = fixture()
    group(obs, "shop")[0, :2] = [1, center("j_trading")]
    public = packet([(7, 0)])
    public.zone_counts[0, 3] = 1
    entry = nominate(obs, ctx, public, {"END_SHOP": None, "BUY_0": None, "REROLL": None}, phase="shop")
    assert t.v3_catalog(entry)[2][idx("BUY_0"), ()]["item"] == "j_trading"
    root = dict(entry["root"], deck="b_red", ante=ante, shop_in_ante=1, script=script, disposition="action-choice")
    ep = dict(part, roots=[root], final_script=script + "end_shop\n")
    key = t.v3_root_key(root)
    required = t.v3_screening([ep], "build", {key: "qualified"}, {key})
    assert (part["split"], "shop-decision", f"{ante}:1:BUY_0:0") in required
    assert not t.v3_screening([ep], "fatal", {key: "outside-role"}, set())
    with pytest.raises(ValueError, match="partition"):
        t.v3_screening([dict(ep, split="forged")], "build", {key: "qualified"}, {key})


def test_ante0_and_material_omissions_are_explicit():
    assert h.v3_horizon(0) == 'early'
    for invalid in (-1, 9, 0.5, True):
        with pytest.raises(ValueError, match='ante outside'):
            h.v3_horizon(invalid)
    obs,ctx,*_ = fixture()
    group(obs,'shop')[0,:2] = [1,center('j_trading')]
    public = packet([(7,0)])
    public.zone_counts[0,3] = 1
    entry = nominate(obs,ctx,public,{'END_SHOP':None,'BUY_0':None,'REROLL':None},phase='shop')
    target=idx('BUY_0')
    entry['actions']=[a for a in entry['actions'] if a[0]!=target]
    entry['evidence']['alternatives']=[d for d in entry['evidence']['alternatives'] if d['action'][0]!=target]
    entry['evidence']['unrepresented_legal']={str(target):'omitted by heuristic'}
    with pytest.raises(ValueError,match='material legal action omitted'):
        t.v3_catalog(entry)


def test_joint_deck_ante_source_counts_and_independent_informative_gate():
    script=next(f"seed ANTE{i} deck b_red stake 8\n" for i in range(500)
                if (p:=h.coverage_v3_partition(f"seed ANTE{i} deck b_red stake 8\n"))["role"]=="build" and p["horizon"]=="early")
    part=h.coverage_v3_partition(script)
    obs,ctx,*_=fixture()
    group(obs,"shop")[0,:2]=[1,center("j_trading")]
    public=packet([(7,0)])
    public.zone_counts[0,3]=1
    entry=nominate(obs,ctx,public,{"END_SHOP":None,"BUY_0":None},phase="shop")
    root=entry["root"]
    root.update(deck="b_red",ante=1,script=script,seed=1,fingerprint=[1,2],shop_in_ante=1,disposition="action-choice")
    entry["native_qualified"]=True
    forced=dict(root,fingerprint=[2,2],disposition="deterministic-action",action=idx("END_SHOP"),picks=[],legal=[[idx("END_SHOP"),0,-1,0]],public_items={})
    ep=dict(part,roots=[root,forced],final_script=script+"end_shop\n")
    selected={t.v3_root_key(root)}
    ledger={t.v3_root_key(root):"qualified",t.v3_root_key(forced):"deterministic-action"}
    counts={}
    req=t.v3_screening([ep],"build",ledger,selected,source_counts=counts)
    joint=f'{part["split"]}|deck-ante|b_red:1'
    assert dict(counts[joint])==dict(observed=2,eligible=1,selected=1,forced=1,outside_horizon=0)
    schema={"synthetic":True}
    plan=dict(coverage_version=3,actor_schema=schema,source_role="build",stages=t.V3_ROLE_STAGES["build"],screening=ledger,
              pack_requirements=sorted(map(list,req)),source_ante_counts={k:dict(v) for k,v in counts.items()},roots=[entry])
    manifest={"meta":{"actor_schema":schema}}
    arms=entry["actions"]
    record=dict(root_index=0,root=root,actions=arms,seeds=t.worlds(0,plan["stages"][0],8),discovery=[[[False,1]]*8 for _ in arms],
                confirmation_actions=arms,confirmation_seeds=t.worlds(0,plan["stages"][1],24),confirmation=[[[False,1]]*24 for _ in arms])
    tied=t.validate_v3_plan(plan,manifest,{"roots":[record]},raise_on_failure=False)
    assert tied["ante_matrix"][joint]["confirmation"]==1 and tied["ante_matrix"][joint]["informative"]==0
    assert joint+"|informative" in tied["missing"]
    record["confirmation"][1]=[[True,9]]*24
    signed=t.validate_v3_plan(plan,manifest,{"roots":[record]},raise_on_failure=False)
    assert signed["ante_matrix"][joint]["informative"]==1 and joint+"|informative" not in signed["missing"]
    report=t.v3_aggregate_ante_audit([signed,dict(source_role="fatal",stage="confirmation",ante_matrix={})])
    assert report["missing"][f'{part["split"]}|deck-ante|b_black:8']=="source-unobserved"
    assert joint not in report["missing"]
    bad=dict(plan,source_ante_counts={**plan["source_ante_counts"],joint:{**plan["source_ante_counts"][joint],"informative":99}})
    with pytest.raises(ValueError,match="source ante count"):
        t.validate_v3_plan(bad,manifest,raise_on_failure=False)
