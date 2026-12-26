"""Pure structural checks. No simulator, artifacts or training imports."""
import json
from dataclasses import replace
from hashlib import sha256

import mechanic_requirements as m
import pytest

S = m.Stage
DEATH = m.Evidence("seed 1", 3, "hand", "death", "c_death", ("source_to_target", "reverse"),
                   S.EFFECTIVE_WEIGHT, 0.5, ((1, 2), (2, 1)))


def test_reviewed_mapping():
    # Pin item-to-role membership independently of any retained corpus.
    mapping = sorted((name, sorted(rule.items)) for name, rule in m.RULES.items())
    assert sha256(repr(mapping).encode()).hexdigest() == "48a451871e3c0124f8561ce7c9bc7a916f230ac6a622c2ad45a0af5469d31eb4"
    assert not m.PRODUCTION_ENABLED
    with pytest.raises(ValueError,match="production evidence not qualified"):
        m.Coverage({}, {}, {}, frozenset()).require_production_ready()
    with pytest.raises(ValueError):
        m.validate_inventory('key: "j_unreviewed"')


@pytest.mark.parametrize("change", [
    dict(item="c_strength"), dict(item="c_unknown"), dict(phase="blind"),
    dict(contrast=("PLAY", "DISCARD")), dict(targets=()), dict(targets=((1, 2), (2, 3))),
    dict(targets=((1, 2), (1, 2))), dict(script="train"), dict(script="seed 0"),
    dict(script="seed 4"), dict(stage=S.TERMINAL_COMPLETE), dict(stage=8),
    dict(weight=0), dict(weight=float("nan")), dict(weight=-1),
])
def test_bad_claim(change):
    with pytest.raises(ValueError):
        m.admit(replace(DEATH, **change))


@pytest.mark.parametrize("stage", [S.TERMINAL_COMPLETE, S.INFORMATIVE, S.TRAINING_RETAINED, S.EFFECTIVE_WEIGHT])
def test_lineage_and_attrition(stage):
    second = replace(DEATH, script="seed 2", stage=stage, weight=float(stage == S.EFFECTIVE_WEIGHT))
    report = m.check([DEATH, replace(DEATH, script="seed 1\ndeck blue"), second])
    assert report.groups["death", "train", S.TERMINAL_COMPLETE] == 2
    assert (("death", "train") in report.missing) == (stage != S.EFFECTIVE_WEIGHT)
    assert ("death", "val") in report.missing
    with pytest.raises(ValueError):
        report.require_complete()


@pytest.mark.parametrize("kind,base", [("arcana", 3), ("celestial", 3), ("standard", 3),
                                        ("buffoon", 2), ("spectral", 2)])
def test_pack_stages(kind, base):
    missing = m.check([]).missing
    for size, remaining in [("normal", 1), ("jumbo", 1), ("mega", 2), ("mega", 1)]:
        pack = f"p_{kind}_{size}"
        name = f"{pack}:{remaining}"
        assert (name, "test") in missing
        offers = base if size == "normal" else base + 2
        row = m.Evidence("seed 4", 5, "pack", name, pack + "_1", ("pick", "skip"),
                         S.INFORMATIVE, pack=(offers, 2 if size == "mega" else 1, remaining), pack_origin="open")
        assert (name, "test") not in m.check([row]).missing
        with pytest.raises(ValueError):
            m.admit(replace(row, pack=(offers, 2 if size == "mega" else 1, 3 - remaining)))
        assert m.admit(replace(row,item="auto:"+kind,pack_origin="auto-tag")) == ("4","test")
        with pytest.raises(ValueError):
            m.admit(replace(row,pack_origin="auto-tag"))


@pytest.mark.parametrize("name,ante", [("early", 2), ("investment", 4), ("conversion", 7), ("finish", 8)])
def test_horizon(name, ante):
    row = m.Evidence("seed 0", ante, "shop", name, "j_joker", m.RULES[name].contrast, S.INFORMATIVE)
    assert m.admit(row) == ("0", "val")
    if name=="early":
        assert m.admit(replace(row,ante=0)) == ("0","val")
    with pytest.raises(ValueError):
        m.admit(replace(row, ante=ante % 8 + 1))


def test_fixture_never_counts_as_natural(monkeypatch):
    effect="c_soul/c_soul"
    assert (effect,"fixture") in m.check([]).missing
    proof=dict(schema="mechanic-fixture-proof-v1",native_sha="a"*64,source_sha="b"*64,
               cases=[dict(item="c_soul",mechanic="c_soul",status="passed",rule_assertion="native::soul_slot",candidate_assertion="candidate::soul_slot")])
    receipt=json.dumps(proof).encode()
    with pytest.raises(ValueError,match="unqualified fixture receipt"):
        m.check([],receipt)
    # Synthetic test-only pins establish structural verification, never actual native qualification.
    monkeypatch.setattr(m,"QUALIFIED_FIXTURE_RECEIPT_SHA",sha256(receipt).hexdigest())
    monkeypatch.setattr(m,"QUALIFIED_FIXTURE_NATIVE_SHA",proof["native_sha"])
    monkeypatch.setattr(m,"QUALIFIED_FIXTURE_SOURCE_SHA",proof["source_sha"])
    report=m.check([],receipt)
    assert (effect,"fixture") not in report.missing
    assert report.groups["c_soul","train",S.AVAILABLE]==0
    assert report.weights["c_soul"]==0
    with pytest.raises(ValueError,match="unqualified fixture receipt"):
        m.check([],receipt+b" ")
    proof["cases"][0]["status"]="failed"
    bad=json.dumps(proof).encode()
    monkeypatch.setattr(m,"QUALIFIED_FIXTURE_RECEIPT_SHA",sha256(bad).hexdigest())
    with pytest.raises(ValueError,match="fixture test receipt"):
        m.check([],bad)


def test_copy_requires_changed_neighbor():
    row = replace(DEATH, mechanic="adjacent_copy", item="j_blueprint", copy_slot=1,
                  contrast=("copy_right", "other_right"), targets=((1, 2, 3), (1, 3, 2)))
    assert m.admit(row) == ("1", "train")
    with pytest.raises(ValueError):
        m.admit(replace(row, targets=((1, 2, 3), (3, 1, 2))))


@pytest.mark.parametrize("item,role", [("c_cryptid", "duplicate"), ("c_medium", "purple_seal")])
def test_spectral_single_target(item, role):
    row = replace(DEATH, mechanic=role, item=item, contrast=("priority", "alternate"))
    with pytest.raises(ValueError):
        m.admit(row)
    assert m.admit(replace(row, targets=((1,), (2,)))) == ("1", "train")


def test_staged_prelabel_vs_post_reader_effect_evidence():
    rows=[replace(DEATH,script=f"seed {i}",stage=S.NATIVE_QUALIFIED,weight=0) for i in (0,1,2,4)]
    pre=m.check(rows,through=S.NATIVE_QUALIFIED)
    post=m.check(rows)
    assert all(("death",split) not in pre.missing for split in ("train","val","test"))
    assert all(("death",split) in post.missing for split in ("train","val","test"))
    assert ("c_death/death","natural-or-fixture") not in pre.missing
    assert ("c_death/death","natural-or-fixture") in post.missing
    assert pre.item_groups["c_death","death","train",S.NATIVE_QUALIFIED]==2


def test_distinct_effects_not_covered_by_unrelated_item_or_modifier():
    row=m.Evidence("seed 1",2,"shop","eternal","j_four_fingers",("acquire","pass"),S.NATIVE_QUALIFIED,modifier="eternal")
    report=m.check([row],through=S.NATIVE_QUALIFIED)
    assert ("j_four_fingers/flush_recognition","natural-or-fixture") in report.missing
    assert {"bl_final_acorn","bl_final_bell","bl_final_heart","bl_final_leaf","bl_final_vessel"}==m.FINAL_BOSSES
    for boss in m.FINAL_BOSSES:
        assert boss not in m.RARE and (boss,"train") in report.missing and (f"{boss}/{boss}","fixture") in report.missing
    assert len(m.PLANET_HANDS)==12 and set(m.PLANET_HANDS)<=m.FIXTURE_REQUIRED


def _comparison_fixture(phase, names, base, *, cards=(), counts=None, specs=()):
    """Synthetic public-shaped inputs only; cannot authenticate native replay."""
    import numpy as np
    import successor_actor as exact
    from antezero_agent.env import IDS
    from mechanic_coverage_audit import family, group
    from nebula_loss_shop_teacher import BUILD_ZONES, public_build_item

    obs=np.zeros(8282,np.float32)
    obs[10],obs[38]=2,IDS["center"]["b_red"]+1
    for zone,i,key,rank,suit in cards:
        row=group(obs,zone)[i]
        row[0],row[1],row[2],row[3]=1,IDS["center"][key]+1,rank,suit
        row[24]=int(rank in (10,11,12))
    mask=np.zeros(exact.N_ACTIONS,np.uint8)
    spec=np.zeros((exact.N_SELECTORS,3),np.int32)
    spec[:,1]=-1
    for name in names:
        mask[exact.CANONICAL_ACTIONS.index(name)]=1
    vm=dict(exact.NATIVE_SELECTOR_MAP)
    for name,v in specs:
        spec[vm[exact.CANONICAL_ACTIONS.index(name)]]=v
    hctx=np.zeros(32,np.int32)
    counts=np.asarray(counts or [0]*9,np.int32)
    context=np.zeros(exact.CONTEXT_SIZE,np.float32)
    legal=[[int(a),*map(int,spec[vm[a]])] if vm[a]>=0 else [int(a),0,-1,0] for a in np.flatnonzero(mask)]
    items={str(a):key for a,*_ in legal if family(exact.CANONICAL_ACTIONS[a]) in BUILD_ZONES and (key:=public_build_item(obs,a)[0]) is not None}
    root=dict(script="seed 1 deck b_red stake 8\n",deck="b_red",seed=1,ante=2,family=phase,action=exact.CANONICAL_ACTIONS.index(base[0]),picks=list(base[1]),
              decision_index=0,fingerprint=[1,2],hctx=hctx.tolist(),zone_counts=counts.tolist(),public_context_sha=sha256(context.tobytes()).hexdigest(),legal=legal,public_items=items)
    return root,obs,mask,spec,hctx,counts,context


def test_exact_visible_death_nomination_not_terminal_or_weight():
    from mechanic_evidence import derive_comparisons
    root,obs,*arrays=_comparison_fixture("hand",["USE_CONS_0"],("USE_CONS_0",(0,1)),
        cards=[("consumables",0,"c_death",0,0),("hand",0,"c_base",2,1),("hand",1,"c_base",3,2)],
        counts=[2,0,1,0,0,0,0,0,0],specs=[("USE_CONS_0",(2,2,3))])
    arms=[(root["action"],(0,1)),(root["action"],(1,0))]
    pairs=derive_comparisons(root,obs,*arrays,arms)
    proof=next(p for p in pairs if p.evidence.mechanic=="death")
    assert proof.evidence.item=="c_death" and proof.evidence.stage==S.NOMINATED and proof.evidence.weight==0
    assert proof.first[1]==proof.second[1][::-1] and len(proof.identity)==64
    with pytest.raises(ValueError,match="public item"):
        derive_comparisons(dict(root,public_items={str(root["action"]):"c_strength"}),obs,*arrays,arms)
    from mechanic_coverage_audit import group
    group(obs,"hand")[1,7]=1
    assert not any(p.evidence.mechanic=="death" for p in derive_comparisons(root,obs,*arrays,arms))


def test_pack_origin_mechanics_second_mega_and_auto_class():
    from mechanic_evidence import pack_origin
    from successor_actor import CANONICAL_ACTIONS as A
    opened=dict(decision_index=0,action=A.index("OPEN_0"),family="shop",picks=[],public_items={str(A.index("OPEN_0")):"p_arcana_mega_1"})
    first=dict(decision_index=1,action=A.index("PICK_0"),family="tarot_pack",picks=[],pack_shape=[5,2,2])
    second=dict(first,decision_index=2,pack_shape=[5,2,1])
    episode=dict(roots=[opened,first,second],decision_trace=[[r["action"],r["picks"]] for r in (opened,first,second)])
    assert pack_origin(episode,second)==("p_arcana_mega_1","open")
    skipped=dict(opened,action=A.index("SKIP_BLIND"),family="blind",public_items={})
    episode=dict(roots=[skipped,first,second],decision_trace=[[r["action"],r["picks"]] for r in (skipped,first,second)])
    assert pack_origin(episode,second)==("auto:arcana","auto-tag")
    with pytest.raises(ValueError,match="source trace"):
        pack_origin(dict(episode,roots=[skipped,first]),second)
    from mechanic_evidence import derive_comparisons
    root,obs,*arrays=_comparison_fixture("buffoon_pack",["PICK_0","PICK_1","SKIP_PACK"],("PICK_0",()),
        cards=[("pack",0,"j_joker",0,0),("pack",1,"j_cavendish",0,0)],counts=[0,0,0,0,0,0,2,0,0])
    root.update(decision_index=1,pack_shape=[2,1,1])
    opened=dict(opened,public_items={str(A.index("OPEN_0")):"p_buffoon_normal_1"})
    episode=dict(roots=[opened,root],decision_trace=[[opened["action"],[]],[root["action"],[]]])
    arms=[(A.index(n),()) for n in ("PICK_0","PICK_1","SKIP_PACK")]
    pairs=derive_comparisons(root,obs,*arrays,arms,episode=episode)
    assert any(p.evidence.mechanic=="p_buffoon_normal:1" and p.evidence.item=="p_buffoon_normal_1" for p in pairs)
    episode=dict(roots=[skipped,root],decision_trace=[[skipped["action"],[]],[root["action"],[]]])
    pairs=derive_comparisons(root,obs,*arrays,arms,episode=episode)
    assert any(p.evidence.mechanic=="p_buffoon_normal:1" and p.evidence.item=="auto:buffoon" for p in pairs)


def test_full_copy_and_mult_order_nomination_actual_visible_slots():
    from mechanic_evidence import derive_comparisons
    keys=["j_blueprint","j_joker","j_cavendish","j_abstract","j_popcorn","j_gros_michel","j_stencil"]
    root,obs,*arrays=_comparison_fixture("hand",["REORDER_JOKERS"],("REORDER_JOKERS",tuple(range(7))),
        cards=[("jokers",i,key,0,0) for i,key in enumerate(keys)],counts=[0,7,0,0,0,0,0,0,0],specs=[("REORDER_JOKERS",(7,7,127))])
    arms=[(root["action"],tuple(range(7))),(root["action"],(0,2,1,3,4,5,6))]
    rows=derive_comparisons(root,obs,*arrays,arms)
    assert {(p.evidence.mechanic,p.evidence.item) for p in rows} >= {("adjacent_copy","j_blueprint"),("joker_order","j_joker"),("joker_order","j_cavendish")}
    assert all(len(p.first[1])==7 and len(p.second[1])==7 for p in rows)
    with pytest.raises(ValueError):
        derive_comparisons(root,obs,*arrays,[arms[0],(root["action"],(0,2,1,3,4))])


def test_shared_buy_use_sell_and_public_blind_tag_contrasts():
    from antezero_agent.env import IDS
    from mechanic_coverage_audit import group
    from mechanic_evidence import derive_comparisons
    from successor_actor import CANONICAL_ACTIONS as A
    names=["BUY_0","BUY_USE_0","SELL_CONS_0","END_SHOP"]
    root,obs,*arrays=_comparison_fixture("shop",names,("BUY_0",()),cards=[("shop",0,"c_hermit",0,0),("consumables",0,"c_hermit",0,0)],
        counts=[0,0,1,1,0,0,0,0,0])
    pairs=derive_comparisons(root,obs,*arrays,[(A.index(name),()) for name in names])
    effects={p.evidence.mechanic:p for p in pairs}
    assert set(effects)>={"purchase_preserve","consumable_use_timing","consumable_sell_timing","liquidity"}
    assert effects["consumable_use_timing"].second[0]==A.index("BUY_0")
    root,obs,*arrays=_comparison_fixture("blind",["SELECT_BLIND","SKIP_BLIND"],("SELECT_BLIND",()))
    obs[26]=1
    group(obs,"blind_tags").reshape(-1)[0]=IDS["tag"]["tag_investment"]+1
    pairs=derive_comparisons(root,obs,*arrays,[(A.index("SELECT_BLIND"),()),(A.index("SKIP_BLIND"),())])
    assert any(p.evidence.mechanic=="tag_delayed_cash" and p.evidence.item=="tag_investment" for p in pairs)


def test_played_and_held_order_require_public_relevant_effect():
    from types import SimpleNamespace

    import numpy as np
    from mechanic_evidence import derive_comparisons
    from successor_actor import HAND_SELECTOR, WIDTH
    root,obs,mask,spec,hctx,counts,context=_comparison_fixture("hand",["PLAY"],("PLAY",(0,1)),
        cards=[("hand",0,"c_base",12,1),("hand",1,"c_base",12,2),("jokers",0,"j_photograph",0,0),("jokers",1,"j_hanging_chad",0,0)],
        counts=[2,2,0,0,0,0,0,0,0],specs=[("PLAY",(2,2,3))])
    hctx[:2]=1024|12
    hctx[24:30]=[2,0,0,0,2,2]
    root["hctx"]=hctx.tolist()
    pairs=derive_comparisons(root,obs,mask,spec,hctx,counts,context,[(root["action"],(0,1)),(root["action"],(1,0))])
    assert {p.evidence.item for p in pairs if p.evidence.mechanic=="played_order"}=={"j_photograph","j_hanging_chad"}
    root,obs,*arrays=_comparison_fixture("hand",["REORDER_HAND"],("REORDER_HAND",tuple(range(8))),
        cards=[("hand",i,"c_base",2+i,1) for i in range(8)]+[("jokers",0,"j_raised_fist",0,0)],
        counts=[8,1,0,0,0,0,0,0,0],specs=[("REORDER_HAND",(8,8,255))])
    arms=[(root["action"],tuple(range(8))),(root["action"],tuple(reversed(range(8))))]
    assert not any(p.evidence.mechanic=="held_order" for p in derive_comparisons(root,obs,*arrays,arms))
    packet=SimpleNamespace(history=arrays[-1][None],order_valid=np.ones((1,1),bool),order_selector=np.array([[HAND_SELECTOR]]),order_masks=np.array([[3]]),
                           order_features=np.ones((1,1,6),np.float32),order_picks=np.array([[list(reversed(range(8)))+[-1]*(WIDTH-8)]]))
    assert any(p.evidence.mechanic=="held_order" and p.evidence.item=="j_raised_fist" for p in derive_comparisons(root,obs,*arrays,arms,packet=packet))


def test_successor_journal_exact_panels_and_reader_weight_specification():
    import sqlite3

    import successor_actor as exact
    import successor_journal as j
    from label_journal import encode
    from mechanic_terminal_teacher import V3_ROLE_STAGES

    order=tuple(range(7))
    aaa=(exact.JOKER_ACTION,order)
    bbb=(exact.JOKER_ACTION,order[::-1])
    ccc=(exact.JOKER_ACTION,(1,0,*order[2:]))
    roots=[dict(script=f"seed {seed} deck b_red stake 8\n",deck="b_red",seed=seed,fingerprint=[seed,2],action=aaa[0],picks=list(aaa[1]),outcome=dict(won=False)) for seed in (1,0,4)]
    plan=dict(coverage_version=3,continuation="exact-successor-actor",ranker_sha=None,source_role="build",stages=list(V3_ROLE_STAGES["build"]),
              model_sha="a"*64,wheel_sha="b"*64,source_sha="c"*64,source_manifest_sha="d"*64,
              roots=[dict(root=r,actions=[aaa,bbb,ccc] if i==0 else [aaa,bbb]) for i,r in enumerate(roots)])
    receipt=exact.native_receipt_fields("b"*64)
    identity=j.generation_identity(encode(plan).encode(),receipt,native_sha="b"*64,model_sha="a"*64,device="cpu",slots=2)
    with pytest.raises(ValueError,match="actor/native/model"):
        j.generation_identity(encode(plan).encode(),dict(receipt,flags=5),native_sha="b"*64,model_sha="a"*64,device="cpu",slots=2)
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE runs(name TEXT PRIMARY KEY,metadata TEXT NOT NULL)")
    db.execute("CREATE TABLE results(name TEXT,task TEXT,value TEXT,PRIMARY KEY(name,task))")
    for phase in ("discovery","confirm"):
        prefix,meta,tasks=j.panel_identity(plan,identity,phase)
        name=prefix+":"+sha256(meta.encode()).hexdigest()[:20]
        db.execute("INSERT INTO runs VALUES (?,?)",(name,meta))
        db.executemany("INSERT INTO results VALUES (?,?,?)",[(name,encode(t),encode([True,9] if t[1]==bbb else [False,0])) for t in tasks])
    report=j.reconstruct_report(db,plan,identity)
    r,p,t,c=j.signed_rows(report,identity)
    assert len(p)==5 and not t and not c
    assert p[0][1:3]==(aaa,bbb) and p[0][-3:]==(24,0,24)
    assert p[1][3]==0 # zero-confidence tie, not removed
    weights=j.reader_edge_weights(r,p)
    assert len(weights)==2 and all(key[0]==0 for key in weights) # no held weight
    assert weights[0,tuple(sorted((aaa,bbb)))]==p[0][3]/3
    with pytest.raises(ValueError,match="retained edge"):
        j.reader_edge_weights(r,[(*p[0][:3],0.5,*p[0][4:]),*p[1:]])
    with pytest.raises(ValueError,match="complete retained"):
        j.reader_edge_weights(r,[p[0],*p[2:]])
    # Durable exact task keys and values, not caller report claims.
    key=encode(tasks[0])
    original=db.execute("SELECT value FROM results WHERE name=? AND task=?",(name,key)).fetchone()[0]
    db.execute("UPDATE results SET value='null' WHERE name=? AND task=?",(name,key))
    with pytest.raises(ValueError,match="terminal value"):
        j.reconstruct_report(db,plan,identity)
    db.execute("UPDATE results SET value=? WHERE name=? AND task=?",(original,name,key))
    assert j.reconstruct_report(db,plan,identity)==report
    db.execute("DELETE FROM results WHERE name=? AND task=?",(name,key))
    with pytest.raises(ValueError,match="ordered tasks"):
        j.reconstruct_report(db,plan,identity)
    db.close()
    with pytest.raises(ValueError,match="prelabel receipt not yet qualified"):
        j.load_verified_reader(None,"synthetic.plan.json","synthetic.json","synthetic.sqlite3",device="cpu")


def test_successor_writer_atomic_batch_and_resume_prefix(tmp_path):
    from label_journal import Journal, encode
    from successor_journal import _resume_prefix, _write_batch
    tasks=[(i,(0,(0,)),i) for i in range(4)]
    j=Journal(tmp_path/"synthetic-only.sqlite3","fixture",encode({"synthetic":True}))
    try:
        assert _resume_prefix(j,tasks,2)==0
        _write_batch(j,tasks[:2],{t:[False,0] for t in tasks[:2]})
        assert _resume_prefix(j,tasks,2)==2
        for bad in ({tasks[2]:[True,9]}, {tasks[2]:[True,9],tasks[3]:None}, {tasks[2]:[True,9],tasks[3]:[False,-1]}):
            with pytest.raises(ValueError):
                _write_batch(j,tasks[2:],bad)
            assert _resume_prefix(j,tasks,2)==2
        # No accepting a hole or partial window from a forged predecessor.
        j.write([tasks[3]],{tasks[3]:[False,0]})
        with pytest.raises(ValueError,match="completed batch prefix"):
            _resume_prefix(j,tasks,2)
    finally:
        j.close()


def test_successor_cli_fails_before_reads_and_legacy_refuses_v3(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import harvest_coverage as harvest
    import mechanic_terminal_teacher as teacher

    args = SimpleNamespace(successor_plan=tmp_path / 'not-read.plan.json',successor_bootstrap_policy=None,run=False)
    monkeypatch.setattr(harvest, 'V3_ACTOR_QUALIFICATION', ("0" * 64, "0" * 64))  # another engine build was qualified
    with pytest.raises(ValueError, match='receipt differs'):
        teacher.successor_cli(args)
    monkeypatch.setattr(harvest, 'require_v3_actor_contract', lambda: None)
    with pytest.raises(ValueError, match='aggregate mechanic prelabel'):
        teacher.successor_cli(args)
    # Historical grading refuses even an empty fake plan before model/native work.
    with pytest.raises(ValueError, match='exact successor journal route'):
        teacher.execute_plan('unused', [], {}, None, None, None, (), None,
                             plan={'coverage_version': 3})
    stem = next(iter(teacher.PREPARED))
    monkeypatch.setattr(teacher, 'BASE', tmp_path)
    (tmp_path / f'{stem}.plan.json').write_text('{"coverage_version":3}')
    with pytest.raises(ValueError, match='exact successor journal route'):
        teacher.prepared_plan(stem, SimpleNamespace(slots=1, discovery=8, confirm=24))


def test_purchase_does_not_qualify_unobserved_engine_or_rare_effect():
    from mechanic_evidence import derive_comparisons
    from successor_actor import CANONICAL_ACTIONS as A

    for item in ('j_perkeo', 'j_invisible', 'j_constellation'):
        names=['BUY_0','END_SHOP']
        root,obs,*arrays=_comparison_fixture('shop',names,('BUY_0',()),
                                             cards=[('shop',0,item,0,0)],counts=[0,0,0,1,0,0,0,0,0])
        pairs=derive_comparisons(root,obs,*arrays,[(A.index(name),()) for name in names])
        assert {p.evidence.mechanic for p in pairs}=={'purchase_preserve'}


def test_structural_event_join_exact_pairs_and_gate_only():
    from dataclasses import replace

    from mechanic_event_evidence import NativeEvents, event_world
    from mechanic_evidence import _join_verified, _root_key, derive_comparisons
    from successor_journal import _collect_verified_mechanics, prepare_successor_mechanics

    root,obs,*arrays=_comparison_fixture('hand',['USE_CONS_0'],('USE_CONS_0',(0,1)),
        cards=[('consumables',0,'c_death',0,0),('hand',0,'c_base',2,1),('hand',1,'c_base',3,2)],
        counts=[2,0,1,0,0,0,0,0,0],specs=[('USE_CONS_0',(2,2,3))])
    arms=((root['action'],(0,1)),(root['action'],(1,0)))
    structural=derive_comparisons(root,obs,*arrays,arms)
    observed=replace(structural[0],first=arms[1],second=arms[0],
                     evidence=replace(structural[0].evidence,targets=(arms[1][1],arms[0][1])))
    event=NativeEvents((observed,),(),event_world(root)[1],_root_key(root),'a'*64,
                       ((arms[0],'b'*64),(arms[1],'c'*64)))
    # Pure join mechanics only; this deliberately cannot qualify native data.
    merged=_join_verified(root,arms,structural,event)
    assert len(merged.comparisons)==1 and merged.comparisons[0].first==arms[1]
    assert merged.comparisons[0].evidence.stage==m.Stage.NATIVE_QUALIFIED
    no_effect=replace(event,comparisons=(),unavailable=((arms,"effect ambiguous despite checked legal arms"),))
    legal_only=_join_verified(root,arms,structural,no_effect)
    assert legal_only.comparisons[0].identity==structural[0].identity
    assert legal_only.comparisons[0].evidence.edge_id==structural[0].identity
    assert legal_only.comparisons[0].evidence.stage==m.Stage.NOMINATED
    for broken in (replace(event,world='successor-public-event-v1:0'),
                   replace(event,step_bindings=event.step_bindings[:1]),
                   replace(event,comparisons=(replace(observed,first=(arms[0][0],(0,))),))):
        with pytest.raises(ValueError):
            _join_verified(root,arms,structural,broken)
    # On an engine that has not passed its checks neither step starts.
    with pytest.MonkeyPatch.context() as patch:
        import harvest_coverage
        patch.setattr(harvest_coverage, 'V3_ACTOR_QUALIFICATION', None)
        with pytest.raises(ValueError,match='not qualified'):
            _collect_verified_mechanics(None,None,None,None)
        with pytest.raises(ValueError,match="not qualified"):
            prepare_successor_mechanics(None,None,None,None,device="cpu")


def test_exact_distinct_no_target_mechanic_edges_count_one_source_group():
    from dataclasses import replace

    from mechanic_evidence import Comparison
    from successor_actor import CANONICAL_ACTIONS as A

    script='seed 17 deck b_red stake 8\n'
    row=m.Evidence(script,1,'shop','purchase_preserve','j_joker',('acquire','pass'),m.Stage.NATIVE_QUALIFIED)
    buy=(A.index('BUY_0'),())
    end=(A.index('END_SHOP'),())
    reroll=(A.index('REROLL'),())
    edges=[Comparison('a'*64,buy,b,row) for b in (end,reroll)]
    rows=[replace(row,edge_id=e.identity) for e in edges]
    result=m.check(rows,through=m.Stage.NATIVE_QUALIFIED)
    split=m.source(script)[1]
    assert len({r.edge_id for r in rows})==2 and result.groups['purchase_preserve',split,m.Stage.NATIVE_QUALIFIED]==1
    assert result.unbound_edges==0
    with pytest.raises(ValueError,match='duplicate comparison'):
        m.check([rows[0],rows[0]])
    with pytest.raises(ValueError,match='edge identity'):
        m.admit(replace(row,edge_id='not-a-hash'))
    assert m.check([row]).unbound_edges==1


def test_exact_income_suffix_semantic_bridge_not_shop_modifier_or_forged_chain():
    from dataclasses import replace

    from mechanic_economy_suffix import NativeEconomyEvidence, paths
    from mechanic_event_evidence import NativeEvents, event_world
    from mechanic_evidence import _join_verified, _root_key
    from successor_journal import _suffix_receipt
    from test_mechanic_economy_suffix import PLAY, RECEIPT, SELL, evidence, round_pair

    arms=(PLAY,SELL)
    for key,kw,expected in (("j_golden",{},True),("j_to_the_moon",{"green":True},False),
                            ("j_joker",{"rented":True,"changed_score":True},False)):
        root,h,s,_,_=round_pair(key,**kw)
        world=event_world(root)[1]
        observed=evidence(root,arms,h,s)
        chains=tuple((path,tuple(step.event.binding.hex() for step in steps)) for path,steps in zip(paths(root,arms),(h,s),strict=True))
        suffix=NativeEconomyEvidence(_root_key(root),world,RECEIPT,arms,observed,attempted_bindings=chains)
        event=NativeEvents((),(),world,_root_key(root),RECEIPT,((PLAY,'b'*64),(SELL,'c'*64)))
        # Pure composition only; independent actual native wrapper is required
        # before this receipt can enter production, which remains disabled.
        merged=_join_verified(root,arms,(),event,suffix)
        assert bool(merged.comparisons)==expected
        assert _suffix_receipt(suffix)['measured']['kind']==observed.kind
        if expected:
            row=merged.comparisons[0].evidence
            assert row.mechanic=='income' and row.phase=='hand' and row.stage==m.Stage.NATIVE_QUALIFIED
        bad=replace(suffix,attempted_bindings=(chains[0],(chains[1][0],chains[1][1][:-1])))
        with pytest.raises(ValueError,match='completed chain'):
            _join_verified(root,arms,(),event,bad)


def test_bootstrap_exact_atomic_receipts_and_approximation_graph(tmp_path):
    import sqlite3
    from contextlib import closing

    from label_journal import Journal
    from successor_bootstrap_receipt import KIND, SCHEMA, decision_receipt, require_production_identity, stages_for
    from successor_journal import _resume_prefix, _write_batch, digest, panel_identity, reconstruct_report

    a=(0,(0,))
    b=(0,(1,))
    root=dict(script="seed 1 deck b_red stake 8\n",deck="b_red",seed=1,fingerprint=[1,2],action=a[0],picks=list(a[1]),outcome=dict(won=False))
    stages=list(stages_for("qualification-smoke")["fatal"])
    plan=dict(coverage_version=3,purpose="qualification-smoke",continuation=KIND,policy_sha="b"*64,stages=stages,roots=[dict(root=root,actions=[a,b])])
    identity=dict(schema=SCHEMA,purpose="qualification-smoke",policy_kind=KIND,native="a"*64,policy_sha="b"*64,source_policy_sha="b"*64,source_base=80400000000,role="fatal",stages=stages,roots_sha=digest([root]))
    path=tmp_path/"exact-smoke.sqlite3"
    for phase in ("discovery","confirm"):
        prefix,meta,tasks=panel_identity(plan,identity,phase)
        journal=Journal(path,prefix,meta)
        try:
            vals={t:[t[1]==a,9 if t[1]==a else 0] for t in tasks}
            flags={t:t[1]==b for t in tasks}
            receipts=dict(zip(tasks,decision_receipt(tasks,[(t,*t[1]) for t in tasks],[],vals,approximate=flags),strict=True))
            with pytest.raises(RuntimeError,match="account"):
                _write_batch(journal,tasks,vals,decisions={})
            assert _resume_prefix(journal,tasks,2,bootstrap=True)==0
            _write_batch(journal,tasks,vals,decisions=receipts)
            assert _resume_prefix(journal,tasks,2,bootstrap=True)==len(tasks)
        finally:
            journal.close()
    with closing(sqlite3.connect(path)) as db:
        report=reconstruct_report(db,plan,identity)
        assert report["roots"][0]["confirmation_approximate_rng_order"]==[[False]*24,[True]*24]
        key=db.execute("SELECT name,task FROM decision_receipts LIMIT 1").fetchone()
        db.execute("UPDATE decision_receipts SET approximate=1-approximate WHERE name=? AND task=?",key)
        with pytest.raises(ValueError,match="approximation status"):
            reconstruct_report(db,plan,identity)
        db.rollback()
        assert reconstruct_report(db,plan,identity)==report
        db.execute("DELETE FROM decision_receipts WHERE name=? AND task=?",key)
        with pytest.raises(ValueError,match="generation mismatch"):
            reconstruct_report(db,plan,identity)
    with pytest.raises(ValueError,match="never learner"):
        require_production_identity(identity)
