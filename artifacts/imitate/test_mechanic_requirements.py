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
    assert sha256(repr(mapping).encode()).hexdigest() == "9a13d544d4ea822a040d8443e9e13343bfec68ce0a0fad03a68729860cfb2e3b"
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
