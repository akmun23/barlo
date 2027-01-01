"""Legal synthetic live transformations, not model training or held evaluation."""
import json
import antezero_sim as sim
import pytest
import numpy as np


def start(boss, joker=None):
    g = sim.Game('TRANS1', 'b_red', 8, True)
    d = json.loads(g.state_json())
    d.update(ante=8, blind_on_deck='Boss')
    d['blind_choices']['Boss'] = boss
    d['blind_states'] = {'Small': 'Skipped', 'Big': 'Skipped', 'Boss': 'Upcoming'}
    g.load_state(json.dumps(d))
    if joker is not None:
        keys = [c[0] for c in sim.centers()]
        g.inject(f'inject_joker {keys.index(joker)} 0 0')
    g.step_observed('select')
    return g


@pytest.mark.parametrize('boss', ['bl_house', 'bl_mark'])
@pytest.mark.parametrize('kind,index,field', [(0,7,'key'),(2,3,'seal'),(2,11,'seal'),(2,13,'seal'),(2,14,'seal'),(2,4,'edition')])
def test_known_targeted_hidden_attribute(boss, kind, index, field):
    g = start(boss)
    slots = [i for i,c in enumerate(json.loads(g.state_json())['hand']) if c['facing']=='back']
    for slot in [slots[0], slots[-1]]:
        w = g.clone()
        w.inject(f'inject_cons {kind} {index} 0')
        action = f'use 0 {1<<slot}'
        assert action in w.legal_codes()
        w.step_observed(action)
        before = w.state_json()
        expected = json.loads(before)['hand'][slot][field]
        marks = w.public_hidden_slot_marks()
        assert len(marks)==32 and len(marks[slot])==8 and marks[slot][0]==1
        assert w.public_hidden_marks_available()
        for k in range(16):
            v = w.clone()
            v.resample_hidden(f'TRANS{k}')
            card = json.loads(v.state_json())['hand'][slot]
            assert card[field]==expected
            if boss=='bl_mark' and card['key']!='m_stone':
                assert card['rank'] in (11,12,13)
            assert v.public_hidden_slot_marks()==marks
            assert v.legal_codes()==w.legal_codes()
        assert w.state_json()==before


@pytest.mark.parametrize('index,field', [(6,'suit'),(7,'rank')])
def test_hidden_whole_hand_transform(index,field):
    g = start('bl_house')
    g.inject(f'inject_cons 2 {index} 0')
    g.step_observed('use 0 0')
    before = g.state_json()
    known = [c[field] for c in json.loads(before)['hand']]
    assert len(set(known))==1
    assert g.public_hidden_marks_available()
    for i in range(16):
        v = g.clone()
        v.resample_hidden(f'TRANS{i}')
        assert [c[field] for c in json.loads(v.state_json())['hand']] == known
        assert v.public_hidden_slot_marks() == g.public_hidden_slot_marks()
    assert g.state_json() == before
    # Compose two public transforms before another draw; do not rely on the
    # hidden actual previous assignment.
    other = 7 if index == 6 else 6
    other_field = 'rank' if index == 6 else 'suit'
    g.inject(f'inject_cons 2 {other} 0')
    g.step_observed('use 0 0')
    expected = [c[other_field] for c in json.loads(g.state_json())['hand']]
    assert len(set(expected)) == 1 and g.public_hidden_marks_available()
    for i in range(8):
        v = g.clone()
        v.resample_hidden(f'COMPOSE{i}')
        assert [c[other_field] for c in json.loads(v.state_json())['hand']] == expected



def test_mark_does_not_infer_faces_when_pareidolia_is_sold():
    g = start('bl_mark', 'j_pareidolia')
    hand = json.loads(g.state_json())['hand']
    assert all(c['facing'] == 'back' for c in hand)
    nonface = np.array([f < 52 and f % 13 not in (9, 10, 11) for f in range(53)])
    before = g.hidden_posterior()
    assert before['available'] and before['hand'][:, nonface].sum() > 1
    assert 'sell_joker 0' in g.legal_codes()
    g.step_observed('sell_joker 0')
    after = g.hidden_posterior()
    assert after['available']
    np.testing.assert_allclose(after['hand'], before['hand'], atol=1e-12)
    plain = start('bl_mark').hidden_posterior()
    assert plain['available'] and len(plain['hand'])
    assert not plain['hand'][:, nonface].any()
