"""One-step native diagnostics only. Board stages history loss explicitly.
Seed headers describe origins, not replayable scripts or qualified roots.
"""

import json
from hashlib import sha256

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from harvest_coverage import coverage_v3_legal, v3_public_items
from mechanic_coverage_audit import INV, group
from mechanic_event_evidence import capture, event_comparisons
from mechanic_evidence import Comparison, _root_key, derive_comparisons
from mechanic_requirements import RULES, Evidence, Stage
from test_successor_final_boss_candidates import PLAY, SELECT, Board, idx
from test_successor_rare_candidates import DISCARD, END, USE, inject_jokers, small

HAND = "seed RARERULE deck b_red stake 1\nselect\n"
SHOP = "seed PC00017 deck b_checkered stake 1\nselect\nplay 0 1 2 3 5\ncash_out\n"


def contrast(b, left, right, *events, structural=None):
    before, _, mask, spec, ctx = (a[0] for a in b.base)
    phase = ("blind", "hand", "cashout", "shop")[before[:10].argmax()]
    script = {"blind": HAND.splitlines()[0] + "\n", "hand": HAND, "shop": SHOP}[phase]
    context = exact.public_contexts(b.core, [0])[0]
    legal = coverage_v3_legal(mask, spec)
    root = dict(script=script, family=phase, ante=int(before[10]), action=left[0],
                picks=left[1], hctx=ctx.tolist(), zone_counts=b.counts[0].tolist(),
                legal=legal, public_items=v3_public_items(before, legal),
                public_context_sha=sha256(context.tobytes()).hexdigest(),
                diagnostic_obs_sha=sha256(before.tobytes()).hexdigest())
    inputs = root, before, mask, spec, ctx, b.counts[0], context
    assert {left, right} <= b.arms(left)
    steps = []
    for arm in (left, right):
        b.reset()  # same StartPool entry and reset seed, checks all five buffers
        np.testing.assert_array_equal(b.core.actor_zone_counts([0]), b.counts)
        np.testing.assert_array_equal(exact.public_contexts(b.core, [0])[0], context)
        assert not b.step(arm)["terminated"][0]
        step = capture(root, before, arm, b.obs, world="staged-reset-1")
        assert step.arm == arm and step.after == b.obs.tobytes()
        steps.append(step)

    def expected(effect, item):
        row = Evidence(script, root["ante"], phase, effect, item, RULES[effect].contrast,
                       Stage.NOMINATED, targets=(left[1], right[1]) if effect in ("enhance", "destroy", "death", "purple_seal") else (),
                       planet_hand={"c_pluto": "HighCard", "c_mercury": "Pair"}.get(item, ""))
        return Comparison(_root_key(root), left, right, row)

    actual = event_comparisons(*inputs, *steps)
    assert actual == tuple(expected(*event) for event in events)
    if structural:
        assert expected(*structural) in derive_comparisons(*inputs, (left, right))
    return before, *(np.frombuffer(s.after, np.float32) for s in steps)


def test_green_play_vs_discard_and_no_trigger_contrast():
    b = small("j_green_joker")
    old, play, discard = contrast(b, (PLAY, (0,)), (DISCARD, (0,)), ("scaling", "j_green_joker"))
    assert [group(o, "jokers")[0, 14] for o in (old, play, discard)] == [0, 1, 0]
    b.reset()
    # Both legal plays grow Green. Neither arm preserves its starting Mult.
    _, x, y = contrast(b, (PLAY, (0,)), (PLAY, (1,)))
    assert group(x, "jokers")[0, 14] == group(y, "jokers")[0, 14] == 1


def test_burnt_first_discard():
    old, x, y = contrast(small("j_burnt"), (DISCARD, (0,)), (PLAY, (0,)), ("discard_event", "j_burnt"))
    assert [tuple(group(o, "hand_levels")[11, :3]) for o in (old, x, y)] == [
        (1, 5, 1), (2, 15, 2), (1, 5, 1)]


def test_runner_declared_straight():
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, ["j_runner"])
    g.step_observed("select")
    state = json.loads(g.state_json())
    # Purple has no play effect and distinguishes these staged cards from
    # any matching base cards drawn on refill. A 2–6 straight stays below 300.
    for i, card in enumerate(state["hand"][:5]):
        suit, nominal = (("Hearts", .003), ("Diamonds", .002))[i % 2]
        card.update(card=f"{suit[0]}_{6-i}", rank=6-i, suit=suit,
                    suit_nominal_original=nominal, seal="Purple")
    old, x, y = contrast(Board(json.dumps(state)), (idx("PLAY_STRAIGHT"), (4, 3, 2, 1, 0)),
                         (PLAY, (0,)), ("scaling", "j_runner"))
    assert [group(o, "jokers")[0, 18] for o in (old, x, y)] == [0, 15, 0]
    assert group(x, "hand_levels")[7, 3] == 1


@pytest.mark.parametrize("code,item,effect", [
    ("0 3", "c_empress", "enhance"), ("0 12", "c_hanged_man", "destroy"),
    ("0 13", "c_death", "death"), ("2 14", "c_medium", "purple_seal"),
])
def test_directed_card_events(code, item, effect):
    g = sim.Game("RARERULE", "b_red", 1)
    g.step_observed("select")
    g.inject(f"inject_cons {code} 0")
    b = Board(g.state_json())
    hand = group(b.obs, "hand").copy()
    order = sorted(range(8), key=lambda i: tuple(hand[i, 2:4]))
    i, j = order[0], order[-1]
    picks = ((i, j), (j, i)) if effect == "death" else ((i,), (j,))
    old, x, y = contrast(b, (USE, picks[0]), (USE, picks[1]), (effect, item))
    assert INV["center"][group(old, "consumables")[0, 1]] == item
    for slot, out in ((i, x), (j, y)):
        assert not group(out, "consumables").any()
        rows = group(out, "hand")
        matches = (rows[:, 0] > 0) & np.all(rows[:, 2:4] == hand[slot, 2:4], axis=1)
        if effect == "death":
            assert matches.sum() == 2
        elif effect == "destroy":
            assert not matches.any() and out[29] == old[29] - 1
        elif effect == "enhance":
            assert INV["center"][rows[slot, 1]] == "m_mult" and rows[slot, 14] == 4
        else:
            assert rows[slot, 5] == 4


def test_gold_seal_payoff():
    g = sim.Game("RARERULE", "b_red", 1)
    g.step_observed("select")
    state = json.loads(g.state_json())
    state["hand"][0]["seal"] = "Gold"
    old, x, y = contrast(Board(json.dumps(state)), (PLAY, (0,)), (PLAY, (1,)), ("payoff_gold", "Seal::Gold"))
    assert group(old, "hand")[0, 5] == 1 and x[12] == old[12] + 3 == y[12] + 3


@pytest.mark.parametrize("verb,mechanic,item", [
    ("USE_CONS_0", "consumable_use_timing", "c_pluto"),
    ("BUY_0", "purchase_preserve", "c_mercury"),
    ("SELL_CONS_0", "consumable_sell_timing", "c_pluto"),
])
def test_shop_vs_preserve(verb, mechanic, item):
    g = sim.Game("PC00017", "b_checkered", 1)
    for action in ("select", "play 47", "cash_out"):
        g.step_observed(action)
    inject_jokers(g, ["j_constellation"])
    g.inject("inject_cons 1 8 0")
    g.inject("inject_cons 1 0 0")
    state = json.loads(g.state_json())
    offer = state["consumables"].pop()
    offer["added_to_deck"] = False
    state["shop_jokers"][0] = offer
    # Buy and sale are structural only. Check their native consequences separately.
    events = (("specialize", "c_pluto"), ("consumable_scaling", "j_constellation")) if verb == "USE_CONS_0" else ()
    old, x, y = contrast(Board(json.dumps(state)), (idx(verb), ()), (END, ()), *events,
                         structural=(mechanic, item))

    def inventory(obs):
        return [INV["center"][r[1]] for r in group(obs, "consumables") if r[0]]

    assert inventory(old) == inventory(y) == ["c_pluto"]
    assert x[3] and y[0] and old[12] == y[12]
    assert inventory(x) == (["c_pluto", "c_mercury"] if verb == "BUY_0" else [])
    if verb == "BUY_0":
        assert old[12] - x[12] == group(old, "shop")[0, 9] > 0
    elif verb == "SELL_CONS_0":
        assert x[12] - old[12] == group(old, "consumables")[0, 10] > 0
    else:
        assert x[12] == old[12]
        assert tuple(group(x, "hand_levels")[11, :3]) == (2, 15, 2)
        assert group(x, "jokers")[0, 15] == np.float32(1.1)
        assert group(old, "jokers")[0, 15] == group(y, "jokers")[0, 15] == 1


def test_economy_skip_vs_small_blind():
    state = json.loads(sim.Game("RARERULE", "b_red", 1).state_json())
    state["blind_tags"]["Small"] = "tag_economy"
    old, x, y = contrast(Board(json.dumps(state)), (idx("SKIP_BLIND"), ()), (SELECT, ()),
                         ("tag_history_cash", "tag_economy"))
    assert INV["tag"][group(old, "blind_tags")[0, 0]] == "tag_economy"
    assert x[0] and x[26] == 2 and x[33] == 1 and y[1] and y[33] == 0
    assert x[12] == 2 * old[12] == 2 * y[12] > 0


def _plain_board(joker, faces, *, repeated=None):
    """Stage visible cards by moving the actual standard-deck copies, not cloning."""
    g=sim.Game('RARERULE','b_red',1)
    inject_jokers(g,(joker,))
    g.step_observed('select')
    state=json.loads(g.state_json())
    pool=state['hand']+state['deck']
    chosen=[]
    for face in faces:
        i=next(i for i,c in enumerate(pool) if (c['rank'],c['suit'])==face)
        chosen.append(pool.pop(i))
    n=len(state['hand'])-len(chosen)
    state['hand'],state['deck']=chosen+pool[:n],pool[n:]
    for c in state['hand']:
        c['facing']='front'
    for c in state['deck']:
        c['facing']='back'
    if repeated:
        state['hands'][repeated]['played_this_round']=1
        state['hands'][repeated]['played']=1
        state['hands_played_round']=1
        state['hands_left']-=1
    return Board(json.dumps(state))



def _shown_slots(board,faces):
    suits={name:i+1 for i,name in enumerate(('Spades','Hearts','Clubs','Diamonds'))}
    rows=group(board.obs,'hand')
    slots=[]
    for rank,suit in faces:
        match=[i for i,r in enumerate(rows) if r[0] and not r[7] and (r[2],r[3])==(rank,suits[suit])]
        assert len(match)==1, 'staged card must be uniquely publicly shown'
        slots.append(match[0])
    return slots


_PAIR=[(2,'Spades'),(2,'Hearts'),(14,'Clubs'),(4,'Spades'),(6,'Clubs'),(8,'Spades'),(10,'Clubs'),(12,'Spades')]


@pytest.mark.parametrize('joker,effect,faces,left,right,repeated',[
    ('j_jolly','hand_activation',_PAIR,('PLAY_PAIR',(0,1)),('PLAY',(2,)),None),
    ('j_sly','hand_activation',_PAIR,('PLAY_PAIR',(0,1)),('PLAY',(2,)),None),
    ('j_duo','hand_activation',_PAIR,('PLAY_PAIR',(0,1)),('PLAY',(2,)),None),
    ('j_card_sharp','repeat_hand_activation',_PAIR,('PLAY_PAIR',(0,1)),('PLAY',(2,)),'Pair'),
    ('j_blackboard','held_suit_activation',[(2,'Hearts'),(2,'Diamonds'),*_PAIR[2:]],('PLAY_PAIR',(0,1)),('PLAY',(2,)),None),
    ('j_seeing_double','scoring_suit_activation',[(2,'Clubs'),(2,'Hearts'),*_PAIR[2:]],('PLAY_PAIR',(0,1)),('PLAY',(2,)),None),
    ('j_four_fingers','flush_recognition',[(2,'Hearts'),(4,'Hearts'),(6,'Hearts'),(8,'Hearts'),(14,'Clubs'),(10,'Spades'),(11,'Diamonds'),(13,'Clubs')],('PLAY_FLUSH',(0,1,2,3)),('PLAY',(4,)),None),
    ('j_shortcut','flush_recognition',[(5,'Hearts'),(7,'Spades'),(9,'Clubs'),(11,'Diamonds'),(13,'Hearts'),(14,'Clubs'),(2,'Diamonds'),(3,'Spades')],('PLAY_STRAIGHT',(0,1,2,3,4)),('PLAY',(5,)),None),
    ('j_splash','extra_scoring_cards',_PAIR,('PLAY_PAIR',(0,1,2)),('PLAY_PAIR',(0,1)),None),
])
def test_plain_conditional_event_actual_score(joker,effect,faces,left,right,repeated):
    b=_plain_board(joker,faces,repeated=repeated)
    slots=_shown_slots(b,faces)
    old,x,y=contrast(b,(idx(left[0]),tuple(slots[i] for i in left[1])),
                     (idx(right[0]),tuple(slots[i] for i in right[1])),(effect,joker))
    # The helper checks native last-hand chips/mult arithmetic and recognized
    # type, so no standalone score heuristic is accepted as event proof.
    assert group(x,'round_ctx')[0,0]>0 and group(y,'round_ctx')[0,0]>0
    assert old[34]+1==x[34]==y[34]


@pytest.mark.parametrize('item,effect,dh,dd',[('j_juggler','hand_size',1,0),('j_merry_andy','discard_capacity',-1,3)])
def test_immediate_capacity_actual_acquisition(item,effect,dh,dd):
    from test_successor_economy_modifiers import shop

    # Enough cash that the price costs no interest: capacity is the only effect.
    g=shop(dollars=40)
    template=sim.Game('CAPACITY','b_red',8)
    inject_jokers(template,(item,))
    offer=json.loads(template.state_json())['jokers'][0]
    offer['added_to_deck']=False
    state=json.loads(g.state_json())
    replaced=state['shop_jokers'][0]['key']
    state['shop_jokers'][0]=offer
    state['used_jokers']=sorted((set(state['used_jokers'])-{replaced})|{item})
    old,x,y=contrast(Board(json.dumps(state)),(idx('BUY_0'),()),(END,()),(effect,item))
    assert x[20]-old[20]==dh and y[20]==old[20]
    if dd:
        assert x[14]-old[14]==dd and y[14]==old[14]


@pytest.mark.parametrize('item,effect,extra',[('j_marble','deck_addition',()),('j_certificate','deck_addition',()),
    ('j_riff_raff','joker_generation',()),('j_cartomancer','consumable_generation',()),
    ('j_madness','joker_destruction',('j_joker',)),('j_ceremonial','joker_destruction',('j_joker',))])
def test_actual_blind_lifecycle(item,effect,extra):
    g=sim.Game('RARERULE','b_red',1)
    inject_jokers(g,(item,*extra))
    state=json.loads(g.state_json())
    state['blind_tags']['Small']='tag_investment'  # deferred tag; no immediate deck/Joker/resource effect
    old,x,y=contrast(Board(json.dumps(state)),(SELECT,()),(idx('SKIP_BLIND'),()),(effect,item))
    assert x[1] and x[33]==old[33] and y[33]==old[33]+1


def test_actual_dna_first_single_card_generation():
    b=_plain_board('j_dna',_PAIR)
    slots=_shown_slots(b,_PAIR)
    old,x,y=contrast(b,(PLAY,(slots[2],)),(idx('PLAY_PAIR'),(slots[0],slots[1])),('generation','j_dna'))
    assert x[29]==old[29]+1 and y[29]==old[29]
