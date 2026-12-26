"""Native gameplay, boss/deck choices and event evidence. Shared test fixtures."""

import json
from collections import Counter

import antezero_sim as sim
import numpy as np
import pytest
import successor_actor as exact
from successor_actor import successor_terminal_status
from successor_mechanic_candidates import INV, VMAP, candidate_evidence, group, successor_candidate_arms


# Actual staged public boss candidate contrasts, never clean roots or terminal labels.

idx=exact.CANONICAL_ACTIONS.index
PLAY=idx('PLAY')
SELL=idx('SELL_JOKER_0')
SELECT=idx('SELECT_BLIND')


def setup_root(pool, sid):
    assert tuple(sim.balatro_action_names()) == exact.CANONICAL_ACTIONS
    assert tuple(map(tuple, sim.balatro_action_selection_map())) == exact.NATIVE_SELECTOR_MAP
    core = sim.BalatroCoreVecEnv(1, 1, obs_hide_face_down=True)
    core.set_start(0, pool, sid, False)
    active = np.ones(1, np.uint8)
    buffers = (
        np.zeros((1, sim.balatro_obs_layout()[1]), np.float32),
        np.zeros((1, 44), np.float32),
        np.zeros((1, exact.N_ACTIONS), np.uint8),
        np.zeros((1, exact.N_SELECTORS, 3), np.int32),
        np.zeros((1, 32), np.int32),
    )
    core.reset_active(np.ones(1, np.uint64), active, *buffers)
    return core, active, buffers


def stage(boss,jokers,ante=8,select=True,rank=None,one_hand=False):
    g=sim.Game('BOSSRULE','b_red',1)
    state=json.loads(g.state_json())
    state['ante'],state['blind_on_deck'],state['blind_choices']['Boss']=ante,'Boss',boss
    state['blind_states']={'Small':'Skipped','Big':'Skipped','Boss':'Upcoming'}
    g.load_state(json.dumps(state))
    inject_jokers(g, jokers)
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
        self.core.computed(self.active,*self.inputs.base)
        root=dict(action=base[0],picks=base[1],ante=int(obs[10]),hctx=hctx.tolist(),
                  zone_counts=self.core.actor_zone_counts([0])[0])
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


# Lawful staged rare-game candidate contrasts; raw history never qualifies.
#
# Uses the same diagnostic native Board/actual candidate generator as the final
# boss tests. Only contrasted public arms are stepped, no terminal labels or
# model inference. Stage preconditions explicitly rather than hunt rare RNG.

USE = idx("USE_CONS_0")
DISCARD = idx("DISCARD")
END = idx("END_SHOP")
PICK = idx("PICK_0")
SKIP_PACK = idx("SKIP_PACK")
LEGENDARIES = {"j_caino", "j_triboulet", "j_yorick", "j_chicot", "j_perkeo"}


def inject_jokers(g, keys):
    centers = [c[0] for c in sim.centers()]
    for key in keys:
        g.inject(f"inject_joker {centers.index(key)} 0 0")


def small(joker, *, ranks=None, consumable=None, ability=None, extra=()):
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, (joker, *extra))
    g.step_observed("select")
    if consumable:
        g.inject(f"inject_cons {consumable} 0")
    state = json.loads(g.state_json())
    if ranks:
        for i, (n, letter) in enumerate(ranks):
            suit, nominal = (("Hearts", .003), ("Diamonds", .002))[i]
            state["hand"][i].update(card=f"{suit[0]}_{letter}", rank=n, suit=suit,
                                    suit_nominal_original=nominal)
    if ability:
        state["jokers"][0]["ability"].update(ability)
    return Board(json.dumps(state))


def keys(b, zone):
    return obs_keys(b.obs, zone)


def test_caino_face_destruction_candidate_contrast():
    b = small("j_caino", ranks=((11, "J"), (10, "T")), consumable="0 12")
    face, number = (USE, (0,)), (USE, (1,))
    assert {face, number} <= b.arms(face)
    assert candidate_evidence(b.obs, face)["item"] == "c_hanged_man"
    assert group(b.obs, "jokers")[0, 22] == 1
    count = b.obs[29]
    b.step(face)
    assert group(b.obs, "jokers")[0, 22] == 2 and b.obs[29] == count - 1
    assert keys(b, "consumables") == []
    b.reset()
    b.step(number)
    assert group(b.obs, "jokers")[0, 22] == 1 and b.obs[29] == count - 1
    assert keys(b, "consumables") == []


@pytest.mark.parametrize("royal", [(13, "K"), (12, "Q")])
def test_triboulet_royal_vs_jack_candidates(royal):
    b = small("j_triboulet", ranks=(royal, (11, "J")))
    yes, no = (PLAY, (0,)), (PLAY, (1,))
    assert {yes, no} <= b.arms(yes)
    assert b.step(yes)["hand_score"][0] == 30
    b.reset()
    assert b.step(no)["hand_score"][0] == 15


def test_yorick_threshold_discard_candidates():
    b = small("j_yorick", ranks=((11, "J"), (11, "J")), ability={"yorick_discards": 2.0})
    two, one = (DISCARD, (0, 1)), (DISCARD, (0,))
    assert {two, one} <= b.arms(two)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (1, 2)
    b.step(two)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (2, 23)
    b.reset()
    b.step(one)
    assert tuple(group(b.obs, "jokers")[0, 22:24]) == (1, 1)


def test_perkeo_hold_or_use_planet_candidates():
    g = sim.Game("PC00017", "b_checkered", 1)
    for action in ("select", "play 47", "cash_out"):
        g.step_observed(action)
    inject_jokers(g, ("j_perkeo",))
    g.inject("inject_cons 1 8 0")
    b = Board(g.state_json())
    hold, use = (END, ()), (USE, ())
    assert {hold, use} <= b.arms(hold)
    assert keys(b, "consumables") == ["c_pluto"]
    b.step(hold)
    assert keys(b, "consumables") == ["c_pluto", "c_pluto"]
    assert tuple(group(b.obs, "consumables")[:2, 4]) == (0, 4)
    assert group(b.obs, "hand_levels")[11, 0] == 1
    b.reset()
    b.step(use)
    assert hold in b.arms(hold)
    b.step(hold)
    assert keys(b, "consumables") == []
    assert group(b.obs, "hand_levels")[11, 0] == 2


def test_soul_pick_or_skip_candidate():
    g = sim.Game("RARERULE", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["blind_tags"]["Small"] = "tag_ethereal"
    g.load_state(json.dumps(state))
    g.step_observed("skip")
    state = json.loads(g.state_json())
    assert state["pack_choices"] == 1
    cards = state["pack_cards"]
    slot = next((i for i, c in enumerate(cards) if c["key"] == "c_soul"), None)
    if slot is None:
        cards[0]["key"] = "c_soul"
    else:
        cards[0], cards[slot] = cards[slot], cards[0]
    b = Board(json.dumps(state))
    use, skip = (PICK, ()), (SKIP_PACK, ())
    assert {use, skip} <= b.arms(skip)
    assert candidate_evidence(b.obs, use)["item"] == "c_soul"
    b.step(use)
    jokers = keys(b, "jokers")
    assert len(jokers) == 1 and jokers[0] in LEGENDARIES
    b.reset()
    b.step(skip)
    assert keys(b, "jokers") == []


@pytest.mark.parametrize("mature", [False, True])
def test_invisible_sale_or_retain_candidates(mature):
    b = small("j_invisible", extra=("j_joker",), ability={"invis_rounds": 2.0 if mature else 1.0})
    keep, sell = (PLAY, (0,)), (SELL, ())
    assert {keep, sell} <= b.arms(keep)
    assert candidate_evidence(b.obs, sell)["item"] == "j_invisible"
    b.step(keep)
    assert keys(b, "jokers") == ["j_invisible", "j_joker"]
    b.reset()
    b.step(sell)
    assert keys(b, "jokers") == ["j_joker"] * (2 if mature else 1)


# Fresh native deck resources and staged deck-specific effects, not winrate labels.
#
# Existing independent Rust budget and scoring tests already prove Black's
# three-hand budget and Plasma arithmetic. This file checks the actor-facing
# 15-deck resources, meaningful candidate routes, and observable deck effects.
# All edited Board roots explicitly reject clean public-history admission.

SKIP, REDEEM = map(idx, ("SKIP_BLIND", "REDEEM_0"))
GO, PASS = (SELECT, ()), (SKIP, ())
# Gold-stake starting values: cash, hands, discards, hand/Joker/consumable limits, cards.
BASE = (4, 4, 2, 8, 5, 2, 52)
DECKS = {
    f"b_{name}": BASE
    for name in (
        "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic"
    ).split()
}
DECKS.update(
    b_red=(4, 4, 3, 8, 5, 2, 52),
    b_blue=(4, 5, 2, 8, 5, 2, 52),
    b_yellow=(14, 4, 2, 8, 5, 2, 52),
    b_black=(4, 3, 2, 8, 6, 2, 52),
    b_magic=(4, 4, 2, 8, 5, 3, 52),
    b_nebula=(4, 4, 2, 8, 5, 1, 52),
    b_abandoned=(4, 4, 2, 8, 5, 2, 40),
    b_painted=(4, 4, 2, 10, 4, 2, 52),
)
OWNED = {
    "b_magic": {"v_crystal_ball"},
    "b_nebula": {"v_telescope"},
    "b_zodiac": {"v_tarot_merchant", "v_planet_merchant", "v_overstock_norm"},
}
START_CONS = {"b_magic": ["c_fool", "c_fool"], "b_ghost": ["c_hex"]}
CENTERS = [row[0] for row in sim.centers()]


def obs_keys(obs, zone):
    return [INV["center"][int(row[1])] for row in group(obs, zone) if row[0]]


def fresh(deck, *, select=False, seed="DECKRULE"):
    script = f"seed {seed} deck {deck} stake 8\n" + ("select\n" if select else "")
    pool = sim.StartPool()
    sid = pool.add(script, [int(select)])[0]
    core, active, buf = setup_root(pool, sid)
    assert core.public_history_complete([0]) == [True]
    packet = exact.Buffers(core, 1).rows(active, [0])
    assert np.array_equal(packet.zone_counts[0], core.actor_zone_counts([0])[0])
    return pool.clone_game(sid), core, active, buf, packet


def clean_arms(buf, packet, base):
    obs, _, mask, spec, ctx = [a[0] for a in buf]
    root = dict(
        action=base[0], picks=base[1], ante=int(obs[10]), hctx=ctx.tolist(), zone_counts=packet.zone_counts[0].tolist()
    )
    arms = successor_candidate_arms(root, obs, packet.plays[0], packet.values[0], mask, spec, VMAP, packet, 0)
    assert base in arms
    return set(arms)


def checked_step(core, active, buf, arm):
    a, p = arm
    act = np.array([a], np.int32)
    picks = exact.pad_macro(a, p)[None]
    exact.decision_disposition(buf[2], buf[3], buf[4], np.asarray(core.actor_zone_counts([0]), np.int32), act, picks)
    info = core.step_active(act, picks, active, *buf)
    assert successor_terminal_status(info, active) == []
    return info


@pytest.mark.parametrize("deck", DECKS)
def test_all_fresh_deck_public_resources_and_first_decisions(deck):
    money, hands, discards, hand_limit, jokers, cons, cards = DECKS[deck]
    g, core, active, buf, packet = fresh(deck)
    obs = buf[0][0]
    assert obs[0] == 1 and obs[37] == 8
    assert obs[38] == sorted([*DECKS, "b_challenge"]).index(deck) + 1
    assert tuple(obs[[12, 20, 21, 22, 29]]) == (money, hand_limit, jokers, cons, cards)
    assert set(obs_keys(obs, "consumables")) == set(START_CONS.get(deck, []))
    assert obs_keys(obs, "consumables") == START_CONS.get(deck, [])
    voucher_flags = group(obs, "round_ctx")[0, 46 : 46 + len(sim.balatro_voucher_keys())]
    assert {v for v, owned in zip(sim.balatro_voucher_keys(), voucher_flags, strict=True) if owned} == OWNED.get(
        deck, set()
    )

    # Compare public deck composition, never hidden draw order. Erratic's
    # actual 52-card random multiset is visible, not assumed standard.
    rows = group(obs, "deck")
    pips = Counter(tuple(map(int, row[2:4])) for row in rows if row[0])
    assert sum(pips.values()) == cards
    ranks = set(range(2, 15))
    if deck == "b_abandoned":
        assert pips == Counter({(r, s): 1 for r in ranks - {11, 12, 13} for s in range(1, 5)})
    elif deck == "b_checkered":
        assert pips == Counter({(r, s): 2 for r in ranks for s in (1, 2)})
    elif deck == "b_erratic":
        assert all(r in ranks and 1 <= s <= 4 for r, s in pips)
        assert len(pips) < 52 and max(pips.values()) > 1
        # The public multiset equals the native deck view; no order is used.
        raw = json.loads(g.state_json())["deck"]
        suits = {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}
        assert pips == Counter((c["rank"], suits[c["suit"]]) for c in raw)
    else:
        assert pips == Counter({(r, s): 1 for r in ranks for s in range(1, 5)})

    # These are actual fresh actor decisions, not a heuristic deck policy.
    arms = clean_arms(buf, packet, GO)
    assert {GO, PASS} <= arms
    for i, item in enumerate(START_CONS.get(deck, [])):
        assert (idx(f"SELL_CONS_{i}"), ()) in arms
        assert (idx(f"USE_CONS_{i}"), ()) not in arms  # Fool has no history; Hex no Joker.
    checked_step(core, active, buf, GO)
    assert buf[0][0, 1] == 1
    assert tuple(buf[0][0, 13:15]) == (hands, discards)
    assert core.actor_zone_counts([0])[0][0] == hand_limit
    assert buf[0][0, 16] == (600 if deck == "b_plasma" else 300)
    # Painted's actual extra slots and full-hand reorder are represented.
    if deck == "b_painted":
        vi = VMAP[exact.HAND_ACTION]
        assert buf[2][0, exact.HAND_ACTION] == 1
        np.testing.assert_array_equal(buf[3][0, vi], [10, 10, 1023])


@pytest.mark.parametrize("deck,reward", [("b_red", 3), ("b_blue", 4), ("b_black", 2), ("b_green", 8)])
def test_staged_deck_cashout_economy(deck, reward):
    # At $4 no interest is paid. One actual winning hand, no discards used.
    g = sim.Game("DECKRULE", deck, 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    assert json.loads(g.state_json())["round_dollars"] == reward
    g.step_observed("cash_out")
    assert g.dollars == 4 + reward


def one_hand_shop(deck):
    g = sim.Game("DECKRULE", deck, 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    g.step_observed("cash_out")
    return g


def test_yellow_extra_cash_changes_actual_voucher_affordability():
    red, yellow = [Board(one_hand_shop(deck).state_json()) for deck in ("b_red", "b_yellow")]
    redeem, advance = (REDEEM, ()), (idx("END_SHOP"), ())
    assert red.obs[12] == 7 and yellow.obs[12] == 19
    assert redeem not in red.arms(advance)
    assert redeem in yellow.arms(advance)
    assert candidate_evidence(yellow.obs, redeem)["item"] in sim.balatro_voucher_keys()
    yellow.step(redeem)
    assert yellow.obs[12] == 9


def test_green_no_interest_even_with_full_bank_and_zodiac_market():
    g = sim.Game("DECKRULE", "b_green", 8)
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"], s["dollars"] = 1, 25
    g.load_state(json.dumps(s))
    g.step_observed("play 1")
    assert json.loads(g.state_json())["round_dollars"] == 8  # $6 hands + $2 discards, no interest.
    g.step_observed("cash_out")
    assert g.dollars == 33

    z = one_hand_shop("b_zodiac")
    s = json.loads(z.state_json())
    assert s["shop_joker_max"] == 3 and len(s["shop_jokers"]) == 3
    assert s["tarot_rate"] == pytest.approx(9.6) and s["planet_rate"] == pytest.approx(9.6)
    b = Board(z.state_json())
    assert b.counts[0, 3] == 3 and (idx("END_SHOP"), ()) in b.arms((idx("END_SHOP"), ()))


def test_magic_fool_and_ghost_hex_actual_candidates():
    magic = sim.Game("DECKRULE", "b_magic", 8)
    magic.inject("inject_cons 1 0 0")  # Mercury occupies the Crystal Ball's third slot.
    magic.step_observed("use 2 0")
    m = Board(magic.state_json())
    use = (idx("USE_CONS_0"), ())
    assert use in m.arms(GO)
    assert obs_keys(m.obs, "consumables") == ["c_fool", "c_fool"]
    m.step(use)
    assert obs_keys(m.obs, "consumables") == ["c_fool", "c_mercury"]

    ghost = sim.Game("DECKRULE", "b_ghost", 8)
    assert json.loads(ghost.state_json())["spectral_rate"] == 2
    ghost.inject(f"inject_joker {CENTERS.index('j_joker')} 0 0")
    b = Board(ghost.state_json())
    assert use in b.arms(GO) and obs_keys(b.obs, "consumables") == ["c_hex"]
    b.step(use)
    assert obs_keys(b.obs, "jokers") == ["j_joker"] and group(b.obs, "jokers")[0, 4] == 3


def test_nebula_telescope_forces_most_played_planet_in_actual_pack():
    g = sim.Game("DECKRULE", "b_nebula", 8)
    s = json.loads(g.state_json())
    s["ante"], s["round"] = 2, 3
    s["hands"]["Pair"]["played"] = 2  # Staged prior public hand history.
    s["blind_tags"]["Small"] = "tag_meteor"
    g.load_state(json.dumps(s))
    g.step_observed("skip")
    b = Board(g.state_json())
    assert obs_keys(b.obs, "pack")[0] == "c_mercury"
    pick, skip = (PICK, ()), (idx("SKIP_PACK"), ())
    assert {pick, skip} <= b.arms(skip)
    levels = group(b.obs, "hand_levels")[:, 0].sum()
    b.step(pick)
    assert group(b.obs, "hand_levels")[:, 0].sum() == levels + 1


def test_anaglyph_boss_clear_actually_creates_double_tag():
    g = sim.Game("DECKRULE", "b_anaglyph", 8)
    s = json.loads(g.state_json())
    s["blind_on_deck"], s["blind_choices"]["Boss"] = "Boss", "bl_hook"
    s["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
    g.load_state(json.dumps(s))
    g.step_observed("select")
    s = json.loads(g.state_json())
    s["blind"]["chips"] = 1
    g.load_state(json.dumps(s))
    b = Board(g.state_json())
    play = (PLAY, (0,))
    assert play in b.arms(play)
    assert not group(b.obs, "tags")[:, 0].any()
    b.step(play)
    tags = {INV["tag"][int(row[0])] for row in group(b.obs, "tags") if row[0]}
    assert "tag_double" in tags


def chip_value(rank):
    return 11 if rank == 14 else min(rank, 10)


def test_clean_plasma_and_checkered_scoring_candidates():
    # Physical scoring formula is independently checked in the Rust
    # plasma_flint_and_arm_order_of_score_transforms test; here use a fresh
    # clean actor-native candidate on each deck with no hidden score inference.
    _, core, active, buf, packet = fresh("b_plasma", select=True)
    hand = group(buf[0][0], "hand")
    base = (PLAY, (0,))
    assert base in clean_arms(buf, packet, base)
    high_chips = 5 + chip_value(int(hand[0, 2]))
    plasma = ((high_chips + 1) // 2) ** 2
    assert checked_step(core, active, buf, base)["hand_score"][0] == plasma

    _, core, active, buf, packet = fresh("b_checkered", select=True, seed="PC00017")
    hand = group(buf[0][0], "hand")
    arms = clean_arms(buf, packet, base)
    flushes = [p for a, p in arms if a == PLAY and len(p) == 5 and len({hand[i, 3] for i in p}) == 1]
    assert flushes, "known Checkered opening has a public Flush candidate"
    chosen = min(flushes)
    # This recorded opening's same-suit cards are not also a Straight Flush,
    # full house or four/five of a kind. Flush level one is 35 chips, 4 mult.
    ranks = [int(hand[i, 2]) for i in chosen]
    assert len(set(ranks)) >= 3 and not (
        len(set(ranks)) == 5 and (max(ranks) - min(ranks) == 4 or set(ranks) == {14, 2, 3, 4, 5})
    )
    want = (35 + sum(chip_value(rank) for rank in ranks)) * 4
    assert checked_step(core, active, buf, (PLAY, chosen))["hand_score"][0] == want


# One-step native diagnostics only. Board stages history loss explicitly.
# Seed headers describe origins, not replayable scripts or qualified roots.

def contrast(b, left, right):
    before = b.base[0][0]
    context = exact.public_contexts(b.core, [0])[0]
    assert {left, right} <= b.arms(left)
    steps = []
    for arm in (left, right):
        b.reset()  # same StartPool entry and reset seed, checks all five buffers
        np.testing.assert_array_equal(b.core.actor_zone_counts([0]), b.counts)
        np.testing.assert_array_equal(exact.public_contexts(b.core, [0])[0], context)
        assert not b.step(arm)["terminated"][0]
        steps.append(b.obs.copy())
    return before, *steps


def test_green_play_vs_discard_and_no_trigger_contrast():
    b = small("j_green_joker")
    old, play, discard = contrast(b, (PLAY, (0,)), (DISCARD, (0,)))
    assert [group(o, "jokers")[0, 14] for o in (old, play, discard)] == [0, 1, 0]
    b.reset()
    # Both legal plays grow Green. Neither arm preserves its starting Mult.
    _, x, y = contrast(b, (PLAY, (0,)), (PLAY, (1,)))
    assert group(x, "jokers")[0, 14] == group(y, "jokers")[0, 14] == 1


def test_burnt_first_discard():
    old, x, y = contrast(small("j_burnt"), (DISCARD, (0,)), (PLAY, (0,)))
    assert [tuple(group(o, "hand_levels")[11, :3]) for o in (old, x, y)] == [(1, 5, 1), (2, 15, 2), (1, 5, 1)]


def test_runner_declared_straight():
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, ["j_runner"])
    g.step_observed("select")
    state = json.loads(g.state_json())
    # Purple has no play effect and distinguishes these staged cards from
    # any matching base cards drawn on refill. A 2–6 straight stays below 300.
    for i, card in enumerate(state["hand"][:5]):
        suit, nominal = (("Hearts", 0.003), ("Diamonds", 0.002))[i % 2]
        card.update(card=f"{suit[0]}_{6 - i}", rank=6 - i, suit=suit, suit_nominal_original=nominal, seal="Purple")
    old, x, y = contrast(Board(json.dumps(state)), (idx("PLAY_STRAIGHT"), (4, 3, 2, 1, 0)), (PLAY, (0,)))
    assert [group(o, "jokers")[0, 18] for o in (old, x, y)] == [0, 15, 0]
    assert group(x, "hand_levels")[7, 3] == 1


@pytest.mark.parametrize(
    "code,item,effect",
    [
        ("0 3", "c_empress", "enhance"),
        ("0 12", "c_hanged_man", "destroy"),
        ("0 13", "c_death", "death"),
        ("2 14", "c_medium", "purple_seal"),
    ],
)
def test_directed_card_events(code, item, effect):
    g = sim.Game("RARERULE", "b_red", 1)
    g.step_observed("select")
    g.inject(f"inject_cons {code} 0")
    b = Board(g.state_json())
    hand = group(b.obs, "hand").copy()
    order = sorted(range(8), key=lambda i: tuple(hand[i, 2:4]))
    i, j = order[0], order[-1]
    picks = ((i, j), (j, i)) if effect == "death" else ((i,), (j,))
    old, x, y = contrast(b, (USE, picks[0]), (USE, picks[1]))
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
    old, x, y = contrast(Board(json.dumps(state)), (PLAY, (0,)), (PLAY, (1,)))
    assert group(old, "hand")[0, 5] == 1 and x[12] == old[12] + 3 == y[12] + 3


@pytest.mark.parametrize(
    "verb",
    [
        "USE_CONS_0",
        "BUY_0",
        "SELL_CONS_0",
    ],
)
def test_shop_vs_preserve(verb):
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
    old, x, y = contrast(Board(json.dumps(state)), (idx(verb), ()), (END, ()))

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
    old, x, y = contrast(Board(json.dumps(state)), (idx("SKIP_BLIND"), ()), (SELECT, ()))
    assert INV["tag"][group(old, "blind_tags")[0, 0]] == "tag_economy"
    assert x[0] and x[26] == 2 and x[33] == 1 and y[1] and y[33] == 0
    assert x[12] == 2 * old[12] == 2 * y[12] > 0


def _plain_board(joker, faces, *, repeated=None):
    """Stage visible cards by moving the actual standard-deck copies, not cloning."""
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, (joker,))
    g.step_observed("select")
    state = json.loads(g.state_json())
    pool = state["hand"] + state["deck"]
    chosen = []
    for face in faces:
        i = next(i for i, c in enumerate(pool) if (c["rank"], c["suit"]) == face)
        chosen.append(pool.pop(i))
    n = len(state["hand"]) - len(chosen)
    state["hand"], state["deck"] = chosen + pool[:n], pool[n:]
    for c in state["hand"]:
        c["facing"] = "front"
    for c in state["deck"]:
        c["facing"] = "back"
    if repeated:
        state["hands"][repeated]["played_this_round"] = 1
        state["hands"][repeated]["played"] = 1
        state["hands_played_round"] = 1
        state["hands_left"] -= 1
    return Board(json.dumps(state))


def _shown_slots(board, faces):
    suits = {name: i + 1 for i, name in enumerate(("Spades", "Hearts", "Clubs", "Diamonds"))}
    rows = group(board.obs, "hand")
    slots = []
    for rank, suit in faces:
        match = [i for i, r in enumerate(rows) if r[0] and not r[7] and (r[2], r[3]) == (rank, suits[suit])]
        assert len(match) == 1, "staged card must be uniquely publicly shown"
        slots.append(match[0])
    return slots


_PAIR = [
    (2, "Spades"),
    (2, "Hearts"),
    (14, "Clubs"),
    (4, "Spades"),
    (6, "Clubs"),
    (8, "Spades"),
    (10, "Clubs"),
    (12, "Spades"),
]


@pytest.mark.parametrize(
    "joker,faces,left,right,repeated",
    [
        ("j_jolly", _PAIR, ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), None),
        ("j_sly", _PAIR, ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), None),
        ("j_duo", _PAIR, ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), None),
        ("j_card_sharp", _PAIR, ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), "Pair"),
        ("j_blackboard", [(2, "Hearts"), (2, "Diamonds"), *_PAIR[2:]], ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), None),
        ("j_seeing_double", [(2, "Clubs"), (2, "Hearts"), *_PAIR[2:]], ("PLAY_PAIR", (0, 1)), ("PLAY", (2,)), None),
        (
            "j_four_fingers",
            [
                (2, "Hearts"),
                (4, "Hearts"),
                (6, "Hearts"),
                (8, "Hearts"),
                (14, "Clubs"),
                (10, "Spades"),
                (11, "Diamonds"),
                (13, "Clubs"),
            ],
            ("PLAY_FLUSH", (0, 1, 2, 3)),
            ("PLAY", (4,)),
            None,
        ),
        (
            "j_shortcut",
            [
                (5, "Hearts"),
                (7, "Spades"),
                (9, "Clubs"),
                (11, "Diamonds"),
                (13, "Hearts"),
                (14, "Clubs"),
                (2, "Diamonds"),
                (3, "Spades"),
            ],
            ("PLAY_STRAIGHT", (0, 1, 2, 3, 4)),
            ("PLAY", (5,)),
            None,
        ),
        ("j_splash", _PAIR, ("PLAY_PAIR", (0, 1, 2)), ("PLAY_PAIR", (0, 1)), None),
    ],
)
def test_plain_conditional_event_actual_score(joker, faces, left, right, repeated):
    b = _plain_board(joker, faces, repeated=repeated)
    slots = _shown_slots(b, faces)
    old, x, y = contrast(
        b, (idx(left[0]), tuple(slots[i] for i in left[1])), (idx(right[0]), tuple(slots[i] for i in right[1]))
    )
    for obs, (name, picks) in ((x, left), (y, right)):
        hand = {"PLAY_PAIR": 10, "PLAY_STRAIGHT": 7, "PLAY_FLUSH": 6, "PLAY": 11}[name]
        ctx = group(obs, "round_ctx")[0]
        np.testing.assert_array_equal(ctx[4:16], np.eye(12)[hand])
        chips, mult = group(old, "hand_levels")[hand, 1:3]
        chips += sum(group(old, "hand")[slots[i], 16] for i in picks)
        if obs is x:
            chips += 50 if joker == "j_sly" else 0
            mult += 8 if joker == "j_jolly" else 0
            mult *= {"j_duo": 2, "j_card_sharp": 3, "j_blackboard": 3, "j_seeing_double": 2}.get(joker, 1)
        np.testing.assert_allclose(ctx[:3], np.log1p([np.floor(chips * mult), chips, mult]), rtol=3e-7)
    assert old[34] + 1 == x[34] == y[34]


@pytest.mark.parametrize("item,dh,dd", [("j_juggler", 1, 0), ("j_merry_andy", -1, 3)])
def test_immediate_capacity_actual_acquisition(item, dh, dd):
    from test_successor_economy import shop

    # Enough cash that the price costs no interest: capacity is the only effect.
    g = shop(dollars=40)
    template = sim.Game("CAPACITY", "b_red", 8)
    inject_jokers(template, (item,))
    offer = json.loads(template.state_json())["jokers"][0]
    offer["added_to_deck"] = False
    state = json.loads(g.state_json())
    replaced = state["shop_jokers"][0]["key"]
    state["shop_jokers"][0] = offer
    state["used_jokers"] = sorted((set(state["used_jokers"]) - {replaced}) | {item})
    old, x, y = contrast(Board(json.dumps(state)), (idx("BUY_0"), ()), (END, ()))
    assert x[20] - old[20] == dh and y[20] == old[20]
    if dd:
        assert x[14] - old[14] == dd and y[14] == old[14]


@pytest.mark.parametrize(
    "item,effect,extra",
    [
        ("j_marble", "deck_addition", ()),
        ("j_certificate", "deck_addition", ()),
        ("j_riff_raff", "joker_generation", ()),
        ("j_cartomancer", "consumable_generation", ()),
        ("j_madness", "joker_destruction", ("j_joker",)),
        ("j_ceremonial", "joker_destruction", ("j_joker",)),
    ],
)
def test_actual_blind_lifecycle(item, effect, extra):
    g = sim.Game("RARERULE", "b_red", 1)
    inject_jokers(g, (item, *extra))
    state = json.loads(g.state_json())
    state["blind_tags"]["Small"] = "tag_investment"  # deferred tag; no immediate deck/Joker/resource effect
    old, x, y = contrast(Board(json.dumps(state)), (SELECT, ()), (idx("SKIP_BLIND"), ()))
    if effect == "deck_addition":
        assert x[29] == old[29] + 1 and y[29] == old[29]
    else:
        zone = "consumables" if effect == "consumable_generation" else "jokers"
        initial, selected, skipped = (np.count_nonzero(group(o, zone)[:, 0]) for o in (old, x, y))
        assert skipped == initial
        assert selected - initial == {"j_riff_raff": 2, "j_cartomancer": 1, "j_madness": -1, "j_ceremonial": -1}[item]
    assert x[1] and x[33] == old[33] and y[33] == old[33] + 1


def test_actual_dna_first_single_card_generation():
    b = _plain_board("j_dna", _PAIR)
    slots = _shown_slots(b, _PAIR)
    old, x, y = contrast(b, (PLAY, (slots[2],)), (idx("PLAY_PAIR"), (slots[0], slots[1])))
    assert x[29] == old[29] + 1 and y[29] == old[29]
