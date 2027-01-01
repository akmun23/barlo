"""Native successor mechanics: bosses, decks, economy, consumables, scoring and events."""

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
    for key in keys:
        g.inject(f"inject_joker {CENTERS.index(key)} 0 0")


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
GO, SKIP_BLIND_ARM = (SELECT, ()), (SKIP, ())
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
    assert {GO, SKIP_BLIND_ARM} <= arms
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


# Actual Gold-stake economy and modifier choices, staged diagnostics only.
#
# All Board roots have raw history incomplete. None qualifies for clean training.
# Use native market/round actions and real effect contrasts rather than item lists.

BUY = idx("BUY_0")
CASH, REROLL = map(idx, ("CASH_OUT", "REROLL"))
END_SHOP_ARM, SINGLE, CASHOUT = (END, ()), (PLAY, (0,)), (CASH, ())
VOUCHERS = [key for key in CENTERS if key.startswith("v_")]


def state(g):
    return json.loads(g.state_json())


def round_game(*, dollars=30, jokers=(), voucher=None, prereq=None, seed="ECONOMY", deck="b_red", boss=None):
    g = sim.Game(seed, deck, 8)
    if boss:
        d = state(g)
        d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 2, "Boss", boss
        d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
        g.load_state(json.dumps(d))
    inject_jokers(g, jokers)
    if prereq is not None:
        g.inject(f"inject_voucher {VOUCHERS.index(prereq)}")
    g.step_observed("select")
    s = state(g)
    s["blind"]["chips"] = 1  # already winning one hand, compare economics
    s["dollars"] = dollars
    if voucher:
        s["voucher"] = voucher
    g.load_state(json.dumps(s))
    return g


def shop(*, dollars=30, jokers=(), voucher=None, prereq=None, seed="ECONOMY", pack=None):
    g = round_game(dollars=dollars, jokers=jokers, voucher=voucher, prereq=prereq, seed=seed)
    g.step_observed("play 1")
    if pack:
        d = state(g)
        d["used_packs"] = [None, pack]
        g.load_state(json.dumps(d))
    g.step_observed("cash_out")
    assert g.phase == "shop"
    s = state(g)
    s["dollars"] = dollars
    g.load_state(json.dumps(s))
    return g


def play_to_cashout(board, sale=None):
    board.reset()
    if sale:
        board.step(sale)
    score = board.step(SINGLE)["hand_score"][0]
    board.step(CASHOUT)
    return score, board.obs[12]


def test_full_capacity_shop_sticker_buy_sell_choices():
    owned = ("j_joker", "j_greedy_joker", "j_lusty_joker", "j_wrathful_joker", "j_gluttenous_joker")
    offers = ("j_jolly", "j_zany", "j_mad", "j_crazy")
    g = shop(jokers=owned)
    inject_jokers(g, offers)
    s = state(g)
    # Both Overstock vouchers have been redeemed: four ordinary market slots.
    # Place actual native Joker templates into those slots, not owned inventory.
    s["used_vouchers"] = sorted(set(s["used_vouchers"]) | {"v_overstock_norm", "v_overstock_plus"})
    s["shop_joker_max"] = 4
    s["jokers"], new = s["jokers"][:5], s["jokers"][5:]
    old_keys = {c["key"] for c in s["shop_jokers"]}
    s["used_jokers"] = sorted((set(s["used_jokers"]) - old_keys) | set(owned + offers))
    s["shop_jokers"] = new
    s["jokers"][0]["ability"]["eternal"] = True
    for c in new:
        c["added_to_deck"] = False
        c["facing"] = "front"
    new[0]["ability"]["eternal"] = True
    new[1]["ability"].update(perishable=True, perish_tally=5)
    new[2]["ability"]["rental"] = True
    new[2].update(cost=1, sell_cost=1)
    new[3].update(
        edition="negative", extra_cost=5, cost=new[3]["base_cost"] + 5, sell_cost=(new[3]["base_cost"] + 5) // 2
    )
    b = Board(json.dumps(s))
    assert b.obs[21] == 5 and keys(b, "jokers") == list(owned)
    np_rows = group(b.obs, "shop")[:4]
    assert tuple(np_rows[:, 11]) == (1, 0, 0, 0)
    assert tuple(np_rows[:, 12]) == (0, 6, 0, 0)
    assert tuple(np_rows[:, 13]) == (0, 0, 1, 0)
    assert np_rows[3, 4] == 4  # Negative edition
    arms = b.arms(END_SHOP_ARM)
    assert (SELL, ()) not in arms
    assert {(BUY + i, ()) for i in range(3)}.isdisjoint(arms)
    assert (BUY + 3, ()) in arms
    assert candidate_evidence(b.obs, (BUY + 3, ()))["item"] == offers[3]
    b.step((BUY + 3, ()))
    assert b.obs[12] == 30 - new[3]["cost"] and b.obs[21] == 6
    assert keys(b, "jokers")[-1] == offers[3]
    assert (SELL + 5, ()) in b.arms(END_SHOP_ARM)
    b.step((SELL + 5, ()))
    assert b.obs[12] == 30 - new[3]["cost"] + new[3]["sell_cost"] and b.obs[21] == 5
    for i, sticker_col in enumerate((11, 12, 13)):
        b.reset()
        b.step((SELL + 4, ()))
        cash = b.obs[12]
        buy = (BUY + i, ())
        assert buy in b.arms(END_SHOP_ARM)
        assert candidate_evidence(b.obs, buy)["item"] == offers[i]
        b.step(buy)
        assert b.obs[12] == cash - new[i]["cost"]
        assert keys(b, "jokers")[-1] == offers[i] and group(b.obs, "jokers")[4, sticker_col] > 0
        assert ((SELL + 4, ()) in b.arms(END_SHOP_ARM)) == (i != 0)


def test_removing_rental_avoids_round_charge_and_perishable_expires():
    g = round_game(jokers=("j_joker", "j_jolly"))
    s = state(g)
    s["jokers"][0]["ability"].update(rental=True, perishable=True, perish_tally=1)
    s["jokers"][0].update(cost=1, sell_cost=1)
    b = Board(json.dumps(s))
    sale = (SELL, ())
    assert {SINGLE, sale} <= b.arms(SINGLE)
    row = group(b.obs, "jokers")[0]
    assert tuple(row[11:14]) == (0, 2, 1)
    keep_score = b.step(SINGLE)["hand_score"][0]
    assert b.obs[2] == 1 and b.obs[12] == 27
    assert tuple(group(b.obs, "jokers")[0, [6, 12, 13]]) == (1, 1, 1)
    assert CASHOUT in b.arms(CASHOUT)
    b.step(CASHOUT)
    b.reset()
    b.step(sale)
    assert b.obs[12] == 31
    sell_score = b.step(SINGLE)["hand_score"][0]
    assert keep_score > sell_score > 0 and b.obs[12] == 31
    assert keys(b, "jokers") == ["j_jolly"]


@pytest.mark.parametrize("cash,bonus", [(4, 1), (24, 1), (25, 0)])
def test_reserve_interest_sale_vs_hold(cash, bonus):
    g = round_game(dollars=cash, jokers=("j_joker", "j_jolly"))
    b = Board(g.state_json())
    sale = (SELL, ())
    assert b.obs[24] == 25 and {sale, SINGLE} <= b.arms(SINGLE)
    b.step(SINGLE)
    assert b.obs[2] == 1
    b.step(CASHOUT)
    held = b.obs[12]
    b.reset()
    b.step(sale)  # $1 sale either crosses $5 threshold or cap blocks extra interest
    b.step(SINGLE)
    b.step(CASHOUT)
    assert b.obs[12] - held == 1 + bonus


def test_credit_card_debt_and_sale_constrain_paid_reroll():
    g = shop(dollars=0, jokers=("j_credit_card", "j_jolly"))
    b = Board(g.state_json())
    assert b.obs[31] == -20 and b.obs[12] == 0 and b.obs[23] == 5
    reroll, sale = (REROLL, ()), (SELL, ())
    assert {reroll, sale} <= b.arms(END_SHOP_ARM)
    b.step(reroll)
    assert b.obs[12] == -5 and b.obs[23] == 6
    proceeds = group(b.obs, "jokers")[0, 10]
    b.step(sale)
    assert b.obs[31] == 0 and b.obs[12] == -5 + proceeds < 0
    assert reroll not in b.arms(END_SHOP_ARM)


def test_free_reroll_and_paid_voucher_discount():
    g = shop(jokers=("j_chaos",), voucher="v_reroll_surplus")
    b = Board(g.state_json())
    reroll, redeem = (REROLL, ()), (REDEEM, ())
    assert b.obs[39] == 1 and b.obs[23] == 0
    assert {reroll, redeem, END_SHOP_ARM} <= b.arms(END_SHOP_ARM)
    assert candidate_evidence(b.obs, redeem)["item"] == "v_reroll_surplus"
    b.step(reroll)
    assert b.obs[12] == 30 and b.obs[23] == 5 and b.obs[39] == 0
    b.step(reroll)
    assert b.obs[12] == 25 and b.obs[23] == 6
    b.reset()
    b.step(redeem)
    assert b.obs[12] == 20 and b.obs[23] == 0
    b.step(reroll)
    assert b.obs[12] == 20 and b.obs[23] == 3 and b.obs[39] == 0
    b.step(reroll)
    assert b.obs[12] == 17 and b.obs[23] == 4


@pytest.mark.parametrize(
    "voucher,prereq,field,before,after",
    [
        ("v_clearance_sale", None, 40, 0, 25),
        ("v_liquidation", "v_clearance_sale", 40, 25, 50),
        ("v_seed_money", None, 24, 25, 50),
        ("v_money_tree", "v_seed_money", 24, 50, 100),
    ],
)
def test_voucher_redeem_or_keep_reserve(voucher, prereq, field, before, after):
    g = shop(voucher=voucher, prereq=prereq)
    s = state(g)
    if prereq:
        assert prereq in s["used_vouchers"]
    b = Board(g.state_json())
    redeem = (REDEEM, ())
    assert b.obs[field] == before and {redeem, END_SHOP_ARM} <= b.arms(END_SHOP_ARM)
    assert candidate_evidence(b.obs, redeem)["item"] == voucher
    price = group(b.obs, "vouchers")[0, 9]
    b.step(redeem)
    assert b.obs[12] == 30 - price and b.obs[field] == after
    assert voucher not in keys(b, "vouchers")
    if field == 40:
        for i, c in enumerate(s["shop_jokers"]):
            extra = c["extra_cost"]
            cost = max(1, int((c["base_cost"] + extra + 0.5) * (100 - after) / 100))
            if c["ability"].get("rental"):
                cost = 1
            if c["ability"].get("couponed"):
                cost = 0
            assert group(b.obs, "shop")[i, 9] == cost
    b.reset()
    b.step(END_SHOP_ARM)
    assert b.obs[12] == 30 and b.obs[field] == before


def test_native_voucher_generation_requires_lower_tier():
    # Clear a legal staged Ante2 boss; native round-end rolls the next
    # ante voucher. Compare matched roots differing only in owned Seed Money.
    def next_shop(seed, prerequisite):
        g = sim.Game(seed, "b_red", 8)
        d = state(g)
        d["ante"], d["blind_on_deck"], d["blind_choices"]["Boss"] = 2, "Boss", "bl_hook"
        d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Upcoming"}
        g.load_state(json.dumps(d))
        if prerequisite:
            g.inject(f"inject_voucher {VOUCHERS.index('v_seed_money')}")
        g.step_observed("select")
        d = state(g)
        d["blind"]["chips"], d["dollars"] = 1, 30
        g.load_state(json.dumps(d))
        g.step_observed("play 1")
        g.step_observed("cash_out")
        return g

    for n in range(48):
        before, after = [next_shop(f"VOUCHER-PREREQ-{n}", owns) for owns in (False, True)]
        base, upgraded = [state(g)["shop_vouchers"][0]["key"] for g in (before, after)]
        assert base != "v_money_tree"
        if upgraded == "v_money_tree":
            b = Board(after.state_json())
            redeem = (REDEEM, ())
            assert b.obs[24] == 50 and redeem in b.arms(END_SHOP_ARM)
            assert candidate_evidence(b.obs, redeem)["item"] == upgraded
            cash = b.obs[12]
            b.step(redeem)
            assert b.obs[24] == 100 and b.obs[12] == cash - 10
            break
    else:
        pytest.fail("no native Money Tree witness in the fixed diagnostic seed panel")


def test_double_tag_then_skip_cash_chain():
    g = sim.Game("DOUBLE-SKIP", "b_red", 8)
    inject_jokers(g, ("j_joker",))
    s = state(g)
    s["ante"], s["dollars"], s["skips"] = 2, 10, 0
    s["blind_tags"]["Small"], s["blind_tags"]["Big"] = "tag_double", "tag_skip"
    b = Board(json.dumps(s))
    select, skip = (SELECT, ()), (SKIP, ())
    assert {select, skip} <= b.arms(skip)
    b.step(skip)
    assert b.obs[12] == 10 and b.obs[33] == 1
    assert group(b.obs, "tags")[0, 0] > 0
    assert {select, skip} <= b.arms(skip)
    b.step(skip)
    assert b.obs[12] == 30 and b.obs[33] == 2  # two Skip Tags at $10 each
    assert not group(b.obs, "tags")[:, 0].any()
    assert skip not in b.arms(select)  # boss cannot be skipped


def test_astronomer_free_planet_and_celestial_pack_then_sale_restore():
    g = shop(dollars=-5, jokers=("j_astronomer", "j_jolly"), pack="p_celestial_normal_1")
    for planet in (1, 2, 0):
        g.inject(f"inject_cons 1 {planet} 0")
    s = state(g)
    offer = s["consumables"].pop()
    assert offer["key"] == "c_mercury" and offer["cost"] == 0
    offer.update(added_to_deck=False, facing="front")
    old = s["shop_jokers"][0]["key"]
    s["shop_jokers"][0] = offer
    s["used_jokers"] = sorted(
        (set(s["used_jokers"]) - {old})
        | {c["key"] for zone in ("jokers", "consumables", "shop_jokers") for c in s[zone]}
    )
    b = Board(json.dumps(s))
    use, open_pack, sale = (idx("BUY_USE_0"), ()), (idx("OPEN_1"), ()), (SELL, ())
    arms = b.arms(END_SHOP_ARM)
    assert {use, open_pack, sale} <= arms and (BUY, ()) not in arms  # full consumable row
    assert b.obs[12] == -5 and group(b.obs, "shop")[0, 9] == group(b.obs, "boosters")[1, 9] == 0
    assert candidate_evidence(b.obs, use)["item"] == "c_mercury"
    assert candidate_evidence(b.obs, open_pack)["item"] == "p_celestial_normal_1"
    level = group(b.obs, "hand_levels")[10, 0]
    b.step(use)
    assert b.obs[12] == -5 and group(b.obs, "hand_levels")[10, 0] == level + 1
    assert keys(b, "consumables") == ["c_venus", "c_earth"]
    b.reset()
    b.step(open_pack)
    assert b.obs[5] == 1 and b.obs[12] == -5
    b.reset()
    b.step(sale)
    assert group(b.obs, "shop")[0, 9] > 0 and group(b.obs, "boosters")[1, 9] > 0
    assert b.obs[12] < 0 and {use, open_pack}.isdisjoint(b.arms(END_SHOP_ARM))


@pytest.mark.parametrize(
    "key,deck,boss,payout",
    [
        ("j_to_the_moon", "b_red", None, 5),
        ("j_to_the_moon", "b_green", None, 0),
        ("j_cloud_9", "b_red", None, 4),
        ("j_rocket", "b_red", "bl_hook", 3),
        ("j_satellite", "b_red", None, 2),
    ],
)
def test_income_hold_or_sell_identical_clear_cashout(key, deck, boss, payout):
    g = round_game(dollars=25, jokers=(key, "j_jolly"), deck=deck, boss=boss)
    if key == "j_satellite":
        for planet in (0, 1):
            g.inject(f"inject_cons 1 {planet} 0")
            g.step_observed("use 0 0")
        assert set(state(g)["planets_used"]) == {"c_mercury", "c_venus"}
    b = Board(g.state_json())
    sale = (SELL, ())
    assert keys(b, "jokers")[0] == key
    proceeds = group(b.obs, "jokers")[0, 10]
    assert {SINGLE, sale} <= b.arms(SINGLE)
    held, sold = play_to_cashout(b), play_to_cashout(b, sale)
    assert held[0] == sold[0] and held[1] - sold[1] == payout - proceeds


@pytest.mark.parametrize("key,growth", [("j_egg", 3), ("j_gift", 1)])
def test_growth_then_sell_vs_early_sale_same_round(key, growth):
    b = Board(round_game(dollars=0, jokers=(key, "j_jolly")).state_json())
    sale = (SELL, ())
    assert {sale, SINGLE} <= b.arms(SINGLE)
    prices = group(b.obs, "jokers")[:2, 10].copy()
    held_score = b.step(SINGLE)["hand_score"][0]
    assert group(b.obs, "jokers")[0, 10] == prices[0] + growth
    assert group(b.obs, "jokers")[1, 10] == prices[1] + (key == "j_gift")
    assert sale in b.arms(CASHOUT)
    b.step(sale)
    b.step(CASHOUT)
    held_cash = b.obs[12]
    b.reset()
    b.step(sale)
    sold_score = b.step(SINGLE)["hand_score"][0]
    b.step(CASHOUT)
    assert held_score == sold_score and held_cash - b.obs[12] == growth


@pytest.mark.parametrize("eternal", [False, True])
def test_combined_rental_and_expiry_or_eternal_lock(eternal):
    g = round_game(jokers=("j_jolly",))
    g.inject(f"inject_joker {CENTERS.index('j_joker')} {0 if eternal else 4} {int(eternal)}")
    s = state(g)
    card = s["jokers"][1]
    card["ability"]["rental"] = True
    card.update(cost=1, sell_cost=1)
    if not eternal:
        card["ability"].update(perishable=True, perish_tally=1)
    b = Board(json.dumps(s))
    sale = (SELL + 1, ())
    assert b.obs[21] == (5 if eternal else 6)
    assert (sale in b.arms(SINGLE)) != eternal
    if eternal:
        b.step(SINGLE)
        assert b.obs[12] == 27 and sale not in b.arms(CASHOUT)
        assert group(b.obs, "jokers")[1, 11] == 1
    else:
        held_score = b.step(SINGLE)["hand_score"][0]
        assert b.obs[12] == 27 and b.obs[21] == 6 and group(b.obs, "jokers")[1, 6] == 1
        b.step(CASHOUT)
        b.reset()
        b.step(sale)
        assert b.obs[21] == 5
        assert held_score > b.step(SINGLE)["hand_score"][0] > 0
        assert b.obs[12] == 31
        b.step(CASHOUT)


def test_diet_cola_sale_creates_double_then_replicates_skip():
    g = sim.Game("COLA-DOUBLE", "b_red", 8)
    inject_jokers(g, ("j_diet_cola", "j_jolly"))
    s = state(g)
    s["ante"], s["dollars"], s["skips"] = 2, 10, 0
    s["blind_tags"]["Small"] = "tag_skip"
    b = Board(json.dumps(s))
    sale, skip = (SELL, ()), (SKIP, ())
    assert {skip, sale} <= b.arms(skip)
    sale_price = group(b.obs, "jokers")[0, 10]
    b.step(skip)
    assert b.obs[12] == 15
    b.reset()
    b.step(sale)
    b.step(skip)
    assert b.obs[12] == 20 + sale_price


def test_campfire_sale_growth_and_boss_reset():
    b = Board(round_game(jokers=("j_campfire", "j_joker", "j_jolly"), boss="bl_hook").state_json())
    sale = (SELL + 1, ())
    assert {sale, SINGLE} <= b.arms(SINGLE)
    assert group(b.obs, "jokers")[0, 15] == 1
    b.step(sale)
    assert group(b.obs, "jokers")[0, 15] == 1.25
    b.step(SINGLE)
    assert b.obs[2] == 1 and group(b.obs, "jokers")[0, 15] == 1


def test_showman_native_duplicate_offer_and_checked_purchase():
    # Fixed bounded market-only setup panel (not game rollouts or training).
    owned = ("j_joker", "j_jolly", "j_zany")
    for seed in range(4):
        g = shop(dollars=300, jokers=("j_ring_master", *owned), prereq="v_overstock_norm", seed=f"SHOWMAN-DUPE-{seed}")
        control = shop(dollars=300, jokers=owned, prereq="v_overstock_norm", seed=f"SHOWMAN-DUPE-{seed}")
        for _ in range(12):
            offered = state(g)["shop_jokers"]
            assert not ({c["key"] for c in state(control)["shop_jokers"]} & set(owned))
            hit = next((i for i, c in enumerate(offered) if c["key"] in owned), None)
            if hit is not None:
                b = Board(g.state_json())
                buy = (BUY + hit, ())
                key = offered[hit]["key"]
                assert buy in b.arms(END_SHOP_ARM) and candidate_evidence(b.obs, buy)["item"] == key
                cash = b.obs[12]
                b.step(buy)
                assert keys(b, "jokers").count(key) == 2 and b.obs[12] == cash - offered[hit]["cost"]
                return
            g.step_observed("reroll")
            control.step_observed("reroll")
    pytest.fail("no native duplicate market witness in bounded fixed setup panel")


# Staged, history-incomplete pack diagnostics only. Never clean corpus roots.
#
# Board uses setup_root, rejects clean packet admission, and computes native
# public inputs for successor_candidate_arms and checked ordered steps.

PHASES = (
    "blind",
    "hand",
    "cashout",
    "shop",
    "tarot_pack",
    "planet_pack",
    "spectral_pack",
    "standard_pack",
    "buffoon_pack",
)
PACK_PASS = (SKIP_PACK, ())
PACK_TAROTS = ("c_justice", "c_chariot", "c_lovers", "c_devil", "c_tower")
ENHANCEMENTS = dict(zip(PACK_TAROTS, ("m_glass", "m_steel", "m_wild", "m_gold", "m_stone"), strict=True))
SEALS = ("c_medium", "c_talisman", "c_trance", "c_deja_vu")


def open_pack(kind, size, *, full=False, held_jokers=0):
    # Recorded Checkered start. Leave the guaranteed first Buffoon to native.
    g = sim.Game("PC00017", "b_checkered", 1)
    g.step_observed("select")
    g.step_observed("play 47")
    state = json.loads(g.state_json())
    key = f"p_{kind}_{size}_1"
    state["used_packs"] = [None, key]
    g.load_state(json.dumps(state))
    if full and kind == "arcana":
        for planet in (0, 1):
            g.inject(f"inject_cons 1 {planet} 0")
    if kind == "buffoon":
        for joker in range(5 if full else held_jokers):  # Joker and the four ordinary suit Jokers
            g.inject(f"inject_joker {joker} 0 0")
    g.step_observed("cash_out")
    shop = json.loads(g.state_json())
    assert shop["shop_booster"][1]["key"] == key
    assert "open 1" in g.legal_codes()
    g.step_observed("open 1")
    state = json.loads(g.state_json())
    assert state["used_packs"][1] == "USED" and state["pack_interrupt"] == "SHOP"
    cards = state["pack_cards"]
    assert state["pack_size"] == len(cards)
    assert all(c["facing"] == "front" for c in cards)
    if kind in ("arcana", "spectral"):
        # Stage distinct ordinary same-set, same-price consumables. Keep
        # native card IDs, hand draw and the duplicate-exclusion pool intact.
        tarot = kind == "arcana"
        pool = PACK_TAROTS + ("c_hermit", "c_temperance") if tarot else SEALS
        if full:
            pool = ("c_emperor", "c_high_priestess") + pool
        used = set(state["used_jokers"]) - {c["key"] for c in cards}
        offers = [k for k in pool if k not in used][: len(cards)]
        for c, item in zip(cards, offers, strict=True):
            assert c["ability"]["set"] == ("Tarot" if tarot else "Spectral")
            assert c["base_cost"] == (3 if tarot else 4)
            c["key"] = item
        state["used_jokers"] = sorted(used.union(offers))
        g.load_state(json.dumps(state))
    return g


def choices(g, remaining, count):
    b = Board(g.state_json())
    assert b.obs[30] == remaining and b.counts[0, 6] == count
    cards = json.loads(g.state_json())["pack_cards"]
    assert len(cards) == count
    codes = g.legal_codes()
    assert "skip_pack" in codes
    expected = {PACK_PASS}
    for code in codes:
        if code.startswith("pick "):
            _, slot, bits = code.split()
            targets = tuple(i for i in range(exact.WIDTH) if int(bits) >> i & 1)
            slot = int(slot)
            expected.add((PICK + slot, targets))
            if cards[slot]["key"] == "c_death":
                expected.add((PICK + slot, targets[::-1]))
    arms = sorted(arm for arm in b.arms(PACK_PASS) if PICK <= arm[0] <= SKIP_PACK)

    def signature(arm):
        a, picks = arm
        # The native low-level action uses a mask. Ordered Death represents
        # its direction explicitly; other effects have one unordered set.
        return a, picks if a != SKIP_PACK and cards[a - PICK]["key"] == "c_death" else tuple(sorted(picks))

    represented = {signature(arm) for arm in arms}
    assert represented == expected
    assert set(np.flatnonzero(b.buf[2][0, PICK : SKIP_PACK + 1]) + PICK) == {a for a, _ in arms}
    for arm in arms:
        if arm != PACK_PASS:
            assert candidate_evidence(b.obs, arm)["item"] == cards[arm[0] - PICK]["key"]
    # Validate every ordered pointer and STOP, including unstepped alternatives.
    verified = sorted(expected | set(arms))
    n = len(verified)
    assert (
        exact.decision_disposition(
            *(np.repeat(x, n, axis=0) for x in (*b.buf[2:], b.counts)),
            np.array([a for a, _ in verified], np.int32),
            np.stack([exact.pad_macro(*arm) for arm in verified]),
        )
        == ["action-choice"] * n
    )
    return b, arms


@pytest.mark.parametrize(
    "kind,base",
    [
        ("arcana", 3),
        ("celestial", 3),
        ("standard", 3),
        ("buffoon", 2),
        ("spectral", 2),
    ],
)
@pytest.mark.parametrize("size,extra,initial", [("normal", 0, 1), ("jumbo", 2, 1), ("mega", 2, 2)])
def test_pack_matrix(kind, base, size, extra, initial):
    g = open_pack(kind, size)
    phase = {"arcana": "tarot", "celestial": "planet"}.get(kind, kind) + "_pack"
    total = base + extra
    continued = None
    for remaining in range(initial, 0, -1):
        count = total - initial + remaining
        b, arms = choices(g, remaining, count)
        assert b.obs[PHASES.index(phase)] == 1
        assert {a for a, _ in arms} == {*range(PICK, PICK + count), SKIP_PACK}
        before = b.obs.copy()
        if continued is not None:
            for zone in ("pack", "hand", "jokers", "hand_levels"):
                np.testing.assert_array_equal(group(before, zone), group(continued, zone))
        for a in range(PICK, PICK + count):
            item = INV["center"][group(before, "pack")[a - PICK, 1]]
            targets = [(i,) for i in range(8)] if item in PACK_TAROTS + SEALS else [()]
            assert [p for action, p in arms if action == a] == targets

        # Step skip and one representative per slot, plus a contrasting target.
        # Replay the first checked pick last so both native paths can be compared.
        for arm in reversed(arms):
            a, p = arm
            if p and p != (0,) and arm != (PICK, (1,)):
                continue
            b.reset()
            b.step(arm)
            more = a != SKIP_PACK and remaining == 2
            expected_phase = phase
            if not more:
                # The native pack returns to SHOP. A checked BalEnv step then
                # auto-advances the sole legal END_SHOP if nothing is affordable.
                direct = g.clone()
                code = "skip_pack" if a == SKIP_PACK else f"pick {a - PICK} {sum(1 << i for i in p)}"
                direct.step_observed(code)
                assert direct.phase == "shop"
                expected_phase = "shop"
                if direct.legal_codes() == ["end_shop"]:
                    direct.step_observed("end_shop")
                    assert json.loads(direct.state_json())["state"] == "BLIND_SELECT"
                    expected_phase = "blind"
            assert b.obs[PHASES.index(expected_phase)] == 1
            assert b.core.actor_zone_counts([0])[0][6] == (count - 1 if more else 0)
            if more:
                assert b.obs[30] == 1
                offers = group(before, "pack")[:count, :6]
                np.testing.assert_array_equal(
                    group(b.obs, "pack")[: count - 1, :6], np.delete(offers, a - PICK, axis=0)
                )
                if a == PICK and p:
                    hand = group(b.obs, "hand")
                    changed = np.flatnonzero(np.any(hand[:, :6] != group(before, "hand")[:, :6], axis=1))
                    assert changed.tolist() == list(p)
                    if kind == "arcana":
                        first = INV["center"][offers[0, 1]]
                        assert INV["center"][hand[p[0], 1]] == ENHANCEMENTS[first]
                    else:
                        assert hand[p[0], 5] == 4  # Purple
            if kind == "standard":
                assert b.obs[29] == before[29] + (a != SKIP_PACK)
            if kind == "buffoon" and a != SKIP_PACK:
                assert group(b.obs, "jokers")[initial - remaining, 1] == group(before, "pack")[a - PICK, 1]
            if kind == "celestial":
                levels = group(b.obs, "hand_levels")[:, 0] - group(before, "hand_levels")[:, 0]
                black_hole = a != SKIP_PACK and candidate_evidence(before, arm)["item"] == "c_black_hole"
                assert levels.sum() == (len(levels) if black_hole else int(a != SKIP_PACK))
        if remaining == 2:
            # Continue a real pick, never synthesize the second decision.
            action, targets = arms[0]
            g.step_observed(f"pick {action - PICK} {sum(1 << i for i in targets)}")
            continued = b.obs.copy()


def test_full_consumables_block_pack_generators_only():
    g = open_pack("arcana", "normal", full=True)
    b, arms = choices(g, 1, 3)
    assert b.counts[0, 2] == b.obs[22] == 2
    blocked = {
        PICK + i
        for i, row in enumerate(group(b.obs, "pack")[:3])
        if INV["center"][row[1]] in ("c_emperor", "c_high_priestess")
    }
    assert blocked and {a for a, _ in arms} == {SKIP_PACK, PICK, PICK + 1, PICK + 2} - blocked
    b.step(PACK_PASS)
    assert b.obs[PHASES.index("shop")] == 1


def test_full_jokers_block_nonnegative_buffoon_offers():
    b, arms = choices(open_pack("buffoon", "normal", full=True), 1, 2)
    assert b.counts[0, 1] == b.obs[21] == 5
    negatives = {PICK + i for i, row in enumerate(group(b.obs, "pack")[:2]) if row[4] == 4}
    assert len(negatives) < 2 and {a for a, _ in arms} == {SKIP_PACK} | negatives
    b.step(PACK_PASS)
    assert b.obs[PHASES.index("shop")] == 1


def test_staged_negative_buffoon_offer_is_allowed_at_full_capacity():
    g = open_pack("buffoon", "normal", full=True)
    state = json.loads(g.state_json())
    offer = state["pack_cards"][0]
    assert all(c["edition"] is None for c in state["pack_cards"])
    # Explicitly stage one visible Negative offer using the real simulator's
    # native edition/pricing template; do not claim a naturally rolled edition.
    keys = [c[0] for c in sim.centers()]
    donor = sim.Game("NEGATIVE", "b_red", 1)
    donor.inject(f"inject_joker {keys.index(offer['key'])} 4 0")
    native = json.loads(donor.state_json())["jokers"][0]
    for field in ("edition", "base_cost", "extra_cost", "cost", "sell_cost"):
        offer[field] = native[field]
    assert offer["edition"] == "negative"
    g.load_state(json.dumps(state))
    b, arms = choices(g, 1, 2)
    assert b.counts[0, 1] == b.obs[21] == 5
    assert arms == [(PICK, ()), PACK_PASS]
    b.step((PICK, ()))
    assert b.core.actor_zone_counts([0])[0][1] == b.obs[21] == 6
    assert group(b.obs, "jokers")[5, 4] == 4
    assert INV["center"][group(b.obs, "jokers")[5, 1]] == offer["key"]


def test_mega_buffoon_capacity_rechecks_second_pick_after_sale():
    g = open_pack("buffoon", "mega", held_jokers=4)
    state = json.loads(g.state_json())
    assert all(c["edition"] is None for c in state["pack_cards"])
    first, arms = choices(g, 2, 4)
    assert first.counts[0, 1] == 4 and first.obs[21] == 5
    assert (PICK, ()) in arms
    first.step((PICK, ()))
    g.step_observed("pick 0 0")
    second, arms = choices(g, 1, 3)
    assert second.counts[0, 1] == second.obs[21] == 5 and arms == [PACK_PASS]
    np.testing.assert_array_equal(group(first.obs, "jokers"), group(second.obs, "jokers"))
    sell = (idx("SELL_JOKER_0"), ())
    assert sell in second.arms(PACK_PASS) and "sell_joker 0" in g.legal_codes()
    second.step(sell)
    g.step_observed("sell_joker 0")
    freed, arms = choices(g, 1, 3)
    assert freed.counts[0, 1] == 4
    assert {a for a, _ in arms} == {*range(PICK, PICK + 3), SKIP_PACK}
    np.testing.assert_array_equal(group(second.obs, "pack"), group(freed.obs, "pack"))
    freed.step((PICK, ()))
    assert freed.core.actor_zone_counts([0])[0][1] == 5
    assert freed.core.actor_zone_counts([0])[0][6] == 0


@pytest.mark.parametrize("name,code", [("USE_CONS_0", "use 0 0"), ("SELL_CONS_0", "sell_consumable 0")])
def test_mega_arcana_capacity_rechecks_second_pick_after_consumable_action(name, code):
    g = open_pack("arcana", "mega", full=True)
    first, arms = choices(g, 2, 5)
    assert first.counts[0, 2] == 2 and (PICK + 2, (0,)) in arms
    first.step((PICK + 2, (0,)))  # Justice, not either blocked generator.
    g.step_observed("pick 2 1")
    second, arms = choices(g, 1, 4)
    assert second.counts[0, 2] == 2
    assert {a for a, _ in arms} == {PICK + 2, PICK + 3, SKIP_PACK}
    np.testing.assert_array_equal(group(first.obs, "hand"), group(second.obs, "hand"))
    arm = (idx(name), ())
    assert arm in second.arms(PACK_PASS) and code in g.legal_codes()
    levels = group(second.obs, "hand_levels").copy()
    money = second.obs[12]
    second.step(arm)
    g.step_observed(code)
    freed, arms = choices(g, 1, 4)
    assert freed.counts[0, 2] == 1
    assert {a for a, _ in arms} == {*range(PICK, PICK + 4), SKIP_PACK}
    np.testing.assert_array_equal(group(second.obs, "pack"), group(freed.obs, "pack"))
    if name.startswith("USE"):
        assert group(freed.obs, "hand_levels")[:, 0].sum() == levels[:, 0].sum() + 1
    else:
        assert freed.obs[12] > money
    freed.step((PICK, ()))  # Emperor spends the newly freed slot.
    assert freed.core.actor_zone_counts([0])[0][2] == 2
    assert freed.core.actor_zone_counts([0])[0][6] == 0


@pytest.mark.parametrize(
    "kind,tag,total,initial",
    [
        ("arcana", "charm", 5, 2),
        ("celestial", "meteor", 5, 2),
        ("standard", "standard", 5, 2),
        ("buffoon", "buffoon", 4, 2),
        ("spectral", "ethereal", 2, 1),
    ],
)
def test_staged_ante2_auto_tag_pack_native_continuation(kind, tag, total, initial):
    # At Ante2 every tag in this matrix is legally available. The visible tag
    # is staged, but generation, opening, picks and interruption are native.
    g = sim.Game("TAGPACK", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["round"] = 3  # three completed earlier blinds; no claim of clean history
    state["blind_tags"]["Small"] = "tag_" + tag
    g.load_state(json.dumps(state))
    before = Board(g.state_json())
    skip_blind = (idx("SKIP_BLIND"), ())
    assert skip_blind in before.arms(skip_blind) and "skip" in g.legal_codes()
    before.step(skip_blind)
    g.step_observed("skip")
    state = json.loads(g.state_json())
    assert state["pack_interrupt"] == "BLIND_SELECT"
    assert state["pack_size"] == total and state["pack_choices"] == initial
    phase = {"arcana": "tarot", "celestial": "planet"}.get(kind, kind) + "_pack"
    b, arms = choices(g, initial, total)
    assert before.obs[PHASES.index(phase)] == 1
    if kind == "arcana":
        # Actual ante-2 Charm offers: these were previously truncated to
        # 12/16 heuristic nominations despite 36/92 legal distinct subsets.
        counts = {card["key"]: sum(a == PICK + i for a, _ in arms) for i, card in enumerate(state["pack_cards"])}
        assert counts["c_hanged_man"] == 36 and counts["c_moon"] == 92
    np.testing.assert_array_equal(group(before.obs, "pack"), group(b.obs, "pack"))
    # Skip closes the pack into the next blind, not a fictional shop.
    b.step(PACK_PASS)
    direct = g.clone()
    direct.step_observed("skip_pack")
    assert json.loads(direct.state_json())["state"] == "BLIND_SELECT"
    assert b.obs[PHASES.index("blind")] == 1 and b.core.actor_zone_counts([0])[0][6] == 0
    b.reset()
    a, picks = arms[0]
    assert a != SKIP_PACK
    b.step((a, picks))
    g.step_observed(f"pick {a - PICK} {sum(1 << i for i in picks)}")
    if initial == 2:
        carried, arms = choices(g, 1, total - 1)
        np.testing.assert_array_equal(group(b.obs, "pack"), group(carried.obs, "pack"))
        carried.step(PACK_PASS)
        assert carried.obs[PHASES.index("blind")] == 1
        assert carried.core.actor_zone_counts([0])[0][6] == 0
    else:
        assert b.obs[PHASES.index("blind")] == 1 and b.core.actor_zone_counts([0])[0][6] == 0


# Actual native Celestial pick/skip nomination; no model, labels or outcomes bank.
#
# Five recorded legal fresh starts cover all nine ordinary Planets and a naturally
# offered Black Hole. Three staged, history-incomplete Ante2 Meteor fixtures
# cover the legitimately unlocked secret-hand Planets. The latter must never
# qualify as clean training roots.

# Exact legal action scripts (hand positions in StartPool's replay syntax).
SCRIPTS = (
    "seed PC00004 deck b_checkered stake 1\nselect\nplay 2 3 5 6\nplay 0 2 3 4 6\ncash_out\nopen 1\n",
    "seed PC00006 deck b_checkered stake 1\nselect\nplay 1 2 4 5 7\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00008 deck b_checkered stake 1\nselect\nplay 0 1 5 6 7\nplay 0 1 2 3 7\ncash_out\nopen 1\n",
    "seed PC00017 deck b_checkered stake 1\nselect\nplay 0 1 2 3 5\ncash_out\nopen 1\n",
    "seed PC00028 deck b_checkered stake 1\nselect\nplay 0 1 2 3 4\nplay 0 3 5 6 7\ncash_out\nopen 1\n",
)
NORMAL = frozenset(
    "c_mercury c_venus c_earth c_mars c_jupiter c_saturn c_uranus c_neptune c_pluto c_black_hole".split()
)
SECRET = (
    ("c_planet_x", "Five of a Kind"),
    ("c_ceres", "Flush House"),
    ("c_eris", "Flush Five"),
)


def qualify_choices(pool, sid, *, clean):
    state = json.loads(pool.state_json(sid))
    offered = [c["key"] for c in state["pack_cards"]]
    core, active, buf = setup_root(pool, sid)
    obs, _, mask, spec, ctx = [b[0].copy() for b in buf]
    zone_counts = core.actor_zone_counts([0])[0]
    root = dict(
        family="planet_pack",
        ante=state["ante"],
        hctx=ctx.tolist(),
        zone_counts=zone_counts,
        action=SKIP_PACK,
        picks=(),
    )
    inputs = exact.Buffers(core, 1)
    if clean:
        assert core.public_history_complete([0]) == [True]
        packet = inputs.rows(active, [0])
        arms = successor_candidate_arms(root, obs, packet.plays[0], packet.values[0], mask, spec, VMAP, packet)
        assert {a for a, _ in arms} == set(np.flatnonzero(mask))
    else:
        # Never pass this staged diagnostic through the clean packet guard.
        assert core.public_history_complete([0]) == [False]
        with pytest.raises(exact.UnsupportedPublicEvidence):
            inputs.rows(active, [0])
        core.computed(active, *inputs.base)
        arms = successor_candidate_arms(root, obs, inputs.base[2][0], inputs.base[3][0], mask, spec, VMAP)
    expected = {(SKIP_PACK, ()), *((PICK + i, ()) for i in range(len(offered)))}
    assert arms[0] == (SKIP_PACK, ())
    assert len(arms) == len(set(arms)) and set(arms) == expected
    for i, key in enumerate(offered):
        assert candidate_evidence(obs, (PICK + i, ()))["item"] == key
    for a, picks in arms:
        core.reset_active(np.ones(1, np.uint64), active, *buf)
        for actual, original in zip((buf[0][0], buf[2][0], buf[3][0], buf[4][0]), (obs, mask, spec, ctx), strict=True):
            np.testing.assert_array_equal(actual, original)
        act = np.array([a], np.int32)
        chosen = exact.pad_macro(a, picks)[None]
        assert exact.decision_disposition(buf[2], buf[3], buf[4], np.asarray([zone_counts]), act, chosen) == [
            "action-choice"
        ]
        info = core.step_active(act, chosen, active, *buf)
        assert successor_terminal_status(info, active) == []
    return set(offered), len(arms)


def test_all_ordinary_planets_and_black_hole_natural_public_candidates():
    pool = sim.StartPool()
    seen = set()
    arms = 0
    for script in SCRIPTS:
        sid = pool.add(script, [len(script.splitlines()) - 1])[0]
        assert sid >= 0
        items, count = qualify_choices(pool, sid, clean=True)
        seen.update(items)
        arms += count
    assert seen == NORMAL
    assert arms == 26


@pytest.mark.parametrize("item, hand", SECRET)
def test_secret_planet_public_candidate_in_staged_ante2_meteor(item, hand):
    # Meteor cannot be offered in Ante1; stage an Ante2 publicly visible
    # tag and an actually possible secret-hand unlock, not a clean episode.
    g = sim.Game("PLANETS", "b_red", 1)
    state = json.loads(g.state_json())
    state["ante"] = 2
    state["hands"][hand]["played"] = 1
    state["hands"][hand]["visible"] = True
    state["blind_tags"]["Small"] = "tag_meteor"
    g.load_state(json.dumps(state))
    assert "skip" in g.legal_codes()
    g.step_observed("skip")
    state = json.loads(g.state_json())
    offered = state["pack_cards"]
    assert state["pack_choices"] == 2 and len(offered) == 5
    i = next((i for i, c in enumerate(offered) if c["key"] == item), None)
    if i is not None:
        offered[0], offered[i] = offered[i], offered[0]
    else:
        offered[0]["key"] = item  # same Planet set/cost, legally unlocked
    pool = sim.StartPool()
    sid = pool.add_state(json.dumps(state), allow_history_loss=True)
    seen, arms = qualify_choices(pool, sid, clean=False)
    assert item in seen and arms == 6


@pytest.mark.parametrize(
    "copy,order,move",
    [
        ("j_blueprint", ("j_blueprint", "j_four_fingers", "j_burglar", "j_joker"), "move_joker 2 1"),
        ("j_brainstorm", ("j_four_fingers", "j_burglar", "j_joker", "j_brainstorm"), "move_joker 1 0"),
    ],
)
def test_copy_burglar_before_blind_and_retarget_after(copy, order, move):
    g = sim.Game("COPYBOSS", "b_red", 8)
    inject_jokers(g, order)
    inactive, active = g.clone(), g.clone()
    active.step_observed(move)
    for x in (inactive, active):
        x.step_observed("select")
    assert state(active)["hands_left"] == state(inactive)["hands_left"] + 3
    assert state(active)["discards_left"] == state(inactive)["discards_left"] == 0
    scoring, keeping = active.clone(), active.clone()
    if copy == "j_blueprint":
        scoring.step_observed("move_joker 0 2")
    else:
        scoring.step_observed("move_joker 2 0")
    assert state(scoring)["hands_left"] == state(keeping)["hands_left"]
    for x in (scoring, keeping):
        x.step_observed("play 1")
    assert state(scoring)["last_hand_score"] > state(keeping)["last_hand_score"]


def test_copy_burnt_only_first_discard_and_incompatible_order():
    g = sim.Game("COPYBURNT", "b_red", 8)
    inject_jokers(g, ("j_blueprint", "j_four_fingers", "j_burnt"))
    g.step_observed("select")
    inactive, active = g.clone(), g.clone()
    active.step_observed("move_joker 2 1")
    for x in (inactive, active):
        x.step_observed("discard 1")
    assert state(active)["hands"]["High Card"]["level"] == state(inactive)["hands"]["High Card"]["level"] + 1
    for x in (inactive, active):
        x.step_observed("discard 1")
    assert state(active)["hands"]["High Card"]["level"] == state(inactive)["hands"]["High Card"]["level"] + 1


# Distinct native Tarot/Spectral effects on explicitly staged public boards.
#
# No seed search, training rows or model. Existing named actual effects:
#   native_event_evidence: Empress, Hanged Man, Death, Medium;
#   deck_candidates: observed Mercury -> Fool, one-Joker Hex;
#   rare_candidates: Soul; planet_candidates: all 12 Planets and Black Hole.
# Pack matrix proves offer/pick/continuation, not each item's effect. This file
# covers the remaining distinct effects and the consequential Fool/Hex context.

PLANETS = (NORMAL - {"c_black_hole"}) | {key for key, _ in SECRET}

# Native injection families/indices, data_gen.rs ALL_TAROTS/ALL_SPECTRALS.
TAROTS = tuple(
    "c_" + x
    for x in "fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune strength hanged_man death temperance devil tower star moon sun judgement world".split()
)
SPECTRALS = tuple(
    "c_" + x
    for x in "familiar grim incantation talisman aura wraith sigil ouija ectoplasm immolate ankh deja_vu hex trance medium cryptid soul black_hole".split()
)
PRIOR = frozenset("c_empress c_hanged_man c_death c_medium c_fool c_hex c_soul c_black_hole".split())
SELL_CONS = idx("SELL_CONS_0")
PLAY_ONE = (PLAY, (0,))
RARITY = {key: rarity for key, _, rarity in sim.centers()}


def inject(g, item):
    k, i = (0, TAROTS.index(item)) if item in TAROTS else (2, SPECTRALS.index(item))
    g.inject(f"inject_cons {k} {i} 0")


def staged(item, jokers=(), cash=None, *, alter=None):
    g = sim.Game("CONSRULE", "b_red", 1)
    inject_jokers(g, jokers)
    g.step_observed("select")
    inject(g, item)
    state = json.loads(g.state_json())
    if cash is not None:
        state["dollars"] = cash
    if alter:
        alter(state)
    b = Board(json.dumps(state))
    assert keys(b, "consumables") == [item]
    return b


def hand(o):
    rows = group(o, "hand")
    return rows[rows[:, 0] != 0].copy()


def public_card(r):
    return tuple(r[[1, 2, 3, 4, 5, 6, 16]])


def consume(b, p=(), *, other=None):
    arm = (USE, p)
    arms = b.arms(PLAY_ONE)
    assert arm in arms and (SELL_CONS, ()) in arms and PLAY_ONE in arms
    if other is not None:
        assert (USE, other) in arms
    b.step(arm)


def check_target(before, after, targets, *, center=None, suit=None, rank=False, seal=None, edition=False):
    assert before.shape == after.shape
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        if i not in targets:
            assert public_card(old) == public_card(new)
            continue
        want = old.copy()
        if center:
            want[1] = next(k for k, v in INV["center"].items() if v == center)
            if center == "m_stone":
                want[2:4] = 0
                want[16] = 50
            elif center == "m_bonus":
                want[16] += 30
        if suit is not None:
            want[3] = suit
        if rank:
            want[2] = 2 if old[2] == 14 else old[2] + 1
            want[16] = 11 if want[2] == 14 else min(10, want[2])
        if seal is not None:
            want[5] = seal
        if edition:
            assert new[4] in (1, 2, 3)
            want[4] = new[4]
        assert public_card(new) == public_card(want)


# These are distinct visible transformations, not different random seeds for
# the same mechanic. Empress and Medium have independent prior named proofs.
TARGETED = (
    ("c_magician", "m_lucky", None, None),
    ("c_heirophant", "m_bonus", None, None),
    ("c_lovers", "m_wild", None, None),
    ("c_chariot", "m_steel", None, None),
    ("c_justice", "m_glass", None, None),
    ("c_devil", "m_gold", None, None),
    ("c_tower", "m_stone", None, None),
    ("c_star", None, 4, None),
    ("c_moon", None, 3, None),
    ("c_sun", None, 2, None),
    ("c_world", None, 1, None),
    ("c_talisman", None, None, 1),
    ("c_deja_vu", None, None, 2),
    ("c_trance", None, None, 3),
)


@pytest.mark.parametrize("item,center,suit,seal", TARGETED)
def test_distinct_target_effect(item, center, suit, seal):
    b = staged(item)
    old = hand(b.obs)
    targets = [i for i, r in enumerate(old) if suit is None or r[3] != suit]
    assert len(targets) >= 2 and all(r[7] == 0 for r in old)
    for i, j in (targets[:2], targets[1::-1]):
        b.reset()
        n = b.obs[29]
        consume(b, (i,), other=(j,))
        assert keys(b, "consumables") == [] and b.obs[29] == n
        check_target(old, hand(b.obs), (i,), center=center, suit=suit, seal=seal)


def test_strength_ace_wrap_and_ordinary_rank():
    def alter(s):
        for i, rank, letter in ((0, 14, "A"), (1, 9, "9")):
            s["hand"][i].update(card=f"H_{letter}", rank=rank, suit="Hearts", suit_nominal_original=0.003)

    b = staged("c_strength", alter=alter)
    old = hand(b.obs)
    consume(b, (0, 1), other=(1,))
    check_target(old, hand(b.obs), (0, 1), rank=True)
    assert tuple(hand(b.obs)[:2, 2]) == (2, 10)


def test_aura_actual_editionless_target_support():
    def alter(s):
        s["hand"][2]["edition"] = "foil"

    b = staged("c_aura", alter=alter)
    old = hand(b.obs)
    assert old[2, 4] == 1
    arms = b.arms(PLAY_ONE)
    assert (USE, (0,)) in arms and (USE, (1,)) in arms and (USE, (2,)) not in arms
    consume(b, (0,), other=(1,))
    check_target(old, hand(b.obs), (0,), edition=True)


@pytest.mark.parametrize("item,cash,jokers", [("c_hermit", 25, ()), ("c_temperance", 4, ("j_joker", "j_jolly"))])
def test_cash_effect(item, cash, jokers):
    b = staged(item, jokers, cash)
    gain = min(20, cash) if item == "c_hermit" else min(50, group(b.obs, "jokers")[:, 10].sum())
    assert gain > 0
    consume(b)
    assert b.obs[12] == cash + gain and keys(b, "consumables") == [] and keys(b, "jokers") == list(jokers)


@pytest.mark.parametrize(
    "item,allowed",
    [
        ("c_emperor", frozenset(TAROTS)),
        ("c_high_priestess", frozenset(PLANETS)),
        ("c_judgement", frozenset(k for k, r in RARITY.items() if 1 <= r <= 3)),
    ],
)
def test_generation_type_and_capacity(item, allowed):
    b = staged(item)
    consume(b)
    zone = "jokers" if item == "c_judgement" else "consumables"
    generated = keys(b, zone)
    assert len(generated) == (1 if zone == "jokers" else 2) and set(generated) <= allowed
    assert item not in generated


def test_fool_actual_seen_tarot_planet_not_intervening_spectral():
    # Genuine prior public actions witnessed in this diagnostic, not invented
    # historical values. Raw Board still cannot qualify clean provenance.
    g = sim.Game("CONSRULE", "b_magic", 1)
    g.step_observed("select")
    g.inject("inject_cons 1 0 0")  # actual Mercury
    g.step_observed("use 2 0")
    inject(g, "c_talisman")
    g.step_observed("use 2 1")
    b = Board(g.state_json())
    assert keys(b, "consumables") == ["c_fool", "c_fool"] and hand(b.obs)[0, 5] == 1
    assert (USE, ()) in b.arms(PLAY_ONE)
    # Native computed public compact identity (Planet=31+enum; Mercury0).
    # This explicit staged history witnesses the public prior; arbitrary raw
    # dumps remain untrusted for clean admission even if this scalar is set.
    assert b.inputs.base[0][0, 32] == 31
    consume(b)
    assert keys(b, "consumables") == ["c_fool", "c_mercury"]
    assert (USE, ()) not in b.arms(PLAY_ONE)  # Cannot copy The Fool itself.
    assert b.inputs.base[0][0, 32] == 1


@pytest.mark.parametrize("oops", [0, 2])
def test_wheel_public_chance_support(oops):
    # Same fixed seed; two Oops! All 6s multiply the normal probability to 4.
    # The ordinary case may hit or miss. Do not select seeds or estimate odds.
    jokers = ("j_joker",) + ("j_oops",) * oops
    b = staged("c_wheel_of_fortune", jokers)
    assert b.obs[36] == 2**oops
    consume(b)
    after = group(b.obs, "jokers")[: len(jokers), 4]
    assert keys(b, "jokers") == list(jokers) and keys(b, "consumables") == []
    assert all(v in (0, 1, 2, 3) for v in after) and np.count_nonzero(after) <= 1
    if oops:
        assert np.count_nonzero(after) == 1


@pytest.mark.parametrize("item", ["c_ankh", "c_hex", "c_ectoplasm", "c_wraith"])
def test_joker_risk_distinct_effects(item):
    old = ("j_joker", "j_jolly") if item != "c_wraith" else ()
    b = staged(item, old, 14)
    limit, hand_limit = b.obs[[21, 20]]
    consume(b)
    after = keys(b, "jokers")
    editions = group(b.obs, "jokers")[: len(after), 4]
    assert keys(b, "consumables") == []
    if item == "c_ankh":
        assert len(after) == 2 and after[0] == after[1] and after[0] in old and not editions.any()
    elif item == "c_hex":
        assert len(after) == 1 and after[0] in old and tuple(editions) == (3,)
    elif item == "c_ectoplasm":
        assert (
            after == list(old) and sorted(editions) == [0, 4] and b.obs[21] == limit + 1 and b.obs[20] == hand_limit - 1
        )
    else:
        assert len(after) == 1 and RARITY[after[0]] == 3 and b.obs[12] == 0


@pytest.mark.parametrize(
    "item,added,ranks", [("c_familiar", 3, {11, 12, 13}), ("c_grim", 2, {14}), ("c_incantation", 4, set(range(2, 11)))]
)
def test_destroy_one_create_enhanced_cards(item, added, ranks):
    b = staged(item)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b)
    new = hand(b.obs)
    assert len(new) == len(old) - 1 + added and b.obs[29] == count - 1 + added
    survivors, created = new[:-added], new[-added:]
    assert not (Counter(map(public_card, survivors)) - Counter(map(public_card, old)))
    assert len(survivors) == len(old) - 1 and {r[2] for r in created} <= ranks
    assert all(INV["center"].get(r[1], "").startswith("m_") and INV["center"][r[1]] != "m_stone" for r in created)


@pytest.mark.parametrize("item,col", [("c_sigil", 3), ("c_ouija", 2)])
def test_whole_hand_concentration(item, col):
    b = staged(item)
    old = hand(b.obs)
    count, limit = b.obs[[29, 20]]
    consume(b)
    new = hand(b.obs)
    assert (
        len(new) == len(old)
        and len(set(new[:, col])) == 1
        and new[0, col] in (range(1, 5) if col == 3 else range(2, 15))
    )
    assert np.array_equal(new[:, 5 - col], old[:, 5 - col]) and b.obs[29] == count
    assert b.obs[20] == limit - int(item == "c_ouija")


def test_immolate_destroy_five_cash_and_cryptid_physical_copies():
    b = staged("c_immolate", cash=4)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b)
    new = hand(b.obs)
    assert len(new) == len(old) - 5 and b.obs[29] == count - 5 and b.obs[12] == 24
    assert not (Counter(map(public_card, new)) - Counter(map(public_card, old)))

    def alter(s):
        r = s["hand"][0]
        r.update(edition="foil", seal="Red", perma_bonus=7)
        r["ability"]["perma_bonus"] = 7

    b = staged("c_cryptid", alter=alter)
    old = hand(b.obs)
    count = b.obs[29]
    consume(b, (0,), other=(1,))
    new = hand(b.obs)
    assert b.obs[29] == count + 2 and len(new) == len(old) + 2
    assert Counter(map(public_card, new)) - Counter(map(public_card, old)) == Counter({public_card(old[0]): 2})


def test_consumable_inventory_no_unreviewed_native_items():
    # Distinct effects listed in this file plus the linked prior actual proofs.
    native = {key for key, _, _ in sim.centers() if key.startswith("c_")} - {"c_base"}
    assert native == set(TAROTS) | set(SPECTRALS) | set(PLANETS)
    covered = (
        PRIOR
        | {x[0] for x in TARGETED}
        | set(
            "c_strength c_aura c_hermit c_temperance c_emperor c_high_priestess c_judgement c_wheel_of_fortune c_ankh c_ectoplasm c_wraith c_familiar c_grim c_incantation c_sigil c_ouija c_immolate c_cryptid".split()
        )
    )
    assert covered == set(TAROTS) | set(SPECTRALS)


# Distinct Joker effects not covered by prior named actual diagnostics.
#
# No model, seed search or training roots. Existing native independent_rule_arithmetic
# covers flat/XMult order, Photograph/Chad/Red Seal, copy chain/cycle, Baron/Mime.
# Native event/economy/rare/boss suites cover conditional hands, lifecycle, scaling,
# stickers, cash, rare effects, hidden visibility. This file closes selected distinct
# high-impact *physical effect* gaps, not 150 independent optimal-policy claims.

REORDER = idx("REORDER_JOKERS")
SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")
PAIR = (
    (2, "Spades"),
    (2, "Hearts"),
    (14, "Clubs"),
    (4, "Spades"),
    (6, "Clubs"),
    (8, "Spades"),
    (10, "Clubs"),
    (12, "Spades"),
)
FACE = ((2, "Spades"), (12, "Hearts"), *PAIR[2:7], (13, "Spades"))


def joker_state(jokers=(), *, item=None):
    g = sim.Game("JOKERRULE", "b_red", 1)
    inject_jokers(g, jokers)
    g.step_observed("select")
    if item:
        inject(g, item)
    return json.loads(g.state_json())


def arrange(s, faces):
    """Move actual distinct standard-deck cards; no new copies or hidden IDs."""
    pool = s["hand"] + s["deck"]
    chosen = []
    for face in faces:
        i = next(i for i, c in enumerate(pool) if (c["rank"], c["suit"]) == face)
        chosen.append(pool.pop(i))
    n = len(s["hand"]) - len(chosen)
    assert n >= 0
    s["hand"], s["deck"] = chosen + pool[:n], pool[n:]
    for c in s["hand"]:
        c["facing"] = "front"
    for c in s["deck"]:
        c["facing"] = "back"


def staged_jokers(jokers, faces=FACE, *, clear=False, item=None, ability=None, alter=None):
    s = joker_state(jokers, item=item)
    arrange(s, faces)
    s["blind"]["chips"] = 1 if clear else 100_000
    if ability:
        s["jokers"][0]["ability"].update(ability)
    if alter:
        alter(s)
    b = Board(json.dumps(s))
    assert tuple(map(tuple, hand(b.obs)[: len(faces), 2:4])) == tuple((r, SUITS.index(suit) + 1) for r, suit in faces)
    return b


def pair(b, first, second):
    arms = b.arms(first)
    assert {first, second} <= arms
    out = []
    for arm in (first, second):
        b.reset()
        info = b.step(arm)
        out.append((b.obs.copy(), info["hand_score"][0]))
    return out


def owned_public_card(obs, face):
    # After an actual winning hand, the whole deck is visible again.
    rows = np.concatenate((hand(obs), group(obs, "deck")[group(obs, "deck")[:, 0] != 0]))
    assert len(rows) == obs[29]
    r, s = face
    matches = rows[(rows[:, 2] == r) & (rows[:, 3] == SUITS.index(s) + 1)]
    assert len(matches) == 1
    return matches[0]


def test_hiker_persists_on_actual_scored_physical_card_only():
    b = staged_jokers(("j_hiker",), clear=True)
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    for (out, _), selected in ((x, 0), (y, 1)):
        for i, face in enumerate(FACE[:2]):
            c = owned_public_card(out, face)
            assert c[16] == min(10, face[0]) + 5 * (i == selected)


def test_midas_vampire_actual_order_transform_and_scaling():
    b = staged_jokers(("j_midas_mask", "j_vampire"), clear=True)
    orders = ((REORDER, (0, 1)), (REORDER, (1, 0)))
    assert set(orders) <= b.arms(orders[0])
    for order, enh, growth in zip(orders, ("c_base", "m_gold"), (1.1, 1.0), strict=True):
        b.reset()
        b.step(order)
        play = (PLAY, (1,))
        assert play in b.arms(play)
        b.step(play)
        assert INV["center"][owned_public_card(b.obs, FACE[1])[1]] == enh
        j = keys(b, "jokers").index("j_vampire")
        assert group(b.obs, "jokers")[j, 15] == pytest.approx(growth)


def test_pareidolia_public_faces_and_midas_number_cards():
    for jokers, face in ((("j_midas_mask",), False), (("j_midas_mask", "j_pareidolia"), True)):
        b = staged_jokers(jokers, clear=True)
        assert hand(b.obs)[0, 24] == face
        x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
        assert INV["center"][owned_public_card(x[0], FACE[0])[1]] == ("m_gold" if face else "c_base")
        assert INV["center"][owned_public_card(y[0], FACE[1])[1]] == "m_gold"


def test_smeared_public_mixed_suit_flush():
    faces = ((2, "Hearts"), (4, "Diamonds"), (6, "Hearts"), (8, "Diamonds"), (10, "Hearts"), *FACE[5:])
    # Keep eight unique cards (the supplied last three are black).
    p = tuple(range(5))
    flush = (idx("PLAY_FLUSH"), p)
    for jokers, expected in (((), 15), (("j_smeared",), 260)):
        b = staged_jokers(jokers, faces)
        play = (PLAY, p)
        arms = b.arms(play)
        assert (flush in arms) == bool(jokers)
        if jokers:
            assert tuple(hand(b.obs)[0, 25:29]) == (0, 1, 0, 1)
        assert b.step(play)["hand_score"][0] == expected


@pytest.mark.parametrize("joker,first,second", [("j_hack", 9, 15), ("j_sock_and_buskin", 7, 25), ("j_selzer", 9, 25)])
def test_retrigger_scored_card_conditions(joker, first, second):
    # HC base5, Two+2 vs Queen+10; eligible hands receive one retrigger.
    b = staged_jokers((joker,))
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert (x[1], y[1]) == (first, second)
    if joker == "j_selzer":
        assert group(x[0], "jokers")[0, 17] == 9 == group(y[0], "jokers")[0, 17]
        b = staged_jokers((joker,), ability={"extra": 1})
        assert (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == 25 and not keys(b, "jokers")


def test_dusk_last_hand_only():
    for remaining, expected in ((2, 15), (1, 25)):

        def alter(s):
            s["hands_left"], s["hands_played_round"] = remaining, 4 - remaining

        b = staged_jokers(("j_dusk",), alter=alter, clear=True)
        assert b.obs[13] == remaining and (PLAY, (1,)) in b.arms((PLAY, (0,)))
        assert b.step((PLAY, (1,)))["hand_score"][0] == expected


@pytest.mark.parametrize(
    "copy,orders,scores",
    [("j_blueprint", ((0, 1, 2), (0, 2, 1)), (432, 208)), ("j_brainstorm", ((1, 0, 2), (2, 0, 1)), (432, 208))],
)
def test_actual_copy_target_orders(copy, orders, scores):
    b = staged_jokers((copy, "j_joker", "j_cavendish"))
    arms = [(REORDER, p) for p in orders]
    assert set(arms) <= b.arms(arms[0])
    for a, want in zip(arms, scores, strict=True):
        b.reset()
        b.step(a)
        assert keys(b, "jokers") == [(copy, "j_joker", "j_cavendish")[i] for i in a[1]]
        ace = (PLAY, (2,))
        assert ace in b.arms(ace)
        assert b.step(ace)["hand_score"][0] == want


@pytest.mark.parametrize(
    "joker,col,verb",
    [("j_idol", 35, PLAY), ("j_ancient", 37, PLAY), ("j_mail", 36, DISCARD), ("j_castle", 38, DISCARD)],
)
def test_actual_visible_round_target_trigger(joker, col, verb):
    s = joker_state((joker,))
    initial = Board(json.dumps(s))
    row = group(initial.obs, "jokers")[0]
    rank = int(row[2]) if joker in ("j_idol", "j_mail") else 10
    suit = int(row[3]) if joker in ("j_idol", "j_ancient", "j_castle") else 1
    alt_rank = 3 if rank == 2 else 2
    alt_suit = suit % 4 + 1
    faces = ((rank, SUITS[suit - 1]), (alt_rank, SUITS[alt_suit - 1]))
    arrange(s, faces)
    s["blind"]["chips"] = 100_000
    b = Board(json.dumps(s))
    assert tuple(hand(b.obs)[:2, col]) == (1, 0)
    old = b.obs.copy()
    x, y = pair(b, (verb, (0,)), (verb, (1,)))
    if verb == PLAY:

        def nominal(r):
            return 11 if r == 14 else min(r, 10)

        factor = 2 if joker == "j_idol" else 1.5
        assert (x[1], y[1]) == (int((5 + nominal(rank)) * factor), 5 + nominal(alt_rank))
    elif joker == "j_mail":
        assert x[0][12] == old[12] + 5 and y[0][12] == old[12]
    else:
        start = group(old, "jokers")[0, 18]
        assert group(x[0], "jokers")[0, 18] == start + 3 and group(y[0], "jokers")[0, 18] == start


def test_todo_list_actual_target_hand_payoff():
    b = staged_jokers(("j_todo_list",), PAIR, ability={"to_do_poker_hand": "Pair"})
    assert group(b.obs, "jokers")[0, 18] == 11
    old = b.obs[12]
    x, y = pair(b, (idx("PLAY_PAIR"), (0, 1)), (PLAY, (2,)))
    assert x[0][12] == old + 4 and y[0][12] == old


@pytest.mark.parametrize(
    "joker,faces,target,control,kind,delta",
    [
        ("j_sixth_sense", FACE, (4,), (0,), SPECTRALS, -1),
        (
            "j_superposition",
            ((14, "Hearts"), (2, "Clubs"), (3, "Spades"), (4, "Diamonds"), (5, "Hearts"), *FACE[5:]),
            tuple(range(5)),
            (0,),
            TAROTS,
            0,
        ),
        (
            "j_seance",
            ((2, "Hearts"), (3, "Hearts"), (4, "Hearts"), (5, "Hearts"), (6, "Hearts"), *FACE[5:]),
            tuple(range(5)),
            (0,),
            SPECTRALS,
            0,
        ),
    ],
)
def test_specific_hand_generation_and_destruction(joker, faces, target, control, kind, delta):
    b = staged_jokers((joker,), faces)
    n = b.obs[29]
    x, y = pair(b, (PLAY, target), (PLAY, control))
    made = [INV["center"][r[1]] for r in group(x[0], "consumables") if r[0]]
    assert len(made) == 1 and made[0] in kind and not group(y[0], "consumables")[:, 0].any()
    assert x[0][29] == n + delta and y[0][29] == n


def test_trading_card_only_first_single_discard_destroys_and_pays():
    b = staged_jokers(("j_trading",))
    money, n = b.obs[[12, 29]]
    # Same primary Two, add the next lowest shown rank (Four). The bounded
    # candidate catalog is not an exhaustive set of all mixed-pip discards.
    x, y = pair(b, (DISCARD, (0,)), (DISCARD, (0, 3)))
    assert (x[0][12], x[0][29]) == (money + 3, n - 1) and (y[0][12], y[0][29]) == (money, n)


@pytest.mark.parametrize(
    "joker,faces,target,control,col,good,bad,initial",
    [
        ("j_square", FACE, (0, 1, 2, 3), (0, 1, 2), 18, 4, 0, None),
        ("j_wee", FACE, (0,), (1,), 18, 8, 0, None),
        (
            "j_trousers",
            ((2, "Spades"), (2, "Hearts"), (4, "Clubs"), (4, "Diamonds"), *FACE[4:]),
            (0, 1, 2, 3),
            (0, 1),
            14,
            2,
            0,
            None,
        ),
        ("j_ride_the_bus", FACE, (0,), (1,), 14, 4, 0, {"mult": 3}),
    ],
)
def test_distinct_scaling_growth_and_reset(joker, faces, target, control, col, good, bad, initial):
    b = staged_jokers((joker,), faces, ability=initial)
    x, y = pair(b, (PLAY, target), (PLAY, control))
    assert group(x[0], "jokers")[0, col] == good and group(y[0], "jokers")[0, col] == bad


def test_obelisk_most_played_reset_vs_other_hand_growth():
    def alter(s):
        s["hands"]["Pair"]["played"] = 4
        s["hands"]["High Card"]["played"] = 1

    b = staged_jokers(("j_obelisk",), PAIR, ability={"x_mult": 2}, alter=alter)
    x, y = pair(b, (PLAY, (2,)), (PLAY, (0, 1)))
    assert group(x[0], "jokers")[0, 15] == pytest.approx(2.2) and group(y[0], "jokers")[0, 15] == 1


@pytest.mark.parametrize(
    "joker,item,p,delta",
    [
        ("j_hologram", "c_cryptid", (0,), 0.5),
        ("j_glass", "c_hanged_man", (0,), 0.75),
    ],
)
def test_consumable_scaling_actual_event(joker, item, p, delta):
    def alter(s):
        if joker == "j_glass":
            s["hand"][0]["key"] = "m_glass"
            s["hand"][0]["ability"]["set"] = "Enhanced"

    b = staged_jokers((joker,), item=item, alter=alter)
    old = group(b.obs, "jokers")[0, 15]
    assert (USE, p) in b.arms((PLAY, (0,)))
    b.step((USE, p))
    assert group(b.obs, "jokers")[0, 15] == pytest.approx(old + delta)


@pytest.mark.parametrize(
    "joker,first,second,expected", [("j_shoot_the_moon", (0,), (1,), (98, 15)), ("j_raised_fist", (2,), (0,), (80, 63))]
)
def test_held_card_activation(joker, first, second, expected):
    faces = (
        (2, "Spades"),
        (12, "Hearts"),
        (14, "Clubs"),
        (4, "Spades"),
        (6, "Clubs"),
        (8, "Spades"),
        (10, "Clubs"),
        (13, "Spades"),
    )
    b = staged_jokers((joker,), faces)
    x, y = pair(b, (PLAY, first), (PLAY, second))
    assert (x[1], y[1]) == expected


@pytest.mark.parametrize("joker", ["j_space", "j_8_ball"])
def test_guaranteed_lawful_oops_generation(joker):
    # Two Oops! All 6s cards are a lawful duplicated Joker board. Probability
    # 4 guarantees base 1/4 effects; no empirical odds or seed shopping.
    b = staged_jokers((joker, "j_oops", "j_oops"))
    assert b.obs[36] == 4
    a = (PLAY, (5,))  # shown Eight
    assert a in b.arms((PLAY, (0,)))
    old = group(b.obs, "hand_levels").copy()
    b.step(a)
    if joker == "j_space":
        assert group(b.obs, "hand_levels")[11, 0] == old[11, 0] + 1
    else:
        assert len(keys(b, "consumables")) == 1 and keys(b, "consumables")[0] in TAROTS


def test_fortune_teller_observed_tarot_use_then_real_score():
    b = staged_jokers(("j_fortune_teller",), item="c_hermit")
    a = (PLAY, (2,))
    use = (USE, ())
    assert {a, use} <= b.arms(a)
    assert b.step(a)["hand_score"][0] == 16
    b.reset()
    b.step(use)
    assert a in b.arms(a)
    assert b.step(a)["hand_score"][0] == 32


def test_lucky_cat_guaranteed_lucky_mult_and_plain_control():
    # Three Oops cards give public probability numerator8; mult triggers at
    # 1/5 base, money at 1/15 still stochastic. Do not select any seed.
    def alter(s):
        c = s["hand"][0]
        c["key"] = "m_lucky"
        c["ability"]["set"] = "Enhanced"

    b = staged_jokers(("j_lucky_cat", "j_oops", "j_oops", "j_oops"), alter=alter)
    assert b.obs[36] == 8
    old = b.obs[12]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert x[1] == 183 and y[1] == 15  # 7 chips ×21 mult ×1.25, floor.
    assert group(x[0], "jokers")[0, 15] == pytest.approx(1.25) and group(y[0], "jokers")[0, 15] == 1
    assert x[0][12] - old in (0, 20) and y[0][12] == old


def test_glass_joker_actual_guaranteed_shatter_not_just_hanged_man():
    def alter(s):
        c = s["hand"][0]
        c["key"] = "m_glass"
        c["ability"]["set"] = "Enhanced"

    b = staged_jokers(("j_glass", "j_oops", "j_oops"), alter=alter)
    assert b.obs[36] == 4
    n = b.obs[29]
    old = group(b.obs, "jokers")[0, 15]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    assert x[0][29] == n - 1 and y[0][29] == n
    assert group(x[0], "jokers")[0, 15] == pytest.approx(old + 0.75) and group(y[0], "jokers")[0, 15] == old


@pytest.mark.parametrize("joker", ["j_reserved_parking", "j_bloodstone"])
def test_guaranteed_scored_or_held_chance_rule(joker):
    b = staged_jokers((joker, "j_oops"))
    assert b.obs[36] == 2
    old = b.obs[12]
    x, y = pair(b, (PLAY, (0,)), (PLAY, (1,)))
    if joker == "j_reserved_parking":
        assert (x[0][12] - old, y[0][12] - old) == (2, 1)
    else:
        assert (x[1], y[1]) == (7, 22)
