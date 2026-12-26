"""Pure synthetic flat observations. No native steps or coverage attestations."""

from dataclasses import replace
from hashlib import sha256

import mechanic_event_evidence as m
import numpy as np
import pytest
from mechanic_evidence import NAMES, exact, group, public_build_item
from mechanic_fixture_plan import PLANETS
from mechanic_requirements import Stage

IDS = {key: i for d in m.INV.values() for i, key in d.items()}


def put(o, zone, *keys):
    rows = group(o, zone)
    rows[:] = 0
    for i, key in enumerate(keys):
        rows[i, :2] = 1, IDS[key]
    group(o, "counts")[0, m._ZONES.index(zone)] = len(keys)
    return rows[: len(keys)]


def state(phase="hand", joker=None):
    o = np.zeros(m._SIZE, np.float32)
    o[m._PHASES.index(phase)] = 1
    o[10] = 2
    group(o, "hand_levels")[:, 0] = 1
    if phase == "hand":
        o[29] = 5
        h = put(o, "hand", *(["c_base"] * 5))
        h[:, 2] = h[:, 16] = np.arange(2, 7)
        h[:, 3] = [1, 2, 1, 2, 1]
    if joker:
        put(o, "jokers", joker)
    return o


def remove(t, picks):
    h = group(t, "hand")
    keep = [i for i in range(5) if i not in picks]
    h[: len(keep)] = h[keep]
    h[len(keep) :] = 0
    group(t, "counts")[0, 0] = len(keep)


def cashout(t):
    t[1], t[2] = 0, 1
    group(t, "deck")[:5] = group(t, "hand")[:5]
    group(t, "counts")[0, 7] = 5
    put(t, "hand")


def pair(o, x, y, left, right, mutate=None, *, pack_info=None):
    arms = [(NAMES.index(name), p) for name, p in (left, right)]
    mask = np.zeros(exact.N_ACTIONS, np.uint8)
    spec = np.tile(np.array([0, -1, 0], np.int32), (exact.N_SELECTORS, 1))
    ctx = np.zeros(32, np.int32)
    counts = group(o, "counts")[0, :9].astype(np.int32)
    n = counts[0]
    ctx[:n] = group(o, "hand")[:n, 2].astype(int) | 1024
    ctx[24], ctx[28], ctx[29] = n, 1, n
    history = np.zeros(1, np.float32)
    legal, items = [], {}
    for a, p in sorted(dict(arms).items()):
        mask[a] = 1
        bounds = [1, 5, 31] if p else [0, -1, 0]
        if p:
            spec[exact.SEL_ACTIONS.index(a)] = bounds
        legal.append([a, *bounds])
        if key := public_build_item(o, a)[0]:
            items[str(a)] = key
    root = dict(
        script="seed synthetic",
        ante=2,
        family=m._PHASES[o[:10].argmax()],
        action=arms[0][0],
        picks=list(arms[0][1]),
        legal=legal,
        public_items=items,
        public_context_sha=sha256(history.tobytes()).hexdigest(),
        hctx=ctx.tolist(),
        zone_counts=counts.tolist(),
    )
    episode=None
    if pack_info is not None:
        shape,origin=pack_info
        opened=dict(decision_index=0,family='blind' if origin.startswith('auto:') else 'shop',action=NAMES.index('SKIP_BLIND' if origin.startswith('auto:') else 'OPEN_0'),picks=[],public_items={} if origin.startswith('auto:') else {str(NAMES.index('OPEN_0')):origin})
        previous=[opened]
        if shape[2]<shape[1]:
            previous.append(dict(decision_index=1,family=root['family'],action=NAMES.index('PICK_0'),picks=[],pack_shape=[shape[0],shape[1],shape[1]]))
        root.update(decision_index=len(previous),pack_shape=list(shape))
        episode=dict(roots=[*previous,root],decision_trace=[[r['action'],r['picks']] for r in (*previous,root)])
    steps = [m.capture(root, o, a, t, world="synthetic") for a, t in zip(arms, (x, y))]
    if mutate:
        mutate(o, steps)
    rows = m.event_comparisons(root, o, mask, spec, ctx, counts, history, *steps,episode=episode)
    assert all(c.evidence.stage == Stage.NOMINATED and not c.evidence.weight and {c.first, c.second} == set(arms) for c in rows)
    return {(c.evidence.mechanic, c.evidence.item) for c in rows}


@pytest.mark.parametrize("item,hand", PLANETS.items())
def test_planet(item, hand):
    o = state("planet_pack", "j_constellation")
    put(o, "pack", item)
    group(o, "jokers")[0, [15, 22]] = 1
    x, y = o.copy(), o.copy()
    for t in (x, y):
        put(t, "pack")
        t[5], t[3] = 0, 1
    i = m._HANDS.index(hand)
    levels = group(x, "hand_levels")
    levels[i, 0] += 1
    args = o, x, y, ("PICK_0", ()), ("SKIP_PACK", ())
    assert not pair(*args)
    levels[i, 1:3] += m._GAINS[i]
    group(x, "jokers")[0, [15, 22]] = 1.1
    assert pair(*args) == {(item if item in m.RULES else "specialize", item), ("consumable_scaling", "j_constellation")}
    levels[(i + 1) % 12, 0] += 1
    assert not pair(*args)


@pytest.mark.parametrize(
    "item,effect",
    [("c_cryptid", "duplicate"), ("c_hanged_man", "destroy"), ("c_death", "death"), ("c_empress", "enhance"), ("c_medium", "purple_seal")],
)
def test_target(item, effect):
    o = state()
    put(o, "consumables", item)
    x, y = o.copy(), o.copy()
    for i, t in enumerate((x, y)):
        put(t, "consumables")
        h = group(t, "hand")
        if effect == "death":
            h[1 - i] = h[i]
        elif effect == "duplicate":
            h[5:7] = h[i]
            t[29] = group(t, "counts")[0, 0] = 7
        elif effect == "destroy":
            h[i:-1] = h[i + 1 :]
            t[29] = group(t, "counts")[0, 0] = 4
        elif effect == "enhance":
            h[i, 1] = IDS["m_mult"]
            h[i, 14] = 4
        else:
            h[i, 5] = 4
    arms = [("USE_CONS_0", (i, 1 - i) if effect == "death" else (i,)) for i in (0, 1)]
    assert pair(o, x, y, *arms) == {(effect, item)}
    assert not pair(o, y, x, *arms)
    with pytest.raises(ValueError):
        pair(o, x, y, *arms, lambda o, s: s.__setitem__(0, replace(s[0], after=s[1].after)))


def test_order_and_provenance():
    o = state()
    args = o, o.copy(), o.copy(), ("PLAY", (0, 1)), ("PLAY", (1, 0))
    for edit in (dict(arm=(0, (1, 2))), dict(world="other")):
        with pytest.raises(ValueError):
            pair(*args, lambda o, s: s.__setitem__(0, replace(s[0], **edit)))
    with pytest.raises(ValueError):
        pair(*args, lambda o, s: group(o, "hand").__setitem__((0, 2), 9))
    group(o, "hand")[0, 7] = 1
    with pytest.raises(ValueError):
        pair(*args)


@pytest.mark.parametrize("joker", ["j_green_joker", "j_runner", "j_burnt", "j_vampire", "j_trading", "j_hiker"])
def test_hand(joker):
    o = state(joker=joker)
    if joker == "j_vampire":
        group(o, "hand")[0, 1] = IDS["m_mult"]
        group(o, "jokers")[0, [15, 22]] = 1
    x, y = o.copy(), o.copy()
    a, b = ("PLAY", (0,)), ("PLAY", (1,))
    effect = "scaling"
    if joker == "j_green_joker":
        b = ("DISCARD", (1,))
        group(x, "jokers")[0, [14, 22]] = 1
    elif joker == "j_runner":
        a = ("PLAY", tuple(range(5)))
        group(x, "jokers")[0, [18, 22]] = 15
        group(x, "hand_levels")[7, 3] = 1
    elif joker == "j_vampire":
        group(x, "jokers")[0, [15, 22]] = 1.1
    elif joker == "j_hiker":
        for i, t in enumerate((x, y)):
            cashout(t)
            group(t, "deck")[i, 16] += 5
    else:
        effect = "discard_event"
        a = ("DISCARD", (0,))
        if joker == "j_burnt":
            group(x, "hand_levels")[11, :3] += [1, 10, 1]
        else:
            x[12], x[29] = 3, 4
    for t, arm in ((x, a), (y, b)):
        if t[1]:
            remove(t, arm[1])
        t[34 if arm[0] == "PLAY" else 35] = 1
    assert pair(o, x, y, a, b) == {(effect, joker)}
    assert not pair(o, o.copy(), y, a, b)
    group(x, "jokers")[0, 6] = 1
    assert not pair(o, x, y, a, b)


def test_skip_and_boss(monkeypatch):
    o = state("blind")
    o[26:28] = 1, IDS["bl_wall"]
    group(o, "blind_tags")[0, 0] = IDS["tag_economy"]
    o[12] = 60
    x, y = o.copy(), o.copy()
    x[26], x[33], x[12] = 2, 1, 100
    y[0], y[1], y[17] = 0, 1, IDS["bl_small"]
    args = o, x, y, ("SKIP_BLIND", ()), ("SELECT_BLIND", ())
    assert pair(*args) == {("tag_history_cash", "tag_economy")}
    x[12] = 120
    assert not pair(*args)
    o[26] = x[26] = 3
    y[17], y[18] = o[27], 1
    args = o, x, y, ("REROLL_BOSS", ()), ("SELECT_BLIND", ())
    assert not pair(*args)
    x[12], x[27] = 50, IDS["bl_water"]
    assert pair(*args) == {("boss_large_target", "bl_wall")}
    # Avoiding an offered boss is not proof of unrelated game effects.
    monkeypatch.setattr(m, "ITEM_EFFECTS", {**m.ITEM_EFFECTS, "bl_wall": ("boss_large_target", "scaling")})
    assert pair(*args) == {("boss_large_target", "bl_wall")}


@pytest.mark.parametrize("seal", ["Gold", "Red", "Blue", "Purple"])
def test_seal_payoff(seal):
    o = state(joker="j_hiker" if seal == "Red" else None)
    group(o, "hand")[int(seal == "Blue"), 5] = ["", "Gold", "Red", "Blue", "Purple"].index(seal)
    x, y = o.copy(), o.copy()
    verb = "DISCARD" if seal == "Purple" else "PLAY"
    for i, t in enumerate((x, y)):
        if seal in ("Gold", "Purple"):
            remove(t, (i,))
        t[35 if verb == "DISCARD" else 34] = 1
        if seal in ("Red", "Blue"):
            cashout(t)
            group(t, "hand_levels")[11, 3] = 1
    args = (o, x, y, (verb, (0,)), (verb, (1,)))
    assert not pair(*args)
    if seal == "Gold":
        x[12] = 3
    elif seal == "Red":
        group(x, "deck")[0, 16] += 10
        group(y, "deck")[1, 16] += 5
    else:
        put(x, "consumables", "c_pluto" if seal == "Blue" else "c_empress")
    assert pair(*args) == {("payoff_" + seal.lower(), "Seal::" + seal)}


def test_leaf_sale_requires_debuff_release():
    o = state(joker="j_golden")
    o[17], o[18] = IDS["bl_final_leaf"], 1
    group(o, "hand")[:5, 6] = 1
    x, y = o.copy(), o.copy()
    put(x, "jokers")
    x[19] = y[34] = 1
    args = o, x, y, ("SELL_JOKER_0", ()), ("PLAY", (0,))
    assert not pair(*args)
    group(x, "hand")[:, 6] = 0
    assert pair(*args) == {("bl_final_leaf", "bl_final_leaf")}


def test_native_event_route_is_gated_and_concealed_is_explicit_shortage(monkeypatch):
    import harvest_coverage
    monkeypatch.setattr(harvest_coverage, "V3_ACTOR_QUALIFICATION", None)
    with pytest.raises(ValueError, match="not qualified"):
        m.checked_native_events(None, 0, (), {})
    o = state()
    x, y = o.copy(), o.copy()
    group(x, "hand")[0, 7] = 1
    with pytest.raises(m.UnavailableEvent, match="ambiguous or concealed"):
        pair(o, x, y, ("PLAY", (0,)), ("PLAY", (1,)))


@pytest.mark.parametrize("joker,effect,ranks,suits,p,q,ha,hb,bonus", [
    ("j_jolly","hand_activation",[2,2,4,5,6],[1,2,1,2,1],(0,1),(2,),"Pair","HighCard",(0,8,1)),
    ("j_sly","hand_activation",[2,2,4,5,6],[1,2,1,2,1],(0,1),(2,),"Pair","HighCard",(50,0,1)),
    ("j_duo","hand_activation",[2,2,4,5,6],[1,2,1,2,1],(0,1),(2,),"Pair","HighCard",(0,0,2)),
    ("j_mad","hand_activation",[2,2,4,4,6],[1,2,1,2,1],(0,1,2,3),(4,),"TwoPair","HighCard",(0,10,1)),
    ("j_half","hand_activation",[2,2,2,2,6],[1,2,3,4,1],(4,),(0,1,2,3),"HighCard","FourOfAKind",(0,20,1)),
    ("j_card_sharp","repeat_hand_activation",[2,2,4,5,6],[1,2,1,2,1],(0,1),(2,),"Pair","HighCard",(0,0,3)),
    ("j_blackboard","held_suit_activation",[2,3,4,5,6],[2,1,3,1,3],(0,),(1,),"HighCard","HighCard",(0,0,3)),
    ("j_flower_pot","scoring_suit_activation",[2,2,2,2,6],[1,2,3,4,1],(0,1,2,3),(4,),"FourOfAKind","HighCard",(0,0,3)),
    ("j_seeing_double","scoring_suit_activation",[2,2,4,5,6],[3,2,1,2,1],(0,1),(2,),"Pair","HighCard",(0,0,2)),
    ("j_four_fingers","flush_recognition",[2,4,6,8,9],[1,1,1,1,2],(0,1,2,3),(4,),"Flush","HighCard",(0,0,1)),
    ("j_shortcut","flush_recognition",[2,4,5,7,9],[1,2,3,4,1],(0,1,2,3,4),(0,),"Straight","HighCard",(0,0,1)),
    ("j_splash","extra_scoring_cards",[2,2,4,5,6],[1,2,1,2,1],(0,1,2),(0,1),"Pair","Pair",(0,0,1)),
])
def test_exact_public_conditional_scoring_witness(joker,effect,ranks,suits,p,q,ha,hb,bonus):
    o=state(joker=joker)
    hand=group(o,"hand")[:5]
    hand[:,2]=hand[:,16]=ranks
    hand[:,3]=suits
    group(o,"jokers")[0,15]=2 if joker=="j_duo" else 0
    base={"HighCard":(5,1),"Pair":(10,2),"TwoPair":(20,2),"Straight":(30,4),"Flush":(35,4),"FourOfAKind":(60,7)}
    for h,(chips,mult) in base.items():
        group(o,"hand_levels")[m._HANDS.index(h),1:3]=chips,mult
    if joker=="j_card_sharp":
        group(o,"round_ctx")[0,16+m._HANDS.index(ha)]=1
    def scored(picks,h,bonus):
        t=o.copy()
        remove(t,picks)
        t[34]=1
        chips,mult=base[h]
        dc,dm,xm=bonus
        chips+=sum(ranks[i] for i in picks)+dc
        mult=(mult+dm)*xm
        ctx=group(t,"round_ctx")[0]
        ctx[:3]=np.log1p([chips*mult,chips,mult])
        ctx[4+m._HANDS.index(h)]=1
        return t
    x,y=scored(p,ha,bonus),scored(q,hb,(0,0,1))
    args=o,x,y,("PLAY",p),("PLAY",q)
    assert (effect,joker) in pair(*args)
    group(x,"round_ctx")[0,2]+=1
    assert (effect,joker) not in pair(*args)


@pytest.mark.parametrize('item,effect,delta_h,delta_d',[
    ('j_turtle_bean','hand_size',5,0),('j_juggler','hand_size',1,0),('j_troubadour','hand_size',2,0),
    ('j_stuntman','hand_size',-2,0),('j_drunkard','discard_capacity',0,1),('j_merry_andy','discard_capacity',-1,3),
])
def test_exact_immediate_public_capacity(item,effect,delta_h,delta_d):
    o=state('shop')
    o[20],o[14]=8,2
    put(o,'shop',item)
    x,y=o.copy(),o.copy()
    put(x,'shop')
    put(x,'jokers',item)
    put(y,'shop')
    y[3],y[0]=0,1
    x[20]+=delta_h
    x[14]+=delta_d
    args=o,x,y,('BUY_0',()),('END_SHOP',())
    assert (effect,item) in pair(*args)
    x[20]+=1
    assert (effect,item) not in pair(*args)


@pytest.mark.parametrize('item,effect',[('j_marble','deck_addition'),('j_certificate','deck_addition'),
    ('j_riff_raff','joker_generation'),('j_cartomancer','consumable_generation'),
    ('j_madness','joker_destruction'),('j_ceremonial','joker_destruction')])
def test_exact_ordinary_blind_lifecycle(item,effect):
    o=state('blind',item)
    o[26],o[21],o[22],o[29]=1,5,2,2
    d=put(o,'deck','c_base','c_base')
    d[:,2:4]=[[2,1],[3,2]]
    d[:,16]=[2,3]
    if effect=='joker_destruction':
        j=put(o,'jokers',item,'j_joker')
        j[0,15]=1
        j[1,10]=3
    x,y=o.copy(),o.copy()
    x[0],x[1],x[17]=0,1,IDS['bl_small']
    y[26],y[33]=2,1
    if item in ('j_marble','j_certificate'):
        h=put(x,'hand','m_stone' if item=='j_marble' else 'c_base')
        h[0,16]=50 if item=='j_marble' else 4
        if item=='j_certificate':
            h[0,2:4]=4,3
            h[0,5]=2
        x[29]+=1
    elif item=='j_riff_raff':
        put(x,'jokers',item,'j_jolly','j_sly')
    elif item=='j_cartomancer':
        put(x,'consumables','c_empress')
    else:
        j=put(x,'jokers',item)
        j[0,15]=1.5 if item=='j_madness' else 1
        j[0,14]=6 if item=='j_ceremonial' else 0
    args=o,x,y,('SELECT_BLIND',()),('SKIP_BLIND',())
    assert (effect,item) in pair(*args)
    y[33]=0
    assert (effect,item) not in pair(*args)


def test_first_single_card_dna_generation_is_distinct_from_control():
    o=state(joker='j_dna')
    x,y=o.copy(),o.copy()
    remove(x,(0,))
    remove(y,(1,2))
    x[34]=y[34]=1
    # The clone stays in hand and is visible, despite the played card leaving.
    group(x,'hand')[4]=group(o,'hand')[0]
    group(x,'counts')[0,0]=5
    x[29]=o[29]+1
    args=o,x,y,('PLAY',(0,)),('PLAY',(1,2))
    assert ('generation','j_dna') in pair(*args)
    x[29]=o[29]
    assert ('generation','j_dna') not in pair(*args)


def test_checked_event_economy_hook_preserves_modifier_semantics():
    o=state('shop')
    o[12],o[21],o[37]=30,5,8
    offer=put(o,'shop','j_joker')
    offer[0,9]=4
    offer[0,11]=1
    x,y=o.copy(),o.copy()
    put(x,'shop')
    put(x,'jokers','j_joker')[0,11]=1
    x[12]=26
    put(y,'shop')
    y[3],y[0]=0,1
    args=o,x,y,('BUY_0',()),('END_SHOP',())
    assert ('eternal','j_joker') in pair(*args)
    # The acquired item must retain its actual observed modifier.
    group(x,'jokers')[0,11]=0
    assert ('eternal','j_joker') not in pair(*args)


@pytest.mark.parametrize('kind,phase,base,item,alternative',[
    ('arcana','tarot_pack',3,'c_hermit','c_temperance'),('celestial','planet_pack',3,'c_pluto','c_mercury'),
    ('standard','standard_pack',3,'c_base','m_bonus'),('buffoon','buffoon_pack',2,'j_joker','j_jolly'),
    ('spectral','spectral_pack',2,'c_wraith','c_ankh'),
])
@pytest.mark.parametrize('size,extra,choices,remaining',[('normal',0,1,1),('jumbo',2,1,1),('mega',2,2,2),('mega',2,2,1)])
def test_exact_pack_decision_event(kind,phase,base,item,alternative,size,extra,choices,remaining):
    o=state(phase)
    offers=base+extra
    n=offers-(choices-remaining)
    o[30]=remaining
    put(o,'pack',item,*([alternative]*(n-1)))
    if kind=='standard':
        group(o,'pack')[:n,2]=np.arange(2,2+n)
        group(o,'pack')[:n,3]=1
    x,y=o.copy(),o.copy()
    put(y,'pack')
    y[30]=0
    y[m._PHASES.index(phase)],y[3]=0,1
    if remaining>1:
        rows=group(x,'pack')
        rows[:n-1]=rows[1:n]
        rows[n-1:]=0
        group(x,'counts')[0,6]=n-1
        x[30]=remaining-1
    else:
        x=y.copy()
        if kind=='arcana':
            o[12]=y[12]=4
            x[12]=8
        elif kind=='celestial':
            i=m._HANDS.index('HighCard')
            group(x,'hand_levels')[i,:3]+=(1,5,1)
        elif kind=='standard':
            row=put(x,'deck','c_base')[0]
            row[2:4]=2,1
            row[16]=2
            x[29]=o[29]+1
        else:
            put(x,'jokers',item if kind=='buffoon' else 'j_joker')
    rule=f'p_{kind}_{size}:{remaining}'
    origin=f'p_{kind}_{size}_1'
    info=((offers,choices,remaining),origin)
    args=o,x,y,('PICK_0',()),('SKIP_PACK',())
    assert (rule,origin) in pair(*args,pack_info=info)
    if remaining>1:
        # Control opens an ambiguous next pack: current closure not proven.
        y[:]=o
    else:
        # Both close but no witnessed difference in player state.
        x[:]=y
    assert (rule,origin) not in pair(*args,pack_info=info)


def test_auto_tag_pack_shape_witness_requires_known_origin():
    o=state('buffoon_pack')
    put(o,'pack','j_joker','j_jolly')
    o[30]=1
    y=o.copy()
    put(y,'pack')
    y[8],y[0],y[30]=0,1,0
    x=y.copy()
    put(x,'jokers','j_joker')
    args=o,x,y,('PICK_0',()),('SKIP_PACK',())
    assert ('p_buffoon_normal:1','auto:buffoon') in pair(*args,pack_info=((2,1,1),'auto:buffoon'))
    assert ('p_buffoon_normal:1','auto:buffoon') not in pair(*args)
