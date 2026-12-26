"""Dormant mechanic comparisons derived from exact public root/ordered arms.

The pure extractor produces nomination evidence only. Native qualification
requires the actual SuccessorNative replay/checked-step path below. Terminal
outcomes and effective learner weight are deliberately not accepted here.
"""
import itertools
import json
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import successor_actor as exact
from mechanic_coverage_audit import INV, family, group
from mechanic_requirements import ITEM_EFFECTS, PLANET_HANDS, RULES, Evidence, Stage, admit
from nebula_loss_shop_teacher import BUILD_ZONES, public_build_item

NAMES = exact.CANONICAL_ACTIONS
PACKS = {f"{phase}_pack": kind for phase,kind in (("tarot","arcana"),("planet","celestial"),("standard","standard"),("buffoon","buffoon"),("spectral","spectral"))}
# Conservative, documented native main-pass order roles (joker/order_role.rs).
MAIN_ADD = frozenset("j_joker j_abstract j_popcorn j_gros_michel j_swashbuckler j_misprint".split())
MAIN_MUL = frozenset(("j_cavendish", "j_stencil"))


def _key(row):
    return INV["center"].get(int(row[1])) if row[0] and not row[7] else None


def _card(row):
    # Visible typed face/modifiers only; never infer concealed original rank.
    return (*map(int,row[1:8]),*map(float,row[[14,15,16,22,23,24]])) if row[0] and not row[7] else None


def _root_key(root):
    return sha256(json.dumps({k:v for k,v in root.items() if k!="focus"},sort_keys=True,separators=(",",":")).encode()).hexdigest()


@dataclass(frozen=True)
class Comparison:
    root_key: str
    first: tuple[int,tuple[int,...]]
    second: tuple[int,tuple[int,...]]
    evidence: Evidence

    @property
    def identity(self):
        # Preserve internal picks order; pair identity itself is orientation-independent.
        return sha256(json.dumps(["successor-mechanic-edge-v2",self.root_key,self.evidence.mechanic,self.evidence.item,self.evidence.contrast,
                                  self.evidence.pack_origin,self.evidence.pack,self.evidence.copy_slot,sorted((self.first,self.second))],separators=(",",":")).encode()).hexdigest()


def pack_origin(episode, root):
    """Derive from prior actual verified OPEN or native phase after a tag/pack close."""
    if episode is None or root["family"] not in PACKS:
        return None
    by_step={r["decision_index"]:r for r in episode["roots"]}
    i=root["decision_index"]
    if i not in by_step or _root_key(by_step[i])!=_root_key(root) or episode["decision_trace"][i]!=[root["action"],root["picks"]]:
        raise ValueError("pack root not in exact source trace")
    # Mega's second choice belongs to the original opening. Adjacent packs
    # can be produced by stacked tags; a last pick or skip closes its visit.
    prev=by_step.get(i-1)
    while prev is not None and prev["family"]==root["family"]:
        name=NAMES[prev["action"]]
        if name=="SKIP_PACK" or (name.startswith("PICK_") and prev["pack_shape"][2]==1):
            break
        i-=1
        prev=by_step.get(i-1)
    if prev is None:
        return None
    kind=PACKS[root["family"]]
    name=NAMES[prev["action"]]
    if name.startswith("OPEN_"):
        key=prev["public_items"].get(str(prev["action"]))
        if key and key.startswith(f"p_{kind}_"):
            return key,"open"
    if name=="SKIP_BLIND" or (prev["family"] in PACKS and (name=="SKIP_PACK" or name.startswith("PICK_") and prev["pack_shape"][2]==1)):
        return f"auto:{kind}","auto-tag"
    return None


def _all_score(hand,picks,active):
    """Conservative public all-scoring subset, not a guessed poker classifier."""
    rows=[hand[i] for i in picks]
    if not rows or any(_card(r) is None or r[6] or not r[2] for r in rows):
        return False
    if "j_splash" in active:
        return True
    ranks=[int(r[2]) for r in rows]
    if len(set(ranks))==1 or (len(rows)==4 and sorted(ranks.count(k) for k in set(ranks))==[2,2]):
        return True
    if len(rows)!=5 or active & {"j_four_fingers","j_shortcut"}:
        return False
    values=set(ranks)
    counts=sorted(ranks.count(k) for k in values)
    return len({int(r[3]) for r in rows})==1 or counts==[2,3] or (len(values)==5 and (max(values)-min(values)==4 or values=={14,2,3,4,5}))


def derive_comparisons(root, obs, mask, spec, hctx, counts, context, arms, *, episode=None, packet=None, packet_row=0):
    """Structural nomination evidence; exact ordered prefix/STOP validated.

    This is not a trusted production source on its own. The verified native
    wrapper replays the root and independently checks every nominated arm.
    """
    exact.validate_specs(mask[None],spec[None],counts[None])
    if (list(map(int,hctx))!=root["hctx"] or list(map(int,counts))!=root["zone_counts"]
            or sha256(context.tobytes()).hexdigest()!=root["public_context_sha"]):
        raise ValueError("mechanic root public evidence differs")
    selectors=dict(exact.NATIVE_SELECTOR_MAP)
    legal=[[int(a),*map(int,spec[selectors[a]])] if selectors[a]>=0 else [int(a),0,-1,0] for a in np.flatnonzero(mask)]
    if legal!=root["legal"]:
        raise ValueError("mechanic root legal spec differs")
    items={str(a):key for a,*_ in legal if family(NAMES[a]) in BUILD_ZONES and (key:=public_build_item(obs,a)[0]) is not None}
    if items!=root["public_items"]:
        raise ValueError("mechanic root public item identities differ")
    arms=tuple((int(a),tuple(map(int,p))) for a,p in arms)
    if not arms or len(set(arms))!=len(arms) or arms[0]!=(root["action"],tuple(root["picks"])):
        raise ValueError("mechanic arms omit actual unique incumbent")
    n=len(arms)
    exact.decision_disposition(np.repeat(mask[None],n,0),np.repeat(spec[None],n,0),np.repeat(hctx[None],n,0),np.repeat(counts[None],n,0),
                               np.asarray([a for a,_ in arms],np.int32),np.stack([exact.pad_macro(a,p) for a,p in arms]))
    hand,jokers=group(obs,"hand"),group(obs,"jokers")
    active={i:_key(r) for i,r in enumerate(jokers) if _key(r) and not r[6]}
    phase="pack" if root["family"] in PACKS else root["family"]
    result={}

    def add(mechanic,item,a,b,**kw):
        rule=RULES[mechanic]
        if phase not in rule.phases or a==b:
            return
        row=Evidence(root["script"],root["ante"],phase,mechanic,item,rule.contrast,Stage.NOMINATED,planet_hand=PLANET_HANDS.get(item,""),**kw)
        admit(row)
        pair=Comparison(_root_key(root),a,b,row)
        # One predeclared representative per actual effect/item/root, selected
        # without terminal outcomes. All arms remain in the terminal plan.
        key=mechanic,item
        if key not in result or pair.identity<result[key].identity:
            result[key]=pair

    def first(name):
        return next((arm for arm in arms if NAMES[arm[0]]==name),None)

    def preserve(a):
        name=NAMES[a[0]]
        if name.startswith("BUY_USE_"):
            reserve=first(name.replace("BUY_USE_","BUY_",1))
            if reserve:
                return reserve
        return next((b for b in arms if b[0]!=a[0] and NAMES[b[0]] in ("END_SHOP","SKIP_PACK","CASH_OUT","SELECT_BLIND","PLAY","DISCARD")),None)

    if phase=="pack" and (origin:=pack_origin(episode,root)):
        key,kind=origin
        shape=tuple(root["pack_shape"])
        skip=first("SKIP_PACK")
        for name,rule in RULES.items():
            if rule.pack==shape and (key in rule.items or key=="auto:"+name.split("_")[1]) and skip:
                for a in arms:
                    if NAMES[a[0]].startswith("PICK_"):
                        add(name,key,a,skip,pack=shape,pack_origin=kind)

    for a,b in itertools.combinations(arms,2):
        ia,pa=a
        ib,pb=b
        item=items.get(str(ia))
        if ia==ib and item and pa and pb and len(pa)==len(pb):
            fa,fb=tuple(_card(hand[i]) for i in pa),tuple(_card(hand[i]) for i in pb)
            if None not in (*fa,*fb) and fa!=fb:
                if item=="c_death" and len(pa)==2 and pa==pb[::-1]:
                    add("death",item,a,b,targets=(pa,pb))
                elif set(pa)!=set(pb):
                    for effect in ITEM_EFFECTS.get(item,()):
                        if RULES[effect].contrast==("priority","alternate"):
                            add(effect,item,a,b,targets=(pa,pb))
        if ia==ib==exact.JOKER_ACTION and set(pa)==set(pb):
            for i,key in active.items():
                if key=="j_blueprint" and i in pa:
                    x,y=pa.index(i)+1,pb.index(i)+1
                    if x<len(pa) and y<len(pb) and pa[x]!=pb[y] and _card(jokers[pa[x]]) and _card(jokers[pb[y]]) and _card(jokers[pa[x]])!=_card(jokers[pb[y]]):
                        add("adjacent_copy",key,a,b,targets=(pa,pb),copy_slot=i)
                if key=="j_brainstorm" and pa[0]!=pb[0] and i not in (pa[0],pb[0]) and _card(jokers[pa[0]]) and _card(jokers[pb[0]]) and _card(jokers[pa[0]])!=_card(jokers[pb[0]]):
                    add("leftmost_copy",key,a,b,targets=(pa,pb),copy_slot=i)
            for i,j in itertools.product((i for i,k in active.items() if k in MAIN_ADD),(i for i,k in active.items() if k in MAIN_MUL)):
                if (active[j] == "j_cavendish" or jokers[j,15]>1) and (pa.index(i)<pa.index(j)) != (pb.index(i)<pb.index(j)):
                    x,y=(a,b) if pa.index(i)<pa.index(j) else (b,a)
                    for key in (active[i],active[j]):
                        if key in RULES["joker_order"].items:
                            add("joker_order",key,x,y,targets=(x[1],y[1]))
        if ia==ib and family(NAMES[ia])=="PLAY" and set(pa)==set(pb) and pa[0]!=pb[0] and _all_score(hand,pa,set(active.values())):
            if "j_hanging_chad" in active.values() and _card(hand[pa[0]])!=_card(hand[pb[0]]):
                add("played_order","j_hanging_chad",a,b,targets=(pa,pb))
            # Flat feature24 is the public is_face flag (including Pareidolia).
            def faces(p):
                return next((i for i in p if bool(hand[i,24])),None)
            fa,fb=faces(pa),faces(pb)
            if "j_photograph" in active.values() and fa is not None and fb is not None and fa!=fb and _card(hand[fa])!=_card(hand[fb]):
                add("played_order","j_photograph",a,b,targets=(pa,pb))
        if ia==ib==exact.HAND_ACTION and packet is not None and set(pa)==set(pb):
            # Native public proposal delta must distinguish these full orders
            # under the same played mask; no guessed held-card score effect.
            def scores(p):
                return {int(packet.order_masks[packet_row,k]):float(packet.order_features[packet_row,k,0])
                        for k in np.flatnonzero(packet.order_valid[packet_row] & (packet.order_selector[packet_row]==exact.HAND_SELECTOR))
                        if tuple(int(x) for x in packet.order_picks[packet_row,k] if x>=0)==p}
            left,right=scores(pa),scores(pb)
            if pa==tuple(sorted(pa)):
                left={k:0. for k in right}
            if pb==tuple(sorted(pb)):
                right={k:0. for k in left}
            if any(left[k]!=right[k] for k in left.keys() & right.keys()):
                for key in set(active.values()) & RULES["held_order"].items:
                    add("held_order",key,a,b,targets=(pa,pb))

    # Direct legal acquisition/use/sale versus a real existing preserve arm.
    for a in arms:
        ia,_=a
        item=items.get(str(ia))
        b=preserve(a)
        if not item or not b:
            continue
        verb=family(NAMES[ia])
        for effect in ITEM_EFFECTS.get(item,()):
            contrast=RULES[effect].contrast
            if verb in ("BUY","PICK") and contrast==("acquire","pass"):
                add(effect,item,a,b)
            if verb=="REDEEM" and contrast in (("redeem","save"),("rollback","keep_ante")):
                add(effect,item,a,b)
            if verb in ("USE_CONS","BUY_USE","PICK") and contrast in (("use","reserve"),("cash_now","wait"),("transform","decline"),("concentrate","decline")):
                add(effect,item,a,b)
            if verb in ("SELL_JOKER","SELL_CONS") and contrast in (("sell","keep"),("hold","liquidate")):
                add(effect,item,a,b) if contrast[0]=="sell" else add(effect,item,b,a)
        if phase=="hand" and obs[18] and not obs[19] and verb=="SELL_JOKER":
            boss=INV["blind"].get(int(obs[17]))
            slot=int(NAMES[ia].rsplit("_",1)[1])
            if boss=="bl_final_leaf" or item=="j_luchador" and slot in active:
                for effect in ITEM_EFFECTS.get(boss,()):
                    if RULES[effect].contrast==("counter","exposed"):
                        add(effect,boss,a,b)
    skip,select=first("SKIP_BLIND"),first("SELECT_BLIND")
    if phase=="blind" and skip and select and int(obs[26]) in (1,2):
        tags=group(obs,"blind_tags").reshape(-1)
        tag=INV["tag"].get(int(tags[int(obs[26])-1]))
        for effect in ITEM_EFFECTS.get(tag,()):
            if RULES[effect].contrast in (("skip","select"),("stack","select")):
                add(effect,tag,skip,select)
    reroll=first("REROLL_BOSS")
    if phase=="blind" and select and reroll and int(obs[26])==3:
        boss=INV["blind"].get(int(obs[27]))
        for effect in ITEM_EFFECTS.get(boss,()):
            if RULES[effect].contrast==("counter","exposed"):
                add(effect,boss,reroll,select)
    from mechanic_deck_evidence import deck_nominations

    if packet is None:
        deck_nominations(root,obs,context,arms,add)
    else:
        from successor_actor import public_fool_center
        deck_nominations(root,obs,context,arms,add,fool_prior=public_fool_center(packet,packet_row))
    return tuple(result[k] for k in sorted(result))


def verify_native_source(native, root_index, episode):
    """Independent exact episode/root proof shared by native evidence paths."""
    from contextlib import closing

    from harvest_coverage import BalatroVecEnv, require_v3_actor_contract, v3_replay_episode
    from own_terminal_teacher import SuccessorReplayNative
    require_v3_actor_contract()
    if not isinstance(native,SuccessorReplayNative) or not native.receipt:
        raise ValueError("mechanic evidence requires exact successor native")
    root=native.rows[root_index]
    with closing(BalatroVecEnv(1,threads=1,**{**native.options(),"record":True})) as replay:
        v3_replay_episode(replay,episode)
    if _root_key(root) not in {_root_key(r) for r in episode["roots"]}:
        raise ValueError("mechanic root not in verified source episode")
    return root


@dataclass(frozen=True)
class VerifiedMechanics:
    comparisons: tuple[Comparison, ...]
    structural: tuple[str, ...]
    events: object
    suffix: object | None = None


def _economy_suffix_choice(root,obs,arms):
    """One predeclared visible eligible pair, never choose by sampled results."""
    from mechanic_economy_evidence import _interest
    from mechanic_economy_suffix import INCOME, PLAIN, SKIP

    base=arms[0]
    if root["family"] not in ("hand","blind"):
        return None
    def sell(a):
        name=NAMES[a[0]]
        if a[1] or not name.startswith("SELL_JOKER_"):
            return False
        item=root["public_items"].get(str(a[0]))
        if root["family"]=="blind":
            return item=="j_diet_cola"
        if item in INCOME:
            return True
        slot=int(name.rsplit("_",1)[1])
        row=group(obs,"jokers")[slot]
        return item in PLAIN and (row[13] or (_interest(obs,obs[12])!=_interest(obs,obs[12]+row[10])))
    def hold(a):
        return a==SKIP if root["family"]=="blind" else bool(a[1] and family(NAMES[a[0]])=="PLAY")
    return next(((base,a) for a in arms[1:] if hold(base) and sell(a) or sell(base) and hold(a)),None)


def _suffix_comparison(root,arms,events,suffix):
    """Authenticate the actual checked suffix structure before semantic promotion."""
    from mechanic_economy_suffix import INCOME, paths

    if suffix is None:
        return ()
    if (suffix.root_key!=events.root_key or suffix.world!=events.world or suffix.actor_receipt_sha!=events.actor_receipt_sha
            or len(suffix.arms)!=2 or suffix.arms[0]!=arms[0] or not set(suffix.arms)<=set(arms)):
        raise ValueError("mechanic suffix root/actor/world/ordered pair differs")
    expected=paths(root,suffix.arms)
    if len(suffix.attempted_bindings)>2 or any(path!=expected[i] or len(bindings)>len(path) or any(len(b)!=64 or set(b)-set("0123456789abcdef") for b in bindings)
           for i,(path,bindings) in enumerate(suffix.attempted_bindings)):
        raise ValueError("mechanic suffix action/binding chain differs")
    w=suffix.witness
    if w is None:
        if not suffix.unavailable:
            raise ValueError("mechanic suffix missing disposition")
        return ()
    if suffix.unavailable or len(suffix.attempted_bindings)!=2 or (w.root_key,w.world,w.actor_receipt_sha)!=(suffix.root_key,suffix.world,suffix.actor_receipt_sha):
        raise ValueError("mechanic suffix witness identity differs")
    for path,steps,(_,bindings) in zip(expected,(w.hold,w.sold),suffix.attempted_bindings,strict=True):
        if tuple(s.event.arm for s in steps)!=path or tuple(s.event.binding.hex() for s in steps)!=bindings or any(s.event.world!=suffix.world for s in steps):
            raise ValueError("mechanic suffix completed chain differs")
    if w.comparison is not None:
        return (w.comparison,)
    if root["family"]=="hand" and w.kind=="income" and w.item in INCOME and w.isolated_effect>0:
        row=Evidence(root["script"],root["ante"],"hand","income",w.item,RULES["income"].contrast,Stage.NOMINATED)
        admit(row)
        return (Comparison(events.root_key,expected[0][0],expected[1][0],row),)
    # Rental/interest suffix results remain separate measured diagnostics,
    # never forged shop-acquisition modifier evidence.
    return ()


def _join_verified(root, arms, structural, events,suffix=None):
    """Validate complete identities; only the native wrapper may call this join."""
    from mechanic_event_evidence import event_world

    root_key = _root_key(root)
    if events.root_key != root_key or events.world != event_world(root)[1]:
        raise ValueError("mechanic event root/world identity differs")
    step_arms = {a for a, _ in events.step_bindings}
    if len(step_arms) != len(events.step_bindings) or not step_arms <= set(arms):
        raise ValueError("mechanic event step identity differs")
    missing=set()
    for unavailable,reason in events.unavailable:
        if len(unavailable) not in (1,2) or not set(unavailable)<=set(arms) or not reason:
            raise ValueError("mechanic event shortage identity differs")
        if len(unavailable)==1:
            missing.update(unavailable)
    if step_arms | missing != set(arms) or step_arms & missing:
        raise ValueError("mechanic event arm accounting incomplete")
    for a, binding in events.step_bindings:
        if len(binding) != 64 or set(binding) - set("0123456789abcdef"):
            raise ValueError("mechanic event step binding malformed")
    pairs = {}
    for evidence, allowed, semantic in ((structural, set(arms), False), (events.comparisons, step_arms, True),(_suffix_comparison(root,arms,events,suffix),set(arms),True)):
        if len({p.identity for p in evidence})!=len(evidence):
            raise ValueError("mechanic duplicate comparison identity")
        for p in evidence:
            phase="pack" if root["family"] in PACKS else root["family"]
            if (p.root_key != root_key or p.first == p.second or not {p.first, p.second} <= allowed
                    or p.evidence.stage != Stage.NOMINATED or p.evidence.weight or p.evidence.edge_id
                    or (p.evidence.script,p.evidence.ante,p.evidence.phase)!=(root["script"],root["ante"],phase)
                    or p.evidence.targets and p.evidence.targets!=(p.first[1],p.second[1])):
                raise ValueError("mechanic pair root/ordered arm/stage differs")
            admit(p.evidence)
            # Checked legality alone is not semantic effect qualification.
            # Only actual native event attribution supersedes the structural
            # nomination; both retain the same exact terminal edge identity.
            pairs[p.identity] = replace(p,evidence=replace(p.evidence,edge_id=p.identity,stage=Stage.NATIVE_QUALIFIED if semantic else Stage.NOMINATED))
    return VerifiedMechanics(tuple(pairs[k] for k in sorted(pairs)),tuple(sorted(p.identity for p in structural)),events,suffix)


def verified_comparisons(native, root_index, arms, episode):
    """Actual source and native preflight only; no terminal labels or weights."""
    from mechanic_event_evidence import _checked_native_events

    root=verify_native_source(native,root_index,episode)
    arms=tuple((int(a),tuple(map(int,p))) for a,p in arms)
    active=native.reset([(root_index,0)],False)
    _,b,packet=native.verify_packet(active,[root_index])
    represented=derive_comparisons(root,b[0][0],b[2][0],b[3][0],b[4][0],packet.zone_counts[0],packet.history[0],arms,episode=episode,packet=packet)
    # The checked common-world steps cover every exact arm; no duplicate
    # native preflight is required here after source/packet verification.
    pair=_economy_suffix_choice(root,b[0][0],arms)
    events=_checked_native_events(native,root_index,arms,root,episode)
    suffix=None
    if pair is not None:
        from mechanic_economy_suffix import checked_economy_suffix

        suffix=checked_economy_suffix(native,root_index,pair,episode)
    return _join_verified(root,arms,represented,events,suffix)
