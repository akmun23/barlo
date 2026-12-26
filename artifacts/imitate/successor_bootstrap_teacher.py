"""Dormant own public bootstrap teacher, never a deployed policy or terminal label.

Uses native successor score/capacity/item/order previews and explicit resource
heuristics. Unscored actions are not zero-utility or bad actions. Arbitrary
ordered/targeted outcomes require a qualified native common-world evaluator;
this module does not invent them or inspect Game/raw state/future RNG.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import successor_actor as exact
from label_journal import encode
from mechanic_coverage_audit import INV, SETS, family, group
from nebula_loss_shop_teacher import BUILD_ZONES, public_build_item
from successor_mechanic_candidates import (
    VMAP,
    CandidateTargetShortage,
    _contrasts,
    _pointer_orders,
    successor_candidate_arms,
)

KIND = "native-bootstrap-v1"
NAMES = exact.CANONICAL_ACTIONS
PLAY, DISCARD = map(NAMES.index, ("PLAY", "DISCARD"))
ITEM_OFFSETS = dict(jokers=24,consumables=44,shop=54,vouchers=62,pack=70)
PLANET_HAND = dict(zip("c_eris c_ceres c_planet_x c_neptune c_mars c_earth c_jupiter c_saturn c_venus c_uranus c_mercury c_pluto".split(),
                       exact.NATIVE_HAND_NAMES,strict=True))
EXITS = frozenset(("SELECT_BLIND","CASH_OUT","END_SHOP","SKIP_PACK"))


@dataclass(frozen=True)
class Config:
    clear_weight: float = 2.0
    price_penalty: float = .04
    reserve: float = 25.0
    cash_buffer: float = 5.0
    skip_ratio: float = 1.5
    skip_clear: float = .95
    tie_tol: float = 1e-8

    def __post_init__(self):
        if any(type(v) not in (int,float) or not np.isfinite(v) or v<0 for v in asdict(self).values()):
            raise ValueError("invalid bootstrap teacher config")
        if not 0 < self.skip_clear <= 1 or self.skip_ratio < 1 or self.reserve < self.cash_buffer:
            raise ValueError("invalid bootstrap safety configuration")


DEFAULT = Config()


def identity(native_sha,config=DEFAULT):
    """Code/config/source identity; not a model hash or qualification receipt."""
    if len(native_sha)!=64 or set(native_sha)-set("0123456789abcdef"):
        raise ValueError("bootstrap requires exact native SHA")
    if not isinstance(config,Config):
        raise TypeError("bootstrap requires exact config")
    here=Path(__file__).parent
    names=(Path(__file__).name,"successor_actor.py","successor_mechanic_candidates.py","mechanic_terminal_teacher.py",
           "own_action_teacher.py","last_blind_rescue_teacher.py","nebula_loss_shop_teacher.py","mechanic_coverage_audit.py",
           "own_terminal_teacher.py","successor_macro_probe.py","mechanic_evidence.py","harvest_coverage.py")
    files=[(name,sha256((here/name).read_bytes()).hexdigest()) for name in names]
    from antezero_agent import env as agent_env

    dependencies=(('agent_hand_select',Path(exact.hs.__file__)),('agent_env',Path(agent_env.__file__)),
                  ('agent_ids',Path(agent_env.__file__).with_name('ids.json')))
    files.extend((name,sha256(path.read_bytes()).hexdigest()) for name,path in dependencies)
    result=dict(policy_kind=KIND,native=native_sha,actor_contract=exact.VERSION,action_table_sha=exact.ACTION_TABLE_SHA,
                configuration=asdict(config),source_sha=sha256(encode(files).encode()).hexdigest())
    result["policy_sha"]=sha256(encode(result).encode()).hexdigest()
    return result


def validate_identity(native_sha,config,receipt):
    if type(receipt) is not dict or encode(receipt)!=encode(identity(native_sha,config)):
        raise ValueError("bootstrap exact native/code/config policy identity differs")


@dataclass(frozen=True)
class Decision:
    arm: tuple
    proxy_score: float | None
    evidence: str
    tied: tuple
    unknown: tuple
    candidates: int | None
    shortage: dict | None = None


def record_selection(tasks,actions,picks,decisions,evidence_trace):
    """Record exact heuristic, ties and unresolved alternatives, not quality labels."""
    for task,action,packed,decision in zip(tasks,actions,picks,decisions,strict=True):
        if decision.arm!=(int(action),exact.unpack_macro(int(action),packed)):
            raise ValueError("bootstrap continuation evidence/action differs")
        evidence_trace(task,decision)


def _masks(packet,row):
    pairs=[(int(m),tuple(map(float,v))) for m,v in zip(packet.plays[row],packet.values[row],strict=True) if m>0]
    if len(dict(pairs))!=len(pairs):
        raise ValueError("duplicate native play preview mask")
    return dict(pairs)


def _bits(picks):
    return sum(1<<p for p in picks)


def _seed_arm(obs,mask,spec,hctx,packet,row):
    """Find one exact public macro; no guessed pointer, no historical width."""
    candidates=[]
    hand=group(obs,"hand")
    locked={i for i in range(exact.WIDTH) if hctx[i]&512}
    values=_masks(packet,row)
    plays=sorted(values,key=lambda m:(values[m],m),reverse=True)
    for a in map(int,np.flatnonzero(mask)):
        vi=VMAP[a]
        if vi<0 or spec[vi,1]<0:
            candidates.append((a,()))
            continue
        lo,hi,bits=map(int,spec[vi])
        cards=tuple(i for i in range(exact.WIDTH) if bits>>i&1)
        if a in (exact.JOKER_ACTION,exact.HAND_ACTION):
            candidates.append((a,cards))
            continue
        orders=[]
        if NAMES[a].startswith("PLAY"):
            orders.extend(tuple(i for i in cards if m>>i&1 or i in locked) for m in plays)
        orders.extend(_contrasts(cards,hand,lo,hi,locked))
        # Shared exact pointer checker, including declarations and STOP.
        orders=[p for p in dict.fromkeys(orders) if lo<=len(p)<=hi]
        if orders:
            valid=next(_pointer_orders(a,orders,spec,hctx),None)
            if valid is not None:
                candidates.append((a,valid))
    if not candidates:
        raise ValueError("bootstrap has no exact legal ordered seed macro")
    # Prefer native PLAY in a round, ordinary advance/exit otherwise. This
    # is only a seed for the complete public candidate API, not a choice rule.
    return min(candidates,key=lambda arm:(NAMES[arm[0]]!="PLAY",NAMES[arm[0]] not in EXITS,arm))


def _planet_signal(obs,item):
    if item not in PLANET_HAND:
        return None
    levels=group(obs,"hand_levels")
    played=levels[:,3]
    k=exact.NATIVE_HAND_NAMES.index(PLANET_HAND[item])
    # Actual public usage counts, not current-round played count or a guessed
    # ultimate strategy. When no hand has been played, signal is unavailable.
    if played.sum()<=0 or levels[k,4]!=1:
        return None
    return float(played[k]/played.sum())


def _play_value(v,cfg):
    share,clear=v
    return share+cfg.clear_weight*clear


def _round_scores(obs,packet,row,arms,cfg):
    g=packet.glob[row]
    scalar=group(obs,"scalars")[0]
    hands,discards=int(scalar[13]),int(scalar[14])
    if g[0]!=1 or hands<=0 or discards<0:
        return {}
    values=_masks(packet,row)
    if not values:
        return {}
    ranked=sorted(values,key=lambda m:(_play_value(values[m],cfg),m),reverse=True)
    best=ranked[0]
    best_share,best_clear=values[best]
    best_score=_play_value(values[best],cfg)
    pressure=best_share*max(1,hands)<1
    boss=INV["blind"].get(int(scalar[17])) if scalar[18] and not scalar[19] else None
    scores={}
    for arm in arms:
        a,p=arm
        name=NAMES[a]
        if name.startswith("PLAY") and tuple(sorted(p))==p and _bits(p) in values:
            scores[arm]=(_play_value(values[_bits(p)],cfg),"native-canonical-play-preview")
        elif a==DISCARD and discards>0 and best_clear<.999 and not (_bits(p)&best):
            # Preserve a good known hand and draw replacements only under
            # resource pressure. No fabricated exact discard score or clear.
            chance=max(float(g[29]),float(g[30]))
            delta=(.12+.08*chance+.01*len(p)) if pressure else (-.15+.04*chance)
            scores[arm]=(best_score+delta,"heuristic-discard-preserve-capacity")
        elif a in (exact.JOKER_ACTION,exact.HAND_ACTION):
            selector=exact.JOKER_SELECTOR if a==exact.JOKER_ACTION else exact.HAND_SELECTOR
            proposals=[]
            for k in np.flatnonzero(packet.order_valid[row] & (packet.order_selector[row]==selector)):
                q=tuple(int(x) for x in packet.order_picks[row,k] if x>=0)
                m=int(packet.order_masks[row,k])
                if q==p and m in values:
                    gain,clear,worst,cash,loss,std=map(float,packet.order_features[row,k])
                    # Common-world native score/clear contrast, not an actual
                    # long-term win. Do not spend a reorder for a worse loss.
                    if loss<=0:
                        proposals.append(_play_value(values[m],cfg)+gain+cfg.clear_weight*clear+.03*cash+.15*min(0,worst)-.1*std-.01)
            if proposals:
                scores[arm]=(max(proposals),"native-common-world-order-preview")
        elif family(name)=="USE_CONS" and not p:
            item,card=public_build_item(obs,a)
            if card is not None and not card[6]:
                usage=_planet_signal(obs,item)
                if usage is not None and usage>.5:
                    scores[arm]=(best_score+.08*usage,"heuristic-frequent-hand-upgrade")
                elif item=="c_black_hole":
                    scores[arm]=(best_score+.08,"heuristic-all-hand-upgrade")
        elif family(name)=="SELL_JOKER" and boss and best_clear<.999:
            item,card=public_build_item(obs,a)
            if item=="j_luchador" and card is not None and not card[6]:
                scores[arm]=(best_score+(.2 if pressure else -.1),"heuristic-visible-boss-disable")
            elif boss=="bl_final_leaf" and pressure and item in SETS["economy"]:
                scores[arm]=(best_score+.15,"heuristic-leaf-sale-restores-cards")
    return scores


def _build_scores(obs,packet,row,arms,cfg):
    g=packet.glob[row]
    scalar=group(obs,"scalars")[0]
    cash,ante=float(scalar[12]),int(scalar[10])
    count=int(packet.zone_counts[row,1])
    capacity=g[7]==1
    safe=capacity and min(g[9],g[12])>=cfg.skip_ratio and min(g[10],g[13])>=cfg.skip_clear
    scores={}
    for arm in arms:
        a,p=arm
        name=NAMES[a]
        verb=family(name)
        if name in EXITS:
            scores[arm]=(0.,"ordinary-native-advance")
            continue
        if name=="SKIP_BLIND":
            slot=int(scalar[26])-1
            tag=INV["tag"].get(int(group(obs,"blind_tags")[0,slot])) if 0<=slot<2 else None
            useful=tag in ("tag_investment","tag_coupon","tag_double")
            if tag=="tag_orbital" and 0<=slot<2:
                offered=exact.context_view(packet.history,'tags')[row,slot*12:(slot+1)*12]
                played=group(obs,'hand_levels')[:,3]
                useful=(offered.sum()==1 and played.sum()>0 and float(offered@played)/float(played.sum())>=.35)
            if safe and useful:
                scores[arm]=(.06,"heuristic-public-skip-capacity-and-tag")
            continue
        if name=="REROLL":
            cost=0. if scalar[39]>0 else float(scalar[23])
            if cash-cost>=cfg.reserve and capacity and g[10]<cfg.skip_clear:
                scores[arm]=(.03 if cost==0 else .015,"heuristic-surplus-reroll")
            continue
        if verb not in BUILD_ZONES:
            continue
        item,card=public_build_item(obs,a)
        if card is None or item in (None,"unknown") or card[7] or p or (verb=="USE_CONS" and card[6]):
            # A build preview for one item is not evidence for every exact
            # directed target; require future native per-macro comparison.
            continue
        acquire=verb in ("BUY","BUY_USE","REDEEM","OPEN")
        sale=verb in ("SELL_JOKER","SELL_CONS")
        cost=float(card[9]) if acquire else -float(card[10]) if sale else 0.
        after=cash-cost
        price=cfg.price_penalty*cost
        if acquire:
            price+=cfg.price_penalty*max(0.,cfg.cash_buffer-after)
        planet=_planet_signal(obs,item)
        if verb=="SELL_CONS":
            if planet==0 and cash<cfg.cash_buffer:
                scores[arm]=(.08-price,"heuristic-unused-planet-cash")
            continue
        if verb=="OPEN":
            # Native packet has no per-booster preview; explicitly heuristic.
            if (("buffoon" in item and count<2 and after>=0)
                    or ("celestial" in item and count>=2 and after>=cfg.cash_buffer)):
                scores[arm]=(.25-price,"heuristic-pack-opportunity")
            continue
        offset=ITEM_OFFSETS.get(BUILD_ZONES[verb])
        preview=packet.items[row,offset+int(name.rsplit('_',1)[1])] if offset is not None else None
        if not capacity or preview is None or preview[3]!=1:
            # During cash-out a known frequently used planet still has a
            # meaningful intrinsic level change, but no exact scorer preview.
            if verb=="USE_CONS" and planet is not None and planet>.5:
                scores[arm]=(.1*planet,"heuristic-frequent-hand-upgrade")
            continue
        gain,ratio,clear,_=map(float,preview)
        utility=gain+cfg.clear_weight*(clear-float(g[10]))-price
        if planet is not None and not sale:
            utility+=.15*(2*planet-1)
        if not sale and item in SETS["economy"] and ante<=4:
            utility+=.12
        if not sale and card[13]:
            utility-=.15
        if not sale and card[12]>0:
            utility-=.1/max(float(card[12]),1.)
        if verb=="SELL_JOKER" and count<=1 and not gain>0:
            utility-=.3
        scores[arm]=(utility,"native-common-world-build-preview-plus-economy")
    return scores


def choose(obs,sel,mask,spec,hctx,packet,config=DEFAULT):
    """Deterministic batch of exactly legal ordered macros, with honest evidence types."""
    if not isinstance(config,Config):
        raise TypeError("bootstrap requires exact config")
    counts=packet.validate().zone_counts
    n=len(counts)
    if not n or obs.shape!=(n,8282) or sel.shape!=(n,44) or hctx.shape!=(n,32) or obs.dtype!=np.float32 or sel.dtype!=np.float32 or hctx.dtype!=np.int32 or not np.isfinite(obs).all() or not np.isfinite(sel).all():
        raise ValueError("bootstrap exact public actor arrays differ")
    exact.validate_specs(mask,spec,counts)
    _, marks=exact.hidden_slot_view(packet.history)
    decisions=[]
    for i in range(n):
        scalar=group(obs[i],"scalars")[0]
        hand=group(obs[i],"hand")
        if (not mask[i].any() or not np.isin(scalar[:10],[0,1]).all() or scalar[:10].sum()!=1 or scalar[10]!=int(scalar[10]) or not 0<=scalar[10]<=8
                or not np.array_equal(group(obs[i],"counts")[0,:9],counts[i]) or (hand[:,0]>0).sum()!=counts[i,0]
                or not np.array_equal(marks[i,:exact.WIDTH,0]==1,(hand[:,0]>0)&(hand[:,7]>0))):
            raise ValueError("bootstrap public occupancy, phase or hidden evidence differs")
        public_plays=_masks(packet,i)
        if any(m >= 1<<int(counts[i,0]) or not all(0<=q<=1 for q in v) for m,v in public_plays.items()):
            raise ValueError("bootstrap invalid public play preview")
        a,p=_seed_arm(obs[i],mask[i],spec[i],hctx[i],packet,i)
        root=dict(action=a,picks=p,ante=int(scalar[10]),hctx=hctx[i].tolist(),zone_counts=counts[i].tolist())
        try:
            arms=successor_candidate_arms(root,obs[i],packet.plays[i],packet.values[i],mask[i],spec[i],VMAP,packet,i)
        except CandidateTargetShortage as exc:
            chosen=(a,p)
            shortage=dict(kind=type(exc).__name__,action=exc.action,item=exc.item,requested=exc.requested,limit=exc.limit,
                          lower_bound=getattr(exc,"lower_bound",False))
            decisions.append(Decision(chosen,None,"behavior-only-public-uncertain",(chosen,),(chosen,),None,shortage))
            continue
        if not arms:
            raise ValueError("bootstrap missing legal ordered public candidates")
        scores=(_round_scores if scalar[1] else _build_scores)(obs[i],packet,i,arms,config)
        unknown=tuple(sorted(set(arms)-set(scores)))
        if scores:
            top=max(q[0] for q in scores.values())
            tied=tuple(sorted(a for a,q in scores.items() if abs(q[0]-top)<=config.tie_tol))
            chosen=min(tied,key=lambda q:(NAMES[q[0]] not in EXITS,q))
            value,evidence=scores[chosen]
        else:
            # A genuinely deterministic native macro is safe without a
            # heuristic. Multiple unscored possibilities are a visible gap.
            disposition=exact.decision_disposition(mask[i:i+1],spec[i:i+1],hctx[i:i+1],counts[i:i+1],np.array([a],np.int32),exact.pad_macro(a,p)[None])[0]
            if len(arms)!=1 or not disposition.startswith("deterministic-"):
                # Explicit fixed behavior to continue an actual game, not a
                # quality/effect label for an unscored or unknown alternative.
                chosen,value,evidence,tied=(a,p),None,"behavior-only-public-uncertain",((a,p),)
            else:
                chosen,value,evidence,tied=arms[0],None,"deterministic-native-only",(arms[0],)
        decisions.append(Decision(chosen,value,evidence,tied,unknown,len(arms)))
    actions=np.array([d.arm[0] for d in decisions],np.int32)
    picks=np.stack([exact.pad_macro(*d.arm) for d in decisions])
    exact.decision_disposition(mask,spec,hctx,counts,actions,picks)
    return actions,picks,tuple(decisions)
