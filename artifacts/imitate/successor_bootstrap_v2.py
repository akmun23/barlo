"""Own nonlearning teacher v2. Public capacity previews plus explicit priors.

Scores rank behavior for future simulations, *never* terminal labels. V1 is
immutable for replaying already committed source cohorts; this policy receipt
binds that exact common code, the new policy source and the actor schema.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import successor_actor as exact
import successor_bootstrap_teacher as v1
from label_journal import encode
from mechanic_coverage_audit import INV, SETS, family, group
from nebula_loss_shop_teacher import BUILD_ZONES, public_build_item
from successor_mechanic_candidates import VMAP, CandidateTargetShortage, successor_candidate_arms

KIND = "native-bootstrap-v2"
NAMES = v1.NAMES
SCALING = SETS["scaling_play"] | SETS["scaling_discard"] | SETS["scaling_shop"]
PLANETS = set(v1.PLANET_HAND) | {"c_black_hole"}


@dataclass(frozen=True)
class Config:
    common: v1.Config = v1.DEFAULT
    min_purchase_cash: float = 4.
    meaningful_gain: float = .15
    spread_penalty: float = .025
    interest_penalty: float = .035

    def __post_init__(self):
        if type(self.common) is dict:
            object.__setattr__(self,"common",v1.Config(**self.common))
        if type(self.common) is not v1.Config or any(
            type(x) not in (int, float) or not np.isfinite(x) or x <= 0
            for x in (self.min_purchase_cash, self.meaningful_gain, self.spread_penalty, self.interest_penalty)
        ):
            raise ValueError("invalid bootstrap-v2 configuration")


DEFAULT = Config()


def identity(native_sha, config=DEFAULT):
    if type(config) is not Config:
        raise TypeError("bootstrap-v2 requires exact config")
    result = dict(policy_kind=KIND, native=native_sha, actor_contract=exact.VERSION,
                  actor_code_sha=exact.actor_code_sha(), action_table_sha=exact.ACTION_TABLE_SHA,
                  context_schema=exact.context_schema(), configuration=asdict(config),
                  shared_code_sha=v1.identity(native_sha, config.common)["source_sha"],
                  dispatch_code_sha=sha256(Path(__file__).with_name("successor_bootstrap_receipt.py").read_bytes()).hexdigest(),
                  source_sha=sha256(Path(__file__).read_bytes()).hexdigest())
    result["policy_sha"] = sha256(encode(result).encode()).hexdigest()
    return result


record_selection=v1.record_selection


def validate_identity(native_sha, config, receipt):
    if type(receipt) is not dict or encode(receipt) != encode(identity(native_sha, config)):
        raise ValueError("bootstrap-v2 exact native/code/config policy identity differs")


def _composition(obs):
    # Native deck is a public multiset of unseen cards, including concealed
    # hand/discard. Add only shown hand cards, not latent IDs.
    rows = []
    for zone in ("deck", "hand"):
        x = group(obs, zone)
        rows.extend(x[(x[:, 0] > 0) & (x[:, 7] == 0) & (x[:, 29] == 1)])
    if not rows:
        return {}
    cards = np.asarray(rows)
    ranks = np.unique(cards[:,2], return_counts=True)[1]
    suits = cards[:,25:29].sum(0)
    n = len(cards)
    pair = float(np.sum(ranks*(ranks-1))/max(1,n*(n-1)))
    suit = float(max(suits, default=0)/n)
    # Structural priors, not exact probability of a draw, score or win.
    return {"High Card": .12, "Pair": min(1.,4*pair), "Two Pair": min(1.,3*pair),
            "Three of a Kind": min(1.,2*pair), "Four of a Kind": min(1.,pair),
            "Full House": min(1.,2*pair), "Flush": suit, "Straight": .12,
            "Straight Flush": .12*suit, "Flush House": pair*suit,
            "Five of a Kind": pair, "Flush Five": pair*suit}


def _planet_prior(obs, item, composition):
    if item == "c_black_hole":
        return .25
    usage = v1._planet_signal(obs, item)
    structural = composition.get(v1.PLANET_HAND[item], 0.)
    # Every legal, target-free free Planet improves a hand level. Usage
    # distinguishes relevant upgrades; unseen deck composition is only a prior.
    return .08 + .20*(usage if usage is not None else structural) + .05*structural


def _interest(cash, after, cap, rate, cfg):
    def buckets(x):
        return int(min(max(x,0.),max(cap,0.))//5)
    return cfg.interest_penalty*rate*(buckets(cash)-buckets(after))


def _build_scores(obs, packet, row, arms, cfg):
    g = packet.glob[row]
    s = group(obs, "scalars")[0]
    resource = exact.context_view(packet.history, "resource_context")[row]
    cash, ante, cap = float(s[12]), int(s[10]), float(s[24])
    count, limit = int(packet.zone_counts[row,1]), int(s[21])
    capacity = g[7] == 1
    weak = not capacity or g[10] < .95 or g[9] < 1.
    safe = capacity and min(g[9],g[12]) >= cfg.common.skip_ratio and min(g[10],g[13]) >= cfg.common.skip_clear
    need = 1. if weak else .45
    composition = _composition(obs)
    scores = {}
    sales = []
    unaffordable = []

    def expense(cost, sell=0.):
        return (cfg.common.price_penalty*cost + cfg.spread_penalty*max(0.,cost-sell)
                + _interest(cash,cash-cost,cap,float(s[41]),cfg))

    # Public offered shop rows, even when unaffordable and thus not legal BUY.
    for i,card in enumerate(group(obs,"shop")):
        if not card[0] or card[7]:
            continue
        key = INV["center"].get(int(card[1]),"unknown")
        q = packet.items[row,v1.ITEM_OFFSETS["shop"]+i]
        price = float(card[9])
        if (key.startswith("j_") and capacity and q[3]==1
                and q[0]+cfg.common.clear_weight*(q[2]-g[10])>=cfg.meaningful_gain):
            unaffordable.append(price)

    for arm in arms:
        a,p = arm
        name,verb = NAMES[a],family(NAMES[a])
        if name in v1.EXITS:
            scores[arm]=(0.,"ordinary-native-advance")
            continue
        if verb not in BUILD_ZONES:
            continue
        item,card = public_build_item(obs,a)
        if card is None or item in (None,"unknown") or card[7] or p or (verb=="USE_CONS" and card[6]):
            continue
        acquire = verb in ("BUY","BUY_USE","REDEEM","OPEN")
        cost = float(card[9]) if acquire else 0.
        price = expense(cost,float(card[10])) if acquire else 0.
        offset = v1.ITEM_OFFSETS.get(BUILD_ZONES[verb])
        preview = packet.items[row,offset+int(name.rsplit("_",1)[1])] if offset is not None else None
        known = capacity and preview is not None and preview[3]==1
        gain,ratio,clear = map(float,preview[:3]) if known else (0.,0.,0.)
        benefit = gain+cfg.common.clear_weight*(clear-float(g[10])) if known else 0.
        if verb.startswith("SELL"):
            sales.append((arm,item,card,known and verb=="SELL_JOKER",gain,ratio,clear,benefit))
            continue
        if verb=="OPEN":
            # Booster type/cost are known, contents are not. Invest when
            # resources and build weakness justify the expected opportunity.
            prior = (.70*need if "buffoon" in item and count<limit else
                     .45*need if "celestial" in item else
                     .36*need if "arcana" in item else
                     .26*need if "standard" in item else
                     .33*need if "spectral" in item else 0.)
            if prior>0 and cash>=cost:
                scores[arm]=(prior-price,"heuristic-public-pack-opportunity")
            continue
        if verb=="BUY" and item.startswith("c_") and item!="c_base":
            # Native shop-consumable preview models immediate use, not storage.
            # Do not let storage get the same improvement and win by ID tie.
            if item in PLANETS:
                scores[arm]=(.25*_planet_prior(obs,item,composition)-price,
                             "heuristic-planet-storage-option")
            continue
        if item in PLANETS and verb in ("PICK","USE_CONS","BUY_USE"):
            intrinsic = _planet_prior(obs,item,composition)
            # Negative/unknown sampled immediate preview cannot erase a free
            # permanent level increase. Paid use still needs to justify cost.
            scores[arm]=(intrinsic+max(0.,benefit)-price,
                         "heuristic-permanent-level-plus-native-capacity" if known else
                         "heuristic-permanent-level")
            continue
        if not known:
            continue
        utility=benefit-price
        if item in SETS["economy"] and ante<=4:
            utility+=.14
        if item in SCALING and ante<=4:
            utility+=.10
        if card[13]:
            utility-=.15
        if card[12]>0:
            utility-=.1/max(float(card[12]),1.)
        if verb=="BUY" and item.startswith("j_") and count==0:
            utility+=.20*need
        scores[arm]=(utility,"native-common-world-build-preview-plus-economy")

    for arm,item,card,known,gain,ratio,clear,benefit in sales:
        proceeds=float(card[10])
        # Exact native improvement is distinct from money received. Do not
        # churn positive/scaling engines simply for the price of their sale.
        robust = known and gain>=cfg.meaningful_gain and ratio>=g[9] and clear>=g[10]
        viable_replacement = (count>=limit>0 and any(cash+proceeds>=p for p in unaffordable))
        enables = any(cash < p <= cash+proceeds for p in unaffordable)
        # Preserve positive engine unless actual capacity improves, or the
        # lossless sale makes a publicly meaningful replacement affordable.
        if item in SCALING and not (robust and clear>g[10]):
            continue
        if robust:
            scores[arm]=(benefit,"native-robust-build-removal")
        elif known and gain>=-.02 and clear>=g[10] and (enables or viable_replacement):
            scores[arm]=(.10+max(0.,benefit),"heuristic-public-replacement-liquidity")
        elif item in PLANETS and v1._planet_signal(obs,item)==0 and enables:
            scores[arm]=(.06,"heuristic-unused-planet-enables-purchase")

    for arm in arms:
        name=NAMES[arm[0]]
        if name=="REROLL":
            cost=0. if s[39]>0 else float(resource[13])
            affordable=cash-cost>=cfg.min_purchase_cash
            opportunity=max((x[0] for a,x in scores.items() if family(NAMES[a[0]]) in ("BUY","BUY_USE","OPEN","REDEEM")),default=0.)
            # Shop odds are only an opportunity heuristic, not independent
            # actual draws or a guarantee of any specific Joker.
            slots=int(resource[14])
            chance=1-(1-float(resource[7]))**slots
            if weak and affordable and chance>0 and opportunity<cfg.meaningful_gain:
                scores[arm]=(.50*chance*need-expense(cost),"heuristic-affordable-weak-shop-reroll")
        elif name=="SKIP_BLIND" and safe:
            slot=int(s[26])-1
            if not 0<=slot<2:
                continue
            tag=INV["tag"].get(int(group(obs,"blind_tags")[0,slot]))
            from antezero_agent.env import ROUND_CTX_FEATURES
            payout=float(group(obs,"round_ctx")[0,ROUND_CTX_FEATURES.index(("dollars_small","dollars_big")[slot])])
            prior={"tag_investment":.50,"tag_coupon":.45,"tag_double":.36}.get(tag,0.)
            if tag=="tag_orbital":
                offered=exact.context_view(packet.history,"tags")[row,slot*12:(slot+1)*12]
                played=group(obs,"hand_levels")[:,3]
                if offered.sum()==1 and played.sum()>0:
                    prior=.5*float(offered@played)/float(played.sum())
            if prior>0:
                scores[arm]=(prior-cfg.common.price_penalty*max(0.,payout)-.18,
                             "heuristic-safe-skip-tag-versus-shop-payout")
    return scores


def _round_scores(obs, packet, row, arms, cfg):
    scores=v1._round_scores(obs,packet,row,arms,cfg.common)
    values=v1._masks(packet,row)
    for arm in arms:
        a,p=arm
        if a not in (exact.JOKER_ACTION,exact.HAND_ACTION):
            continue
        scores.pop(arm,None)
        selector=exact.JOKER_SELECTOR if a==exact.JOKER_ACTION else exact.HAND_SELECTOR
        for k in np.flatnonzero(packet.order_valid[row] & (packet.order_selector[row]==selector)):
            q=tuple(int(x) for x in packet.order_picks[row,k] if x>=0)
            m=int(packet.order_masks[row,k])
            gain,clear,worst,cash,loss,std=map(float,packet.order_features[row,k])
            if q==p and m in values and loss<=0 and worst>=0 and (gain>0 or clear>0):
                value=v1._play_value(values[m],cfg.common)+gain+cfg.common.clear_weight*clear+.03*cash-.1*std-.01
                if arm not in scores or value>scores[arm][0]:
                    scores[arm]=(value,"native-robust-common-world-order-preview")
    return scores

# Keep identical admission and exact legal selection orchestration to V1,
# while the policy scorer is distinct. No monkeypatch/mutable global dispatch.
def choose(obs,sel,mask,spec,hctx,packet,config=DEFAULT):
    """Deterministic batch of exactly legal ordered macros, with honest evidence types."""
    if type(config) is not Config:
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
        public_plays=v1._masks(packet,i)
        if any(m >= 1<<int(counts[i,0]) or not all(0<=q<=1 for q in v) for m,v in public_plays.items()):
            raise ValueError("bootstrap invalid public play preview")
        a,p=v1._seed_arm(obs[i],mask[i],spec[i],hctx[i],packet,i)
        root=dict(action=a,picks=p,ante=int(scalar[10]),hctx=hctx[i].tolist(),zone_counts=counts[i].tolist())
        try:
            arms=successor_candidate_arms(root,obs[i],packet.plays[i],packet.values[i],mask[i],spec[i],VMAP,packet,i)
        except CandidateTargetShortage as exc:
            chosen=(a,p)
            shortage=dict(kind=type(exc).__name__,action=exc.action,item=exc.item,requested=exc.requested,limit=exc.limit,
                          lower_bound=getattr(exc,"lower_bound",False))
            decisions.append(v1.Decision(chosen,None,"behavior-only-public-uncertain",(chosen,),(chosen,),None,shortage))
            continue
        if not arms:
            raise ValueError("bootstrap missing legal ordered public candidates")
        scores=(_round_scores if scalar[1] else _build_scores)(obs[i],packet,i,arms,config)
        unknown=tuple(sorted(set(arms)-set(scores)))
        if scores:
            top=max(q[0] for q in scores.values())
            tied=tuple(sorted(a for a,q in scores.items() if abs(q[0]-top)<=config.common.tie_tol))
            chosen=min(tied,key=lambda q:(NAMES[q[0]] not in v1.EXITS,q))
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
        decisions.append(v1.Decision(chosen,value,evidence,tied,unknown,len(arms)))
    actions=np.array([d.arm[0] for d in decisions],np.int32)
    picks=np.stack([exact.pad_macro(*d.arm) for d in decisions])
    exact.decision_disposition(mask,spec,hctx,counts,actions,picks)
    return actions,picks,tuple(decisions)
