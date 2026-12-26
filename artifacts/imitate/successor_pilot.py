"""Bounded qualification-only partial source pilot; no learner admission."""
import argparse
import collections
import contextlib
import hashlib
import json
import math
import sqlite3
import zlib
from pathlib import Path

import numpy as np
from label_journal import encode, sha
from mechanic_terminal_teacher import BASE, atomic, nominate_bootstrap_pilot_root, v3_plan_entries, v3_role_root
from own_terminal_teacher import BootstrapNative
from successor_bootstrap_receipt import (
    KIND_V2,
    SOURCE_SCHEMAS,
    TERMINAL_SCHEMAS,
    policy_module,
    source_stem,
    stages_for,
    terminal_stem,
)
from successor_journal import (
    BOOTSTRAP_SOURCE_COHORT,
    _grade_panel,
    digest,
    reconstruct_report,
    require_bootstrap_approximation,
    require_bootstrap_purpose,
    writer_source_digest,
)

PURPOSE="qualification-pilot-incomplete"
SOURCE_CHECK=None  # exact independently replayed V2 partial source proof; pin only after capture
OBSERVED=15
APPROVED_PLAN_SHA=None  # separate actual label approval


def canonical_progress(start,events,*,moves,outcome):
    """Independent compact actual-native event reduction; never a win proxy."""
    if (type(start) is not list or len(start)!=2 or type(start[0]) is not int or not 0<=start[0]<=8
            or type(start[1]) is not bool or type(events) is not list or len(events)!=len(moves) or not events):
        raise ValueError("pilot progress root/step count differs")
    blinds=highest=bosses=0
    highest=start[0]
    current_clear=False if start[1] else None
    margin=None
    for event in events:
        if type(event) is not list or len(event)!=5:
            raise ValueError("pilot malformed native progress event")
        cleared,boss,ante,same,ratio=event
        if (type(cleared) is not int or cleared<0 or type(ante) is not int or not 0<=ante<=9
                or (boss is not None and (type(boss) is not int or not 0<=boss<=cleared))
                or (cleared==0 and boss!=0) or type(same) is not bool or (same and not start[1])
                or (ratio is not None and (not same or type(ratio) not in (int,float) or not math.isfinite(ratio) or ratio<0))):
            raise ValueError("pilot invalid native progress event")
        blinds+=cleared
        highest=max(highest,ante)
        bosses=None if bosses is None or boss is None else bosses+boss
        if same:
            current_clear=bool(current_clear or cleared)
            if ratio is not None:
                margin=ratio if margin is None else max(margin,ratio)
    if events[-1][2]!=outcome[1] or (outcome[0] and highest<8):
        raise ValueError("pilot terminal/progress outcome differs")
    return dict(start=start,events=events,summary=dict(blinds=blinds,bosses=bosses,highest_ante=highest,current_blind_clear=current_clear,current_blind_score_ratio=margin))


class PilotNative(BootstrapNative):
    """Same checked continuation policy, with actual public progress events."""
    _tracking=False

    def reset(self,requests,reseed,lanes=None):
        active=super().reset(requests,reseed,lanes)
        if self._tracking:
            self._events={int(i):[] for i in np.flatnonzero(active)}
            self._start={int(i):[int(self.buf[0][i,10]),bool(self.buf[0][i,1])] for i in np.flatnonzero(active)}
            self._round={int(i):int(self.buf[0][i,11]) for i in np.flatnonzero(active)}
        return active

    def checked_info(self,active,act,picks,packet):
        on=np.flatnonzero(active)
        before=self.buf[0][on,:19].copy() if self._tracking else None
        info,disp=super().checked_info(active,act,picks,packet)
        if before is not None:
            for k,lane in enumerate(on):
                row=before[k]
                cleared=int(info["blinds"][lane])
                boss=0 if cleared==0 else int(row[18]) if cleared==1 and row[1]==1 and row[18] in (0,1) else None
                same=bool(self._start[lane][1] and row[1]==1 and int(row[11])==self._round[lane])
                ratio=(float(row[15])+float(info["hand_score"][lane]))/float(row[16]) if same and row[16]>0 else None
                self._events[lane].append([cleared,boss,int(info["ante"][lane]),same,ratio])
        return info,disp

    def grade(self,tasks,trace=None,*,evidence_trace,approximation_trace,generation):
        self.completed_progress={}
        self._tracking=True
        moves=collections.defaultdict(list)
        def moved(task,a,p):
            moves[task].append((a,p))
            if trace is not None:
                trace(task,a,p)
        def complete(task,flag):
            # Terminal callback executes synchronously before lane reuse, and
            # the locked task order identifies the just-completed lane below.
            approximation_trace(task,flag)
        self._progress_done={}
        try:
            values=super().grade(tasks,moved,evidence_trace=evidence_trace,approximation_trace=complete,generation=generation)
            if set(self._progress_done)!=set(values):
                raise ValueError("pilot progress terminal coverage differs")
            self.completed_progress={task:canonical_progress(*self._progress_done[task],moves=moves[task],outcome=values[task]) for task in values}
            return values
        finally:
            self._tracking=False

    def _grade_tasks(self,tasks,choose,trace=None,*,terminal_trace=None):
        def terminal(task,lane):
            self._progress_done[task]=(self._start[lane],self._events[lane])
            if terminal_trace is not None:
                terminal_trace(task,lane)
        return super()._grade_tasks(tasks,choose,trace,terminal_trace=terminal)


def source_proof():
    """Rebind the exact previously independently replayed 15-game durable prefix."""
    from harvest_coverage import require_v3_actor_contract
    require_v3_actor_contract()
    if BOOTSTRAP_SOURCE_COHORT is None or SOURCE_CHECK is None:
        raise ValueError("new V2 pilot source replay proof not independently qualified")
    native,policy_sha,base,reserved=BOOTSTRAP_SOURCE_COHORT
    path=BASE/f"{source_stem(native,policy_sha,base)}.sqlite3"
    with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro",uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
            raise ValueError("partial pilot source journal corrupt")
        groups=db.execute("SELECT metadata FROM clean_generation").fetchall()
        if len(groups)!=1:
            raise ValueError("partial pilot source generation differs")
        group=groups[0][0]
        meta=json.loads(group)
        if (meta["purpose"]!="qualification-pilot-source" or meta.get("schema")!=SOURCE_SCHEMAS[KIND_V2] or meta.get("policy_kind")!=KIND_V2 or (meta["native"],meta["policy_receipt"]["policy_sha"],meta["base"],meta["games"])!=BOOTSTRAP_SOURCE_COHORT
                or meta["rng_order"]!="actual-fresh-no-reseed" or meta.get("ranker") is not None):
            raise ValueError("partial pilot source exact provenance differs")
        from successor_actor import native_receipt_fields
        if meta["actor_receipt"]!=native_receipt_fields(native):
            raise ValueError("partial pilot source actor receipt differs")
        module=policy_module(KIND_V2)
        module.validate_identity(native,module.Config(**meta["policy_receipt"]["configuration"]),meta["policy_receipt"])
        stamps=[]
        episodes=[]
        for deck,seed,blob in db.execute("SELECT deck,seed,payload FROM games WHERE run=? ORDER BY seed,deck",(group,)):
            raw=zlib.decompress(blob)
            ep=json.loads(raw)
            if ep["seed"]!=seed or ep["deck"]!=deck or ep.get("policy_kind")!=KIND_V2 or not ep["outcome"]["terminated"] or ep["outcome"]["truncated"] or ep["approximate_rng_order"] is not False:
                raise ValueError("partial pilot source payload differs")
            stamps.append((deck,seed,hashlib.sha256(raw).hexdigest()))
            episodes.append(ep)
    exact=hashlib.sha256(json.dumps(stamps,separators=(",",":")).encode()).hexdigest()
    if len(episodes)!=OBSERVED or exact!=SOURCE_CHECK or [ep["seed"] for ep in episodes]!=list(range(base,base+OBSERVED)):
        raise ValueError("partial pilot source verified prefix differs")
    proof=dict(schema="successor-partial-pilot-source-v1",purpose=PURPOSE,observed=OBSERVED,reserved=reserved,base=base,native=native,
               policy_receipt=meta["policy_receipt"],actor_receipt=meta["actor_receipt"],source_payload_sha=exact,
               source_journal=path.name,source_journal_sha=sha(path),source_meta=meta,source_stamps=stamps,full_coverage=False)
    return json.loads(encode(proof)),episodes


def plan_identity(plan,proof,slots):
    return dict(schema=TERMINAL_SCHEMAS[KIND_V2],purpose=PURPOSE,policy_kind=KIND_V2,native=proof["native"],policy_sha=proof["policy_receipt"]["policy_sha"],
                source_policy_sha=proof["policy_receipt"]["policy_sha"],source_base=proof["base"],source_games=proof["reserved"],
                source_observed=proof["observed"],source_subset_sha=digest(proof),actor_receipt_sha=digest(proof["actor_receipt"]),
                policy_receipt_sha=digest(proof["policy_receipt"]),writer_sha=writer_source_digest(),plan_sha=digest(plan),
                roots_sha=digest([e["root"] for e in plan["roots"]]),role=plan["source_role"],stages=plan["stages"],discovery=8,confirmation=24,
                precision="cpu-public-fp32",slots=slots,progress_schema="actual-blind-progress-v1")


def prepare(slots):
    proof,episodes=source_proof()
    for role in ("fatal","build"):
        selected=[]
        gaps={}
        for horizon in ("early","investment"):
            candidates=[r for ep in episodes if ep["split"]=="train" and ep["role"]==role and ep["horizon"]==horizon for r in ep["roots"] if v3_role_root(ep,r) and not r["disposition"].startswith("deterministic-")]
            # Public root identity only; eventual outcomes explicitly absent.
            candidates.sort(key=lambda r:digest([r["script"],r["fingerprint"],r["action"],r["picks"]]))
            shortages=collections.Counter()
            for root in candidates:
                entry,reason=nominate_bootstrap_pilot_root(root,proof["actor_receipt"],max_arms=8)
                if entry is not None:
                    selected.append(entry)
                    break
                shortages[reason]+=1
            gaps[horizon]=dict(eligible=len(candidates),shortages=dict(shortages),selected=bool(selected and selected[-1]["root"] in candidates))
        if not selected:
            print(json.dumps(dict(role=role,gaps=gaps,roots=0)),flush=True)
            continue
        plan=dict(schema="successor-partial-pilot-plan-v1",purpose=PURPOSE,coverage_version=3,continuation=KIND_V2,ranker_sha=None,
                  policy_sha=proof["policy_receipt"]["policy_sha"],source_role=role,stages=list(stages_for(PURPOSE,KIND_V2)[role]),
                  source_proof=proof,roots=selected,gaps=gaps)
        plan=json.loads(encode(plan))
        identity=plan_identity(plan,proof,slots)
        path=BASE/f"{terminal_stem(identity)}.plan.json"
        if path.exists() and json.loads(path.read_bytes())!=plan:
            raise ValueError("partial pilot immutable plan differs")
        if not path.exists():
            atomic(path,plan)
        print(json.dumps(dict(role=role,path=path.name,plan_sha=digest(plan),proof_sha=digest(proof),gaps=gaps,
              roots=[dict(deck=e["root"]["deck"],seed=e["root"]["seed"],ante=e["root"]["ante"],family=e["root"]["family"],fingerprint=e["root"]["fingerprint"],actions=e["actions"]) for e in plan["roots"]])),flush=True)


def paired_progress_labels(row):
    """Independent confirmation: primary wins, strictly guarded both-loss progress, else control."""
    from itertools import combinations

    from successor_journal import _confidence, paired_terminal

    out=[]
    for i,j in combinations(range(len(row["confirmation_actions"])),2):
        x,y=row["confirmation"][i],row["confirmation"][j]
        g,h,n,w=paired_terminal(x,y)
        detail=dict(first=row["confirmation_actions"][i],second=row["confirmation_actions"][j],wins_g=g,wins_h=h,worlds=n,win_weight=w)
        if g+h:
            out.append(dict(detail,tier="win-preference" if w else "control",progress_aux=None))
            continue
        p,q=row["confirmation_progress"][i],row["confirmation_progress"][j]
        better=worse=comparable=0
        both_losses=sum(not a[0] and not b[0] for a,b in zip(x,y,strict=True))
        for a,b,ap,bp in zip(x,y,p,q,strict=True):
            if a[0] or b[0] or ap["bosses"] is None or bp["bosses"] is None:
                continue
            comparable+=1
            ka=(ap["bosses"],ap["highest_ante"])
            kb=(bp["bosses"],bp["highest_ante"])
            better+=kb>ka
            worse+=ka>kb
        # Missing boss attribution is not random; never promote from a selective subset.
        complete=comparable==both_losses
        weight=_confidence(better,worse,24) if complete else 0.
        out.append(dict(detail,tier="progress-aux" if weight else "control",progress_aux=dict(g=better,h=worse,comparable_both_losses=comparable,both_losses=both_losses,complete=complete,weight=weight)))
    return out


def grade(path,slots):
    require_bootstrap_purpose(PURPOSE)
    proof,episodes=source_proof()
    plan=json.loads(path.read_bytes())
    if APPROVED_PLAN_SHA is None or digest(plan)!=APPROVED_PLAN_SHA or plan["source_proof"]!=proof or plan["purpose"]!=PURPOSE or not 1<=len(plan["roots"])<=2 or any(not 2<=len(e["actions"])<=8 for e in plan["roots"]) or sum(len(e["actions"]) for e in plan["roots"])>8:
        raise ValueError("partial pilot plan/source or bounded scope differs")
    identity=plan_identity(plan,proof,slots)
    require_bootstrap_approximation(identity)
    stem=terminal_stem(identity)
    if path.resolve()!=(BASE/f"{stem}.plan.json").resolve():
        raise ValueError("partial pilot canonical plan path differs")
    rows=[e["root"] for e in plan["roots"]]
    ep_by_seed={ep["seed"]:ep for ep in episodes}
    for root in rows:
        ep=ep_by_seed[root["seed"]]
        if ep["split"]!="train" or ep["role"]!=identity["role"] or not v3_role_root(ep,root) or root not in ep["roots"]:
            raise ValueError("partial pilot root not exact eligible TRAIN source")
    policy=proof["policy_receipt"]
    native=PilotNative(rows,slots,receipt=proof["actor_receipt"],policy_receipt=policy,episodes=[ep_by_seed[r["seed"]] for r in rows],config=policy_module(KIND_V2).Config(**policy["configuration"]))
    try:
        if encode(v3_plan_entries(native,identity["role"]))!=encode(plan["roots"]):
            raise ValueError("partial pilot immutable catalog differs")
        journal=BASE/f"{stem}.sqlite3"
        for phase in ("discovery","confirm"):
            _grade_panel(native,None,plan,identity,journal,phase,"cpu")
        with contextlib.closing(sqlite3.connect(f"file:{journal}?mode=ro",uri=True)) as db:
            if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
                raise ValueError("partial pilot terminal journal integrity differs")
            report=reconstruct_report(db,plan,identity)
        for row in report["roots"]:
            row["independent_pair_labels"]=paired_progress_labels(row)
        report.update(purpose=PURPOSE,training_admitted=False,full_coverage=False)
        atomic(BASE/f"{stem}.json",report)
        print(json.dumps(dict(purpose=PURPOSE,roots=len(rows),arms=sum(len(e["actions"]) for e in plan["roots"]),report=stem+".json",receipt=report["successor_receipt"])),flush=True)
    finally:
        native.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--grade",type=Path)
    p.add_argument("--slots",type=int,default=8)
    a=p.parse_args()
    if a.prepare==bool(a.grade) or not 1<=a.slots<=8:
        p.error("choose prepare or exact grade, at most eight slots")
    prepare(a.slots) if a.prepare else grade(a.grade,a.slots)
