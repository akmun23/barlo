"""Dormant strict successor terminal journal and learner receipt bridge.

Distinct from historical prepared-2/3 journals. No actual generation admitted
until the successor actor/native/source gate and exact model are qualified.
No external labels, inferred hidden identities or score-as-win evidence.
"""
import fcntl
import gzip
import itertools
import json
import math
import sqlite3
import time
from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from label_journal import Journal, encode, sha, task_hash
from mechanic_evidence import verified_comparisons
from mechanic_requirements import Stage, source
from own_terminal_teacher import worlds

SCHEMA = "successor-terminal-v3-exact"
# No bootstrap source can be admitted before fresh disjoint reservation.
BOOTSTRAP_SOURCE_COHORT = None  # new V2 exact pin after native proof
# Exact independent distributional qualification must pin this native before labels.
BOOTSTRAP_APPROXIMATION_NATIVE = None
# Root-approved explicit work scope; actor qualification alone never starts a corpus.
BOOTSTRAP_APPROVED_PURPOSES=frozenset()
ACTIVE_BOOTSTRAP_KIND=None  # independently qualified V2 policy only after native proof
PILOT_RESERVED_BASE=80400001200
PILOT_RESERVED_GAMES=600
PILOT_SOURCE_LIMIT=15


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def ordered_arm(value):
    from successor_actor import pad_macro
    if not isinstance(value,(tuple,list)) or len(value)!=2 or type(value[0]) is not int or not isinstance(value[1],(tuple,list)) or any(type(p) is not int for p in value[1]):
        raise ValueError("successor terminal exact ordered macro required")
    arm=value[0],tuple(value[1])
    pad_macro(*arm)
    return arm


def _ordered_plan_arms(plan):
    if plan.get("coverage_version")!=3:
        raise ValueError("successor terminal coverage version differs")
    rows=[entry["root"] for entry in plan["roots"]]
    arms={i:tuple(ordered_arm(a) for a in entry["actions"]) for i,entry in enumerate(plan["roots"])}
    if not rows or len({source(r["script"])[0] for r in rows})!=len(rows) or len({tuple(r["fingerprint"]) for r in rows})!=len(rows):
        raise ValueError("successor terminal missing/duplicate source lineage")
    for i,rr in enumerate(rows):
        aa=arms[i]
        if len(aa)<2 or len(set(aa))!=len(aa) or aa[0]!=ordered_arm((rr["action"],rr["picks"])):
            raise ValueError("successor terminal exact incumbent/comparison differs")
    return rows,arms


def plan_arms(plan):
    if plan.get("continuation")!="exact-successor-actor" or "ranker_sha" not in plan or plan["ranker_sha"] is not None:
        raise ValueError("successor terminal continuation/source differs")
    return _ordered_plan_arms(plan)


def writer_source_digest():
    """Immutable implementation identity, not only model or task count."""
    here=Path(__file__).parent
    names=("successor_journal.py","own_terminal_teacher.py","successor_actor.py","label_journal.py","mechanic_terminal_teacher.py",
           "mechanic_evidence.py","mechanic_event_evidence.py","mechanic_economy_evidence.py","mechanic_economy_suffix.py","mechanic_deck_evidence.py","mechanic_requirements.py",
           "successor_bootstrap_receipt.py","successor_bootstrap_teacher.py","own_unified_preferences.py","harvest_coverage.py","successor_prefix.py","successor_pilot.py","successor_bootstrap_v2.py")
    return digest([(name,sha(here/name)) for name in names])


def generation_identity(plan_bytes,actor_receipt,*,native_sha,model_sha,device,slots):
    """Canonical structural identity; actual admission requires verified native below."""
    from mechanic_terminal_teacher import V3_ROLE_STAGES
    from successor_actor import native_receipt_fields
    plan=json.loads(plan_bytes)
    rows,_=plan_arms(plan)
    if (device not in ("cpu","cuda") or type(slots) is not int or slots<=0 or type(actor_receipt) is not dict
            or actor_receipt!=native_receipt_fields(native_sha)
            or plan.get("model_sha")!=model_sha or plan.get("wheel_sha")!=native_sha or tuple(plan.get("stages",()))!=V3_ROLE_STAGES.get(plan.get("source_role"))):
        raise ValueError("successor terminal exact actor/native/model/stage identity differs")
    for name in (native_sha,model_sha,plan.get("source_sha"),plan.get("source_manifest_sha")):
        if not isinstance(name,str) or len(name)!=64 or set(name)-set("0123456789abcdef"):
            raise ValueError("successor terminal SHA identity invalid")
    return dict(schema=SCHEMA,plan_sha=sha256(plan_bytes).hexdigest(),roots_sha=digest(rows),source_manifest_sha=plan["source_manifest_sha"],source_sha=plan["source_sha"],
                native=native_sha,model=model_sha,ranker=None,actor_receipt_sha=digest(actor_receipt),writer_sha=writer_source_digest(),
                role=plan["source_role"],stages=plan["stages"],discovery=8,confirmation=24,precision=f"{device}-fp32",slots=slots,torch_threads=2,native_threads=2 if device=="cpu" else 6)


def _bootstrap(identity):
    from successor_bootstrap_receipt import TERMINAL_SCHEMAS
    if identity.get("schema") in TERMINAL_SCHEMAS.values():
        if identity.get("schema")!=TERMINAL_SCHEMAS.get(identity.get("policy_kind")):
            raise ValueError("successor terminal policy/schema differs")
        return True
    if identity.get("schema")!=SCHEMA:
        raise ValueError("unknown successor terminal policy kind")
    return False


def stem_for(identity):
    if _bootstrap(identity):
        from successor_bootstrap_receipt import terminal_stem
        return terminal_stem(identity)
    return f"successor_v3_{identity['native'][:16]}_{identity['role']}"


def _identity_arms(plan,identity):
    if _bootstrap(identity):
        if plan.get("continuation")!=identity["policy_kind"] or plan.get("policy_sha")!=identity["policy_sha"] or "model_sha" in plan:
            raise ValueError("successor bootstrap plan/policy kind differs")
        return _ordered_plan_arms(plan)
    return plan_arms(plan)


def panel_identity(plan,identity,phase):
    """Shared future writer/reader signature, using the existing durable Journal."""
    rows,arms=_identity_arms(plan,identity)
    if phase not in ("discovery","confirm") or digest(rows)!=identity["roots_sha"] or plan["stages"]!=identity["stages"]:
        raise ValueError("successor terminal panel identity differs")
    stage,count=(identity["stages"][0],8) if phase=="discovery" else (identity["stages"][1],24)
    tasks=[(i,a,seed) for i in range(len(rows)) for a in arms[i] for seed in worlds(i,stage,count)]
    meta=dict(schema=identity["schema"],generation=identity,phase=phase,tasks=task_hash(tasks,rows),method="native-bootstrap-grade" if _bootstrap(identity) else "grade")
    name=f"{stem_for(identity)}-{phase}"
    return name,encode(meta),tasks


def terminal_value(value):
    if (not isinstance(value,list) or len(value)!=2 or type(value[0]) is not bool or type(value[1]) is not int or not 0<=value[1]<=9):
        raise ValueError("successor terminal value must be actual won/raw ante, never missing, score or truncated")
    return value


def _panel(db,plan,identity,phase):
    name,meta,tasks=panel_identity(plan,identity,phase)
    exact=name+":"+sha256(meta.encode()).hexdigest()[:20]
    runs=[(k,v) for k,v in db.execute("SELECT name,metadata FROM runs") if k.startswith(name+":")]
    if runs!=[(exact,meta)]:
        raise ValueError("successor terminal missing/conflicting journal generation")
    raw=list(db.execute("SELECT task,value FROM results WHERE name=?",(exact,)))
    bank=dict(raw)
    keys=[encode(t) for t in tasks]
    if len(bank)!=len(raw) or len(keys)!=len(set(keys)) or set(bank)!=set(keys):
        raise ValueError("successor terminal missing/duplicate/extra ordered tasks")
    values={t:terminal_value(json.loads(bank[k])) for t,k in zip(tasks,keys,strict=True)}
    # Durable content digest covers every ordered task + actual terminal value.
    bound=[(k,values[t]) for t,k in zip(tasks,keys,strict=True)]
    if _bootstrap(identity):
        from successor_bootstrap_receipt import verify_persisted_decision_receipt
        receipts=_decision_bank(db,exact)
        if set(receipts)!=set(keys):
            raise ValueError("bootstrap missing/extra ordered continuation receipts")
        traces=[verify_persisted_decision_receipt(json.loads(receipts[k][0]),t,values[t],approximate=receipts[k][1],progress_required=identity.get("progress_schema")=="actual-blind-progress-v1") for t,k in zip(tasks,keys,strict=True)]
        bound=[(row,trace) for row,trace in zip(bound,traces,strict=True)]
    approximation={t:receipts[k][1] for t,k in zip(tasks,keys,strict=True)} if _bootstrap(identity) else None
    progress={t:trace["progress"]["summary"] for t,trace in zip(tasks,traces,strict=True)} if identity.get("progress_schema")=="actual-blind-progress-v1" else None
    return values,digest([meta,bound]),approximation,progress


def _expected_runs(plan,identity):
    out={}
    for phase in ("discovery","confirm"):
        prefix,meta,_=panel_identity(plan,identity,phase)
        out[prefix+":"+sha256(meta.encode()).hexdigest()[:20]]=meta
    return out


def reconstruct_report(db,plan,identity):
    """Exact report reconstruction for the shared future terminal writer."""
    expected=_expected_runs(plan,identity)
    if dict(db.execute("SELECT name,metadata FROM runs"))!=expected or {name for name, in db.execute("SELECT DISTINCT name FROM results")}!=set(expected):
        raise ValueError("successor terminal journal contains other or missing generations")
    decisions=_decision_bank(db)
    results=set(db.execute("SELECT name,task FROM results"))
    if (_bootstrap(identity) and set(decisions)!=results) or (not _bootstrap(identity) and decisions):
        raise ValueError("successor terminal decision receipt generation mismatch")
    rows,arms=_identity_arms(plan,identity)
    d,dh,da,dp=_panel(db,plan,identity,"discovery")
    c,ch,ca,cp=_panel(db,plan,identity,"confirm")
    records=[]
    for i,r in enumerate(rows):
        dw,cw=worlds(i,identity["stages"][0],8),worlds(i,identity["stages"][1],24)
        if set(dw)&set(cw) or len(set(dw))!=8 or len(set(cw))!=24:
            raise ValueError("successor terminal independent panel namespace differs")
        aa=arms[i]
        record=dict(root_index=i,root=r,actions=aa,seeds=dw,discovery=[[d[i,a,w] for w in dw] for a in aa],
                    confirmation_actions=aa,confirmation_seeds=cw,confirmation=[[c[i,a,w] for w in cw] for a in aa])
        if da is not None:
            record.update(discovery_approximate_rng_order=[[da[i,a,w] for w in dw] for a in aa],confirmation_approximate_rng_order=[[ca[i,a,w] for w in cw] for a in aa])
        if dp is not None:
            record.update(discovery_progress=[[dp[i,a,w] for w in dw] for a in aa],confirmation_progress=[[cp[i,a,w] for w in cw] for a in aa])
        records.append(record)
    return json.loads(encode(dict(roots=records,successor_receipt=dict(generation=identity,discovery_sha=dh,confirmation_sha=ch))))


def _confidence(g,h,n):
    if any(type(x) is not int for x in (g,h,n)) or n!=24 or min(g,h)<0 or g+h>n:
        raise ValueError("successor invalid paired outcome counts")
    discordant=g+h
    p=sum(math.comb(discordant,k) for k in range(max(g,h),discordant+1))/2**discordant if discordant else 1.
    return abs(g-h)/n*max(0.,1-2*p)


def paired_terminal(x,y):
    """Exact independent 24-world confirmation, signed terminal win confidence."""
    if len(x)!=24 or len(y)!=24:
        raise ValueError("successor terminal comparison missing confirmation worlds")
    g=h=0
    for a,b in zip(x,y,strict=True):
        terminal_value(a)
        terminal_value(b)
        g+=bool(b[0] and not a[0])
        h+=bool(a[0] and not b[0])
    return g,h,24,_confidence(g,h,24)


def signed_rows(report,identity):
    """Every exact unordered arm pair retained, order within an arm immutable."""
    stem=stem_for(identity)
    tag=f"verified:{identity['precision']}:{identity['native']}"
    roots,pref,controls=[],[],[]
    for i,entry in enumerate(report["roots"]):
        root=entry["root"]
        aa=tuple(ordered_arm(x) for x in entry["confirmation_actions"])
        if entry["root_index"]!=i or tuple(ordered_arm(x) for x in entry["actions"])!=aa or len(set(aa))!=len(aa) or len(entry["confirmation"])!=len(aa):
            raise ValueError("successor terminal ordered report mismatch")
        roots.append(root)
        for a,b in itertools.combinations(range(len(aa)),2):
            g,h,n,w=paired_terminal(entry["confirmation"][a],entry["confirmation"][b])
            pref.append((i,aa[a],aa[b],w,stem,tag,g,h,n))
        if not _bootstrap(identity) and root["outcome"]["won"]:
            controls.append((i,aa[0]))
    return roots,pref,[],controls


def reader_edge_weights(roots,pref):
    """Train-only exact edge weights, retain absolute confidence and root arity.

    This is the future learner input specification, not proof the learner
    has accepted/used these weights or a trained-model gain.
    Zero-confidence controls remain in pref, never claim directional weight.
    """
    per={i:0 for i in range(len(roots))}
    arms={i:set() for i in per}
    seen=set()
    for i,a,b,w,stem,tag,g,h,n in pref:
        key=i,tuple(sorted((a,b)))
        if i not in per or a==b or key in seen or not math.isfinite(w) or w!=_confidence(g,h,n):
            raise ValueError("successor duplicate/invalid retained edge")
        ordered_arm(a)
        ordered_arm(b)
        seen.add(key)
        per[i]+=1
        arms[i].update((a,b))
    if any(k==0 or k!=len(arms[i])*(len(arms[i])-1)//2 for i,k in per.items()):
        raise ValueError("successor reader missing complete retained comparison graph")
    return {(i,tuple(sorted((a,b)))):w/per[i] for i,a,b,w,*_ in pref if source(roots[i]["script"])[1]=="train" and w>0}


@dataclass(frozen=True)
class SuccessorReaderReceipt:
    model: object
    rows: object
    train_edges: dict
    mechanic_evidence: tuple
    identity: dict



def require_aggregate_mechanic_prelabel():
    # Build/fatal source roles cover complementary mechanics. The actual
    # aggregate native-qualified comparison/fixture receipt verifier must
    # precede expensive terminal labels; no caller digest or role-local bypass.
    raise ValueError("successor aggregate mechanic prelabel receipt not yet qualified")


def _require_bootstrap_cohort(identity):
    actual=(identity["native"],identity["source_policy_sha"],identity["source_base"],identity["source_games"])
    if BOOTSTRAP_SOURCE_COHORT is None or actual!=BOOTSTRAP_SOURCE_COHORT:
        raise ValueError("bootstrap fresh source cohort not qualified/reserved")


def require_active_bootstrap_policy(kind):
    if ACTIVE_BOOTSTRAP_KIND is None or kind!=ACTIVE_BOOTSTRAP_KIND or kind!="native-bootstrap-v2":
        raise ValueError("bootstrap active exact V2 policy not independently qualified")


def require_bootstrap_purpose(purpose):
    if purpose not in BOOTSTRAP_APPROVED_PURPOSES:
        raise ValueError(f"bootstrap {purpose} not independently authorized")


def require_bootstrap_approximation(identity):
    if BOOTSTRAP_APPROXIMATION_NATIVE is None or identity["native"]!=BOOTSTRAP_APPROXIMATION_NATIVE:
        raise ValueError("bootstrap public RNG-order approximation not independently qualified")


def _bootstrap_source(plan,identity):
    from mechanic_terminal_teacher import BASE, verify_durable_source
    from successor_bootstrap_receipt import source_stem, verify_source_manifest
    _require_bootstrap_cohort(identity)
    stem=source_stem(identity["native"],identity["source_policy_sha"],identity["source_base"])
    manifest_path=BASE/f"{stem}.manifest.json"
    manifest=verify_source_manifest(manifest_path.read_bytes(),identity,plan["source_policy_receipt"])
    source_path,journal_path=BASE/f"{stem}.jsonl.gz",BASE/f"{stem}.sqlite3"
    verify_durable_source(manifest,source_path,journal_path)
    return manifest,source_path,journal_path


def _bound_source(native,plan_path,report_path,journal_path,device):
    """Exact source/native/experimental identity, without terminal admission."""
    import antezero_sim as sim
    from harvest_coverage import require_v3_actor_contract
    from mechanic_terminal_teacher import BASE, clean_episodes, clean_plan_source, verify_v3_plan_source
    from own_terminal_teacher import BootstrapNative, SuccessorNative
    require_v3_actor_contract()
    if not isinstance(native,(SuccessorNative,BootstrapNative)):
        raise ValueError("successor journal requires qualified native generation")
    plan_path,report_path,journal_path=map(Path,(plan_path,report_path,journal_path))
    raw=plan_path.read_bytes()
    plan=json.loads(raw)
    actual_native=sha(next(Path(sim.__file__).parent.glob("*.so")))
    if isinstance(native,BootstrapNative):
        from successor_bootstrap_receipt import generation_identity as bootstrap_identity
        if device!="cpu":
            raise ValueError("bootstrap exact continuation requires CPU")
        identity=bootstrap_identity(raw,native.receipt,native_sha=actual_native,policy_receipt=native.policy_receipt,slots=native.n)
    else:
        identity=generation_identity(raw,native.receipt,native_sha=actual_native,model_sha=sha(native.model_path),device=str(device),slots=native.n)
    stem=stem_for(identity)
    if tuple(p.resolve() for p in (plan_path,report_path,journal_path))!=tuple(p.resolve() for p in (BASE/f"{stem}.plan.json",BASE/f"{stem}.json",BASE/f"{stem}.sqlite3")):
        raise ValueError("successor terminal journal/source names differ")
    if _bootstrap(identity):
        manifest,source_path,source_journal=_bootstrap_source(plan,identity)
        verify_v3_plan_source(plan,manifest,clean_episodes(manifest,source_path,source_journal),require_coverage=False)
    else:
        manifest,source_path,_=clean_plan_source(plan,identity["model"],None,identity["native"])
    if native.rows!=_identity_arms(plan,identity)[0]:
        raise ValueError("successor native rows differ from bound plan")
    return plan,identity,manifest,source_path,Path(report_path),Path(journal_path)


def bound_files(native,plan_path,report_path,journal_path,device,*,label_only=False):
    """Exact label-quality admission is distinct from full learner admission."""
    from harvest_coverage import require_v3_actor_contract
    from own_terminal_teacher import BootstrapNative
    require_v3_actor_contract()
    if not (label_only and isinstance(native,BootstrapNative)):
        require_aggregate_mechanic_prelabel()
    bound=_bound_source(native,plan_path,report_path,journal_path,device)
    if label_only and _bootstrap(bound[1]):
        require_bootstrap_purpose(bound[1]["purpose"])
        require_bootstrap_approximation(bound[1])
    if not label_only and _bootstrap(bound[1]) and bound[1]["purpose"]!="production-labels":
        raise ValueError("qualification pilot never admits a learner")
    return bound


def _decision_bank(db,name=None):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_receipts'").fetchone() is None:
        return {}
    if name is None:
        rows=list(db.execute("SELECT name,task,value,approximate FROM decision_receipts"))
        if any(type(x) is not int or x not in (0,1) for _,_,_,x in rows):
            raise ValueError("malformed bootstrap approximation provenance")
        return {(r,t):(v,bool(x)) for r,t,v,x in rows}
    rows=list(db.execute("SELECT task,value,approximate FROM decision_receipts WHERE name=?",(name,)))
    if any(type(x) is not int or x not in (0,1) for _,_,x in rows):
        raise ValueError("malformed bootstrap approximation provenance")
    return {t:(v,bool(x)) for t,v,x in rows}


def _check_generations(path,plan,identity):
    if not path.exists():
        return
    with closing(sqlite3.connect(f"file:{path}?mode=ro",uri=True)) as db:
        expected=_expected_runs(plan,identity)
        runs=dict(db.execute("SELECT name,metadata FROM runs"))
        if any(expected.get(name)!=meta for name,meta in runs.items()) or not {name for name, in db.execute("SELECT DISTINCT name FROM results")}<=set(runs):
            raise ValueError("successor conflicting existing journal generation")
        decisions=_decision_bank(db)
        results=set(db.execute("SELECT name,task FROM results"))
        if (_bootstrap(identity) and set(decisions)!=results) or (not _bootstrap(identity) and decisions):
            raise ValueError("successor bootstrap decision receipt/result generation mismatch")


def _resume_prefix(journal,tasks,slots,*,bootstrap=False,progress_required=False):
    raw=list(journal.db.execute("SELECT task,value FROM results WHERE name=?",(journal.name,)))
    saved=dict(raw)
    count=len(saved)
    if (count!=len(raw) or count>len(tasks) or (count!=len(tasks) and count%slots)
            or set(saved)!=set(encode(t) for t in tasks[:count])):
        raise ValueError("successor terminal checkpoint not an exact completed batch prefix")
    for value in saved.values():
        terminal_value(json.loads(value))
    if bootstrap:
        from successor_bootstrap_receipt import verify_persisted_decision_receipt
        traces=_decision_bank(journal.db,journal.name)
        if set(traces)!=set(saved):
            raise ValueError("bootstrap checkpoint lacks exact continuation receipts")
        for task in tasks[:count]:
            key=encode(task)
            verify_persisted_decision_receipt(json.loads(traces[key][0]),task,json.loads(saved[key]),approximate=traces[key][1],progress_required=progress_required)
    return count


def _write_batch(journal,batch,values,*,decisions=None):
    if set(values)!=set(batch):
        raise ValueError("successor terminal incomplete or extra batch outcomes")
    for task in batch:
        terminal_value(values[task])
    if decisions is not None:
        journal.write(batch,values,decisions=decisions)
    else:
        journal.write(batch,values)


def _grade_panel(native,model,plan,identity,path,phase,device):
    import torch
    from imitate import gpu
    prefix,meta,tasks=panel_identity(plan,identity,phase)
    _check_generations(path,plan,identity)
    journal=Journal(path,prefix,meta)
    try:
        boot=_bootstrap(identity)
        progress_required=identity.get("progress_schema")=="actual-blind-progress-v1"
        start=_resume_prefix(journal,tasks,native.n,bootstrap=boot,progress_required=progress_required)
        for offset in range(start,len(tasks),native.n):
            while (path.parent/"pause_successor_labeling").exists():
                time.sleep(2)
            if writer_source_digest()!=identity["writer_sha"]:
                raise ValueError("successor terminal writer source changed")
            batch=tasks[offset:offset+native.n]
            receipts=None
            if boot:
                from successor_bootstrap_receipt import decision_receipt
                trace,evidence,approximate=[],[],{}
                def note(task,value):
                    if task in approximate or type(value) is not bool:
                        raise ValueError("bootstrap duplicate/invalid terminal approximation")
                    approximate[task]=value
                values=native.grade(batch,trace=lambda task,a,p:trace.append((task,a,p)),evidence_trace=lambda task,d:evidence.append((task,d)),approximation_trace=note,generation=identity)
                rows=decision_receipt(batch,trace,evidence,values,approximate=approximate,progress=native.completed_progress if progress_required else None)
                receipts=dict(zip(batch,rows,strict=True))
            else:
                with gpu() if device=="cuda" else nullcontext():
                    model.to(device).eval()
                    try:
                        with torch.autocast(device,enabled=False):
                            values=native.grade(model,device,batch)
                    finally:
                        model.to("cpu")
                        if device=="cuda":
                            torch.cuda.empty_cache()
            _write_batch(journal,batch,values,decisions=receipts)
    finally:
        journal.close()


def _suffix_receipt(suffix):
    if suffix is None:
        return None
    witness=suffix.witness
    return dict(root=suffix.root_key,world=suffix.world,actor=suffix.actor_receipt_sha,arms=suffix.arms,
                chains=suffix.attempted_bindings,shortage=suffix.unavailable,
                measured=None if witness is None else dict(item=witness.item,kind=witness.kind,price=witness.sale_price,
                    scores=witness.scores,final_cash=witness.final_cash,pre_settlement=witness.pre_settlement,
                    interest=witness.interest,isolated_effect=witness.isolated_effect))


def _collect_verified_mechanics(native,plan,identity,source_path):
    """Re-derive exact source/ordered native mechanism evidence, no model load."""
    from harvest_coverage import require_v3_actor_contract
    from mechanic_terminal_teacher import v3_root_key
    from own_terminal_teacher import SuccessorReplayNative

    require_v3_actor_contract()
    if not isinstance(native,SuccessorReplayNative) or digest(native.receipt)!=identity["actor_receipt_sha"]:
        raise ValueError("successor mechanic actor receipt differs")
    rows,arms=_identity_arms(plan,identity)
    if rows!=native.rows or sha(source_path)!=identity["source_sha"]:
        raise ValueError("successor mechanic source identity differs")
    groups={source(r["script"])[0] for r in rows}
    episodes={}
    with gzip.open(source_path,"rt") as stream:
        for line in stream:
            ep=json.loads(line)
            group=source(ep["final_script"])[0]
            if group in groups:
                if group in episodes:
                    raise ValueError("successor duplicate mechanic source episode")
                episodes[group]=ep
    if set(episodes)!=groups or sha(source_path)!=identity["source_sha"]:
        raise ValueError("successor source replay identities incomplete")
    packets=[]
    comparisons=[]
    event_worlds=set()
    reserved={w for i in range(len(rows)) for stage,n in zip(identity["stages"],(8,24),strict=True) for w in worlds(i,stage,n)}
    def oriented(p):
        return (p.identity,p.first,p.second,p.evidence.mechanic,p.evidence.item,p.evidence.contrast)

    for i,root in enumerate(rows):
        ep=episodes[source(root["script"])[0]]
        if v3_root_key(root) not in {v3_root_key(q) for q in ep["roots"]}:
            raise ValueError("successor mechanic root not in verified source")
        result=verified_comparisons(native,i,arms[i],ep)
        event=result.events
        world=int(event.world.rsplit(":",1)[1])
        if world in reserved or world in event_worlds or event.actor_receipt_sha!=identity["actor_receipt_sha"]:
            raise ValueError("successor event and terminal generation identity overlap/differ")
        event_worlds.add(world)
        packets.append(dict(root=event.root_key,world=event.world,actor=event.actor_receipt_sha,
                            structural=result.structural,event_pairs=tuple(oriented(p) for p in event.comparisons),
                            bindings=event.step_bindings,shortages=event.unavailable,deck_shortages=event.deck_shortages,
                            economy_suffix=_suffix_receipt(result.suffix),
                            pairs=tuple(oriented(p) for p in result.comparisons),
                            qualified=tuple(oriented(p) for p in result.comparisons if p.evidence.stage==Stage.NATIVE_QUALIFIED)))
        comparisons.append(result.comparisons)
    if sha(source_path)!=identity["source_sha"] or writer_source_digest()!=identity["writer_sha"]:
        raise ValueError("successor mechanic evidence source changed")
    receipt=json.loads(encode(dict(schema="successor-mechanic-native-v1",generation=identity,
                                   roots=packets,proof_sha=digest(packets))))
    return receipt,tuple(comparisons)


def _verify_nominations(native,plan,identity):
    from mechanic_terminal_teacher import v3_plan_entries
    entries=v3_plan_entries(native,identity["role"])
    if encode(entries)!=encode(plan["roots"]):
        raise ValueError("successor immutable native nominations differ")


def _prepare_mechanics(native,plan,identity,source_path):
    _verify_nominations(native,plan,identity)
    return _collect_verified_mechanics(native,plan,identity,source_path)


def prepare_successor_mechanics(native,plan_path,report_path,journal_path,*,device):
    """Read-only prelabel proof before aggregate terminal admission.

    Exact qualified actor/source identity remains mandatory. This does not
    load a checkpoint, write a journal, run continuation, or train a model.
    """
    plan,identity,_,source_path,_,_=_bound_source(native,plan_path,report_path,journal_path,device)
    receipt,_=_prepare_mechanics(native,plan,identity,source_path)
    return receipt


def grade_successor_plan(native,plan_path,report_path,journal_path,*,device):
    """Dormant strict actor-only writer, no historical clean journal path."""
    import antezero_sim as sim
    import torch
    from imitate import cool
    from mechanic_terminal_teacher import atomic, validate_v3_plan
    from successor_actor import load_successor
    plan,identity,manifest,source_path,report_path,path=bound_files(native,plan_path,report_path,journal_path,device,label_only=True)
    boot=_bootstrap(identity)
    with path.with_suffix(".lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _check_generations(path,plan,identity)
        if report_path.exists() and json.loads(report_path.read_bytes()).get("successor_receipt",{}).get("generation")!=identity:
            raise ValueError("successor existing terminal report generation differs")
        if boot:
            _verify_nominations(native,plan,identity)
            mechanic_receipt=None  # optional semantic proof is independent of exact label quality
        else:
            mechanic_receipt,_=_prepare_mechanics(native,plan,identity,source_path)
        if device=="cuda":
            cool()
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=None
        if not boot:
            model,_=load_successor(native.model_path,native.env.groups,sim,native.receipt,dev="cpu")
            if sha(native.model_path)!=identity["model"] or any(p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):
                raise ValueError("successor terminal exact FP32 checkpoint changed")
        for phase in ("discovery","confirm"):
            _grade_panel(native,model,plan,identity,path,phase,device)
        if (sha(plan_path)!=identity["plan_sha"] or sha(source_path)!=identity["source_sha"] or (not boot and sha(native.model_path)!=identity["model"])
                or (boot and digest(native.policy_receipt)!=identity["policy_receipt_sha"])
                or sha(path.parent/plan["source_manifest"])!=identity["source_manifest_sha"] or writer_source_digest()!=identity["writer_sha"]):
            raise ValueError("successor terminal bound artifact changed")
        with closing(sqlite3.connect(f"file:{path}?mode=ro",uri=True)) as db:
            db.execute("BEGIN")
            report=reconstruct_report(db,plan,identity)
        report["mechanic_native_receipt"]=mechanic_receipt
        report["coverage_v3_receipt"]=validate_v3_plan(plan,manifest,report,raise_on_failure=False)
        if report_path.exists() and json.loads(report_path.read_bytes())!=report:
            raise ValueError("successor existing terminal report differs")
        atomic(report_path,report)
        if not boot and not report["coverage_v3_receipt"]["complete"]:
            raise ValueError("successor terminal incomplete independent coverage; no learner admission")
        return report


def load_verified_reader(native,plan_path,report_path,journal_path,*,device):
    """Only exact durable source/panel/actor verification may reach the learner.

    No synthetic receipt or caller-supplied weight enters this path. All
    current production/fitting guards remain disabled until qualification.
    """
    import antezero_sim as sim
    from mechanic_terminal_teacher import validate_v3_plan
    from own_unified_preferences import validate_successor, validate_successor_rows
    from successor_actor import load_successor
    plan,identity,manifest,source_path,report_path,journal_path=bound_files(native,plan_path,report_path,journal_path,device)
    with closing(sqlite3.connect(f"file:{journal_path}?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
            raise ValueError("successor terminal journal integrity failed")
        report=reconstruct_report(db,plan,identity)
    supplied=json.loads(report_path.read_bytes())
    if supplied.get("roots")!=report["roots"] or supplied.get("successor_receipt")!=report["successor_receipt"]:
        raise ValueError("successor terminal report differs from exact durable panels")
    gate=validate_v3_plan(plan,manifest,supplied)
    if supplied.get("coverage_v3_receipt")!=gate:
        raise ValueError("successor terminal coverage receipt differs")
    mechanic_receipt,verified_pairs=_prepare_mechanics(native,plan,identity,source_path)
    boot=_bootstrap(identity)
    if supplied.get("mechanic_native_receipt")!=(None if boot else mechanic_receipt):
        raise ValueError("successor mechanic native receipt differs")
    roots,pref,ties,controls=signed_rows(report,identity)
    # Load the exact bound own checkpoint, never trust a caller model object.
    model=None
    if boot:
        reader=validate_successor_rows(native,roots,pref,ties,controls,native.receipt)
    else:
        model,_=load_successor(native.model_path,native.env.groups,sim,native.receipt,dev="cpu")
        if sha(native.model_path)!=identity["model"]:
            raise ValueError("successor checkpoint changed during reader verification")
        reader=validate_successor(native,model,roots,pref,ties,controls,native.receipt)
    rr,data,pp,tt,cc=reader
    if (rr,pp,tt,cc)!=(roots,pref,ties,controls):
        raise ValueError("successor reader dropped/changed verified terminal evidence")
    suggested=reader_edge_weights(rr,pp)
    edges={(i,tuple(sorted((a,b)))):w for i,a,b,w,*_ in pp}
    mechanic=[]
    for i,pairs in enumerate(verified_pairs):
        for p in pairs:
            key=i,tuple(sorted((p.first,p.second)))
            if key not in edges:
                raise ValueError("successor mechanic pair absent from actual terminal reader")
            # A terminal comparison may train the strategic action even when
            # its semantic mechanic event was unavailable. Never use that
            # legal/terminal pair to falsely fill a mechanic effect quota.
            if p.evidence.stage==Stage.NOMINATED:
                mechanic.append(p)
                continue
            if p.evidence.stage!=Stage.NATIVE_QUALIFIED:
                raise ValueError("successor mechanic semantic stage differs")
            stage=Stage.TRAINING_RETAINED if key in suggested else Stage.INFORMATIVE if edges[key]>0 else Stage.TERMINAL_COMPLETE
            mechanic.append(replace(p,evidence=replace(p.evidence,stage=stage)))
    proof=dict(generation=identity,terminal_panels=report["successor_receipt"],report_sha=sha(report_path),
               reader_edges_sha=digest(pp),suggested_train_edges_sha=digest(sorted(suggested.items())),learner_weight_receipt=None,
               mechanic_native_receipt_sha=digest(mechanic_receipt),
               mechanic_pairs_sha=digest([(p.identity,int(p.evidence.stage),p.evidence.weight) for p in mechanic]))
    return SuccessorReaderReceipt(model,reader,suggested,tuple(mechanic),proof)
