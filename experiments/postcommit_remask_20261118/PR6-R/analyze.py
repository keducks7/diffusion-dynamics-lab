"""CPU audit of saved PR6 paths and a disjoint repaired suffix when available."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean,median
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"PR6"
sys.path.insert(0,str(HERE.parent/"PR2"))
from virtual import Detector, MASK, EOT

KINDS=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")
ARMS=("B0","B1","B2","B3_B1","B3_B2")


def js(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"))


def write(name,rows):
    with (HERE/name).open("w",newline="") as f:
        if rows:
            fields=list(dict.fromkeys(k for r in rows for k in r))
            w=csv.DictWriter(f,fields)
            w.writeheader()
            w.writerows({k:js(v) if isinstance(v,(list,dict,tuple,set)) else "MISSING" if v is None else v for k,v in r.items()} for r in rows)


def read(p):
    with gzip.open(p,"rt") as f:return json.load(f)


def before_eot(a):
    return tuple(a[:a.index(EOT)]) if EOT in a else tuple(a)


def native_plan(t):
    a=t["real"].copy()
    for j in t["original_planned_positions"]:a[j]=t["virtual"][j]
    return a


def event_pos(key):
    return set(key[2]+key[3])


def conditional_rate(n,d):
    return n/d if d else None


def conf_lookup(requested):
    data={}
    if not requested:return data
    path=HERE.parent/"PR0/pr0_prediction_entropy.csv"
    with path.open() as f:
        for r in csv.DictReader(f):
            k=r["path"],int(r["forward"]),int(r["pos"])
            if k in requested and r["before"]==str(MASK):
                data[k]=dict(p=json.loads(r["top_probs"])[0],entropy=float(r["entropy"]),margin=float(r["margin_logit"]),source="PR0_EXACT_STATE")
    return data


def actual_cost_groups(f,metrics):
    change=f["adjusted_candidates"]
    original=f["original_planned_positions"]
    real=f["real"]
    labels={"original":original,"used":f["planned_positions"],"deferred":change["deferred_positions"],"replacement":change["replacement_positions"]}
    stats={}
    for group,positions in labels.items():
        filtered=[i for i in positions if real[i]==MASK]
        for k in ("p","entropy","margin"):
            a=[metrics.get(i,{}).get(k) for i in filtered]
            clean=[x for x in a if x is not None]
            full=bool(clean) and len(clean)==len(filtered)
            stats[group+"_"+k+"_mean"]=mean(clean) if full else None
            stats[group+"_"+k+"_min"]=min(clean) if full else None
            stats[group+"_"+k+"_median"]=median(clean) if full else None
            stats[group+"_"+k+"_max"]=max(clean) if full else None
            stats[group+"_"+k+"_q25"]=sorted(clean)[(len(clean)-1)//4] if full else None
            stats[group+"_"+k+"_q75"]=sorted(clean)[3*(len(clean)-1)//4] if full else None
        stats[group+"_observed"]=sum(i in metrics for i in filtered)
        stats[group+"_count"]=len(filtered)
    return stats


def main():
    plan=json.loads((BASE/"run_plan.json").read_text())
    paths={c["path"]:c for c in plan["cells"]}
    t=HERE.parents[2]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"
    det=Detector(t,plan["tokenizer_sha256"])
    prefix=BASE/"gpu_evidence/worker_results"
    suffix=HERE/"gpu_evidence/worker_results"
    sealed=json.loads((HERE/"expected_old_hashes.json").read_text())
    archived={}
    for fn,sha in sealed.items():
        p=prefix/fn
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        archived[fn]=p
    recovered={}
    extra=HERE/"gpu_evidence/results.sha256"
    if extra.is_file():
        for line in extra.read_text().splitlines():
            sha,name=line.split(maxsplit=1)
            fn=Path(name).name
            p=suffix/fn
            assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
            if fn.endswith(".json.gz"):
                assert fn not in archived
                recovered[fn]=p
    formal={}
    for f in (archived|recovered).values():
        r=read(f)
        formal[r["path"],r["arm"]]=r
    finals={key:det.run(tuple(r["ids"])) for key,r in formal.items()}
    needed=set()
    for (path,arm),r in formal.items():
        hist=paths[path]["trace"]
        for i,f in enumerate(r["trace"]):
            if i<len(hist) and f["real"]==hist[i]["real"] and f["virtual"]==hist[i]["virtual"] and not f.get("write_diagnostics"):
                needed.update((path,i+1,j) for j in set(f["planned_positions"]+f["original_planned_positions"]) if f["real"][j]==MASK)
    original=conf_lookup(needed)
    observed=[]; coverage=[]; migration=[]; cost=[]; deferred=[]; match=[]; commitment=[]; quality=[]; audits={}
    for path,c in paths.items():
        base=formal.get((path,"B0"))
        for arm in ARMS:
            r=formal.get((path,arm))
            d=dict(path=path,image_id=c["image"]["image_id"],L=c["L"],B=c["L"],S=c["S"],arm=arm)
            if r is None:
                observed.append(dict(**d,status="PENDING_GPU"))
                continue
            final,invalid,_,words=finals[path,arm]
            assert len(r["trace"])==r["nfe"] and list(before_eot(r["trace"][-1]["after"]))==r["ids"]
            observed.append(dict(**d,status=r["status"],nfe=r["nfe"],first_eot=r["first_eot"],length=r["effective_length"],
              invalid=invalid,mask_count=r["ids"].count(MASK),reference_sha=hashlib.sha256((archived|recovered)[f"{path}_{arm}.json.gz"].read_bytes()).hexdigest()))
            cost.append(dict(**d,forward=r["nfe"],selector_seconds=r["selection_seconds"],total_seconds=r["seconds"],peak_reserved_mib=r["peak_reserved_mib"]))
            psets={k:set().union(*(event_pos(key) for key in final if key[0]==k)) for k in KINDS}
            union=set().union(*psets.values())
            longest=0;cur=0
            for i in range(len(r["ids"])):
                cur=cur+1 if i in union else 0;longest=max(longest,cur)
            cov=dict(**d,**{k+"_events":sum(key[0]==k for key in final) for k in KINDS},
                     **{k+"_positions":len(psets[k]) for k in KINDS},
                     **{k+"_coverage":conditional_rate(len(psets[k]),len(r["ids"])) if not invalid else None for k in KINDS},
                     union_tokens=len(union),union_coverage=conditional_rate(len(union),len(r["ids"])) if not invalid else None,
                     longest_contiguous_marked_tokens=longest,longest_individual_cycle=max((len(event_pos(k)) for k in final if k[0]=="R2"),default=0),
                     independent_non_repeat_fraction=1-len(union)/len(r["ids"]) if r["ids"] and not invalid else None,aligned=not invalid,
                     effective_tokens=len(r["ids"]))
            coverage.append(cov)
            audits[path,arm]=(cov,psets,final)
            last={j:(f["forward"],f["after"][j]) for f in r["trace"] for j in f["actual_writes"]}
            if arm=="B0":continue
            native_events=finals[path,"B0"][0] if base else {}
            for i,f in enumerate(r["trace"]):
                change=f["adjusted_candidates"]
                real=f["real"]; original_plan=native_plan(f); planned=det.run(before_eot(original_plan))[0]
                old=det.run(before_eot(real))[0]
                virt=det.run(tuple(f["virtual"]))[0]
                active={k for k in virt if k not in old and any(real[j]==MASK for j in event_pos(k)) and all(j<len(before_eot(real)) for j in event_pos(k))}
                risk={k for k in set(planned)-set(old) if k[0] in ("R1","R2")} | active
                involved={k for k in risk if event_pos(k)&set(f["original_planned_positions"])}
                drop=change["deferred_positions"]
                add=change["replacement_positions"]
                for k in ("R1","R2","R3","PARTIAL_PHRASE"):
                    active_in_type={ev for ev in active if ev[0]==k}; touched={ev for ev in involved if ev[0]==k}
                    changed_in_type=set(drop)&set().union(*(event_pos(ev) for ev in touched))
                    remaining_risk=any(ev in det.run(before_eot(f["after"]))[0] for ev in touched)
                    if not active_in_type and not touched: stat="T0"
                    elif not touched: stat="T1"
                    elif k in ("R1","R2") and change["fallback_used"] and remaining_risk: stat="T3_CANDIDATE_FALLBACK_WITH_RETAINED_RISK"
                    elif not changed_in_type: stat="T2"
                    else: stat="ADJUSTED"
                    commitment.append(dict(**d,record="COVERAGE_FORWARD",kind=k,forward=i+1,decision=stat,
                      state_risk=len(active_in_type),risk_involving_plan=len(touched),deferred=len(drop) if k in ("R1","R2") else 0,
                      real=real,virtual=f["virtual"],actual=f["planned_positions"],native=f["original_planned_positions"],dropped=drop,
                      replacement=add,quota_fallback=change["fallback_used"]))
                metrics={j:original[path,i+1,j] for j in set(f["planned_positions"]+f["original_planned_positions"]) if (path,i+1,j) in original
                         and i<len(c["trace"]) and f["real"]==c["trace"][i]["real"] and f["virtual"]==c["trace"][i]["virtual"]}
                metrics.update({z["position"]:z for z in f.get("write_diagnostics",[])})
                if drop or add or change["fallback_used"]:
                    commitment.append(dict(**d,record="QUOTA_FORWARD",forward=i+1,planned_write_count=len(f["original_planned_positions"]),
                       remaining_masks=before_eot(real).count(MASK),late_last25=i+1>.75*r["nfe"],late_last10=i+1>.9*r["nfe"],
                       confidence_mass_loss=change["confidence_mass_loss"],rank_loss=change["confidence_rank_loss"],
                       quota_fallback=change["fallback_used"],replacement_final_repeat={str(j):[k for k in KINDS if j in psets[k]] for j in add},
                       **actual_cost_groups(f,metrics)))
                if arm.startswith("B3"):
                    ref=f["adjusted_candidates"]
                    match.append(dict(**d,forward=i+1,matches=ref["match_count_exact"],count=ref["deferred"],target_count=ref["matched_reference_deferred"],
                      rank_loss=ref["confidence_rank_loss"],target_rank_loss=ref["matched_reference_rank_loss"],
                      confidence_mass_loss=ref["confidence_mass_loss"],target_mass_loss=ref["matched_reference_loss"]))
                for j in drop:
                    endpoint=last.get(j)
                    interval=endpoint[0]-(i+1) if endpoint else None
                    trace=[step["virtual"][j] for step in r["trace"][i+1:(endpoint[0] if endpoint else r["nfe"])]
                           if step["real"][j]==MASK]
                    original_id=f["virtual"][j]
                    next_diag=next((v for v in r["trace"][i+1]["reforecast_from_previous"] if v["position"]==j),{}) if i+1<len(r["trace"]) else {}
                    targets={ev for ev in involved if j in event_pos(ev)}
                    aligns=not any(lo<=j<hi for lo,hi in invalid)
                    assigned=set(key[0] for key in targets)
                    comeback=endpoint is not None and endpoint[1]==original_id
                    stable=all(x==original_id for x in trace) if trace else None
                    same_event=any(ev in final for ev in targets) if aligns and targets else None
                    next_state=r["trace"][i+1] if i+1<len(r["trace"]) else None
                    future=det.run(tuple(next_state["virtual"]))[0] if next_state else {}
                    unchanged=next((offset for offset,x in enumerate(trace) if x!=original_id),len(trace)) if trace else None
                    deferred.append(dict(**d,forward=i+1,position=j,old_id=original_id,old_p=metrics.get(j,{}).get("p"),
                      entropy=metrics.get(j,{}).get("entropy"),margin=metrics.get(j,{}).get("margin"),
                      kinds=sorted(assigned),risk_coordinates=[(ev[0],ev[2],ev[3]) for ev in sorted(targets)],
                      has_committed_reference=any(all(real[j]!=MASK for j in side) for ev in targets for side in ev[2:]),
                      same_round_other_component=any(len(event_pos(ev)&set(f["original_planned_positions"]))>1 for ev in targets),
                      next_top1_changed=next_diag.get("changed"),old_p_next=next_diag.get("old_probability"),next_entropy=next_diag.get("entropy"),
                      still_repeat_next=any(j in event_pos(ev) for ev in future) if next_state else None,
                      new_repeat_next=any(ev not in targets and j in event_pos(ev) for ev in future) if next_state else None,
                      unchanged_initial_rounds=unchanged,top1_switches=sum(a!=b for a,b in zip([original_id]+trace,trace)),
                      deferral_count_at_position=sum(j in step["adjusted_candidates"]["deferred_positions"] for step in r["trace"]),
                      first_write_forward=endpoint[0] if endpoint else None,delay_rounds=interval,final_id=endpoint[1] if endpoint else None,
                      original_written=comeback if endpoint else None,target_exists_final=same_event,aligned=aligns,
                      trajectory_class=("F" if not aligns or endpoint is None or not trace else "C" if comeback and stable else "B" if comeback else
                                        "CHANGED_PENDING_QUALITY_GRADE")))
            changed=bool(base and r["ids"]!=base["ids"])
            commitment.append(dict(**d,record="COVERAGE_PATH",decision=("T5" if changed else "T4") if any(t["adjusted_candidates"]["deferred"] for t in r["trace"]) else "NO_ACTUAL_CHANGE",
               changed_ids=changed,actual_changed_steps=sum(bool(t["adjusted_candidates"]["deferred"]) for t in r["trace"])))
    for (path,arm),(a,sets,f) in audits.items():
        if arm=="B0" or (path,"B0") not in audits:continue
        b,base_sets,native=audits[path,"B0"]
        shared=set(base_sets["R2"])&set(sets["R1"]|sets["R1_FUNCTION"])
        additional=set()
        for ev in f:
            if ev not in native and ev[0] in ("R1","R1_FUNCTION") and event_pos(ev)&base_sets["R2"]:
                additional|=event_pos(ev)
        matched=[]
        for ev in f:
            if ev in native or ev[0] not in ("R1","R1_FUNCTION"):continue
            if any(z[0]=="R2" and set(z[1])&set(ev[1]) and event_pos(z)&event_pos(ev) for z in native):
                matched.append(ev)
        migration.append(dict(path=path,arm=arm,image_id=a["image_id"],
          **{k+"_delta":a[k+"_events"]-b[k+"_events"] for k in KINDS},
          union_delta=a["union_coverage"]-b["union_coverage"] if a["aligned"] and b["aligned"] else None,
          native_R2_to_current_R1_shared_tokens=len(shared),new_R1_overlap_positions=sorted(additional),
          exact_word_overlap_new_r1_on_native_r2=len(matched),
          verified_local_migration=bool(matched) and a["R2_events"]<b["R2_events"],
          status="ALIGNED" if a["aligned"] and b["aligned"] else "PARTIAL_ALIGNMENT"))
    write("pr6r_completed_paths.csv",observed)
    write("pr6r_intervention_coverage.csv",[r for r in commitment if r["record"].startswith("COVERAGE")])
    write("pr6r_deferred_candidate_dynamics.csv",deferred)
    write("pr6r_commitment_cost.csv",[r for r in commitment if r["record"]=="QUOTA_FORWARD"])
    write("pr6r_matched_control_audit.csv",match)
    write("pr6r_repetition_migration.csv",migration)
    write("pr6r_repetition_coverage.csv",coverage)
    write("pr6r_cost_report.csv",cost)
    stats={}
    for arm in ARMS[1:]:
        a=[r for r in deferred if r["arm"]==arm]
        nxt=[r for r in a if r["next_top1_changed"] is not None]
        term=[r for r in a if r["original_written"] is not None]
        stats[arm]=dict(deferrals=len(a),unique_slots=len({(r["path"],r["position"]) for r in a}),images=len({r["image_id"] for r in a}),
          next_changed=sum(r["next_top1_changed"] for r in nxt),next_available=len(nxt),old_written=sum(r["original_written"] for r in term),
          written_available=len(term),delay_mean=mean(r["delay_rounds"] for r in term) if term else None,
          delay_median=median(r["delay_rounds"] for r in term) if term else None,classes=dict(Counter(r["trajectory_class"] for r in a)))
    (HERE/"analysis_summary.json").write_text(json.dumps(dict(formal_paths=len(formal),formal_forward=sum(r["nfe"] for r in formal.values()),by_arm=stats),indent=2))
    print(js(stats))


if __name__=="__main__":
    main()
