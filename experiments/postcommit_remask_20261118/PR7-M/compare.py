"""Additional same-stage and same-confidence controls, and milestone bounds."""
import csv
import json
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import sys

from common import ROOT,HERE,rows,readdata,jsonlines,write_csv,write_json,safe_mean
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,MASK,EOT

MISSING="MISSING"


def f(row,key):
    val=row[key]
    return float(val) if val not in (MISSING,"") else None


def peer_match():
    destination=HERE/"pr7m_matched_candidate_controls.csv"
    base=[r for r in rows("PR7-M/"+destination.name) if r["record"]!="OUTCOME_PEER_MATCH"]
    categories=list(rows("PR7-M/pr7m_virtual_candidate_outcomes.csv"))
    c=defaultdict(list)
    for row in categories:
        if row["outcome"]=="C" and f(row,"f0_probability") is not None:
            # Equal same-stage spans, no phase or length pooling.
            key=(row["path"],row["kind"],row["F0"],len(json.loads(row["f0_masked_positions"])))
            c[key].append((float(row["f0_probability"]),row))
    g={}
    for key,entries in c.items():
        entries.sort(key=lambda x:x[0])
        g[key]=([p for p,_ in entries],[r for _,r in entries])
    compare=[]
    for row in categories:
        p=f(row,"f0_probability")
        if row["outcome"]!="A" or p is None:
            continue
        key=(row["path"],row["kind"],row["F0"],len(json.loads(row["f0_masked_positions"])))
        if key not in g:
            continue
        probs, pool=g[key]
        center=min(json.loads(row["f0_masked_positions"]))
        start,end=bisect_left(probs,p-.10),bisect_right(probs,p+.10)
        candidates=[]
        for k in range(start,end):
            other=pool[k]
            distance=abs(center-min(json.loads(other["f0_masked_positions"])))
            if distance<=48:
                candidates.append((abs(p-probs[k]),distance,other["event_id"],other,probs[k]))
        if not candidates:
            continue
        gap,distance,control_id,other,q=min(candidates)
        compare.append(dict(record="OUTCOME_PEER_MATCH",path=row["path"],image_id=row["image_id"],kind=row["kind"],
                            event_id=row["event_id"],control_event_id=control_id,F0=row["F0"],p_risk=p,p_ordinary=q,
                            p_gap=gap,distance=distance,
                            risk_stable_prev=f(row,"fraction_same_prev1"),ordinary_stable_prev=f(other,"fraction_same_prev1"),
                            risk_entropy=f(row,"f0_entropy"),ordinary_entropy=f(other,"f0_entropy"),
                            status="SAME_FRAME_KIND_WIDTH_CONFIDENCE_WEAK_CONTEXT_MATCH"))
    write_csv(destination.name,base+compare)
    effects=[]
    for label,pool in (("normal",base),("natural_disappearance",compare)):
        by=defaultdict(list)
        for r in pool:
            if r.get("kind") and r.get("record") in ("ORDINARY_MATCH","OUTCOME_PEER_MATCH") and r.get("outcome","A")=="A":
                by[r["kind"],r["image_id"]].append(r)
        for kind in sorted({k[0] for k in by}):
            groups=[g for k,g in by.items() if k[0]==kind]
            as_float=lambda val: 1.0 if val=="True" else 0.0 if val=="False" else float(val)
            support=lambda g,k,j:[as_float(r[k])-as_float(r[j]) for r in g if r.get(k) not in ("",MISSING,None) and r.get(j) not in ("",MISSING,None)]
            effects.append(dict(comparison=label,kind=kind,images=len(groups),event_matches=sum(map(len,groups)),
               previous_top1_stability_effect=safe_mean(safe_mean(support(g,"risk_stable_prev","ordinary_stable_prev")) for g in groups),
               initial_entropy_effect=safe_mean(safe_mean(support(g,"risk_entropy","ordinary_entropy")) for g in groups)))
    write_json("control_summary.json",effects)


def milestones():
    sat=defaultdict(list)
    for r in rows("PR7-M/pr7m_information_saturation.csv"):
        if r["scope"]=="Fixed4":
            sat[r["path"]].append(r)
    outcomes=[]
    records={r["path"]:r for r in rows("PR7-M/pr7m_fixed_granularity_results.csv")}
    for path,group in sat.items():
        q=records[path]
        for name,goal,actual,field in (
            ("FROZEN",int(q["frozen_den"]),int(q["correct_frozen"]),"frozen_facts_confirmed_lower_bound"),
            ("FINAL_REVIEWED_CORRECT",int(q["independent_correct_facts"]),int(q["independent_correct_facts"]),"facts_confirmed_by_sentence_upper_bound")):
            for share in (.8,1):
                threshold=__import__("math").ceil(share*goal)
                t=next((g["forward"] for g in group if int(g[field])>=threshold),None) if goal else None
                status="UPPER_BOUND" if t else "NOT_REACHED" if threshold>actual else MISSING
                outcomes.append(dict(path=path,scope=name,threshold=share,denominator=goal,time=t,status=status))
        early=next((g for g in group if int(g["visible_lexical_union_count"])>0 and int(g["effective_mask_count"])>0),None)
        if early:
            outcomes.append(dict(path=path,scope="FIRST_VERIFIED_LEXICAL_BEFORE_END",threshold=MISSING,
                                 time=early["forward"],status="DIRECT_LEXICAL_WITH_LOWER_BOUND_FACT_COVERAGE",
                                 denominator=q["frozen_den"],frozen_fact_timing_lower_bound=early["frozen_facts_confirmed_lower_bound"],
                                 final_frozen_facts=q["correct_frozen"], remaining_masks=early["effective_mask_count"]))
    for row in rows("ST0/st0_generation_results.csv"):
        if row["status"]=="MEASURED_NATIVE":
            for label,column in (("ST0_T80","t80"),("ST0_T100","t100"),("ST0_TLAST","tlast")):
                value=row[column]
                outcomes.append(dict(path=row["path"],scope=label,time=value,status=value if not value.isdigit() else "ARCHIVED_ST0",
                                     denominator="TASK_FROZEN_FACTS" if label!="ST0_TLAST" else "LAST_CONFIRMED_FACT_OBSERVATION"))
    write_csv("pr7m_fact_milestones.csv",outcomes)


def phase_matched():
    groups=defaultdict(dict)
    for r in rows("PR7-M/pr7m_commitment_distribution.csv"):
        groups[r["image_id"],r["L"]].setdefault(r["phase"],[]).append(r)
    matched=[]
    for (i,L),arms in groups.items():
        if "Top1" not in arms:
            continue
        for target in arms["Top1"]:
            for axis in ("pre_mask_fraction","cumulative_writes"):
                value=float(target[axis])
                source=min(arms["Fixed4"],key=lambda r:(abs(float(r[axis])-value),int(r["forward"])))
                error=abs(float(source[axis])-value)
                matched.append(dict(image_id=i,L=L,axis=axis,top_forward=target["forward"],fixed_forward=source["forward"],
                                    top_value=value,fixed_value=source[axis],alignment_error=error,
                                    top_mask_fraction=target["pre_mask_fraction"],fixed_mask_fraction=source["pre_mask_fraction"],
                                    prediction_similarity="MISSING_COMMON_FULL_DISTRIBUTION"))
    write_csv("pr7m_phase_alignment.csv",matched)


if __name__=="__main__":
    peer_match()
    milestones()
    phase_matched()
