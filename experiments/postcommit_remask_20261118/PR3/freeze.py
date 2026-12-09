"""Freeze PR3 from verified PR0/PR2 evidence; no model execution."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path[:0] = [str(BASE / "PR2")]
from virtual import Detector, MASK, EOT, assessment
from e1 import HINT, FUNCTION

ARMS = ("B0", "B1", "B2", "B3", "B4")


def digest(p):
    h=sha256()
    with p.open("rb") as stream:
        for b in iter(lambda:stream.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def jsonl(p, rows):
    p.write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n" for r in rows))


def csvout(p,rows,default=("status",)):
    with p.open("w",newline="") as f:
        columns=list(dict.fromkeys(k for row in rows for k in row)) or default
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(dict,tuple,list)) else
                        "MISSING" if v is None else v for k,v in row.items()})


def rows(p):
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def read(p):
    return json.loads(p.read_text())


def word_class(word):
    if word in FUNCTION:
        return "function"
    return HINT.get(word,"number" if word.isdigit() else "other")


def selection_a(panel):
    by_index={r["panel_index"]:r for r in panel}
    assert [(i,by_index[i]["image_id"]) for i in (15,4,10,5)]==[(15,22861),(4,102478),(10,75051),(5,36051)]
    # Repeat modes and the first PR0 ordinary control. The rule uses prior
    # archive symptoms, independently of any PR3 outcome.
    return [dict(by_index[i],selection_reason=desc) for i,desc in
        [(15,"PR2 high-confidence content R1 and PR0 local stratum"),
         (4,"PR2 long local R2 and legal partial forecasts"),
         (10,"Frozen PR1/PR2 R3 witness"),(5,"Lowest panel index of PR0 ordinary stratum")]]


def context_fraction(state,positions):
    neighborhood=set()
    for j in positions:
        neighborhood.update(range(max(0,j-4),min(len(state),j+5)))
    return sum(state[j]==MASK for j in neighborhood)/len(neighborhood)


def match_control(state,target,units,word_units,prohibited,history,F,S,L):
    width=len(target)
    target_units=[(word,pos) for word,pos in word_units if set(pos)<=set(target)]
    if set(j for _,coord in target_units for j in coord)!=set(target):
        return None
    classes=sorted(word_class(w) for w,_ in target_units)
    ages=mean(F-int(history[j]["forward"]) for j in target)
    p=mean(float(history[j]["p"]) for j in target)
    context=context_fraction(state,target)
    ordinary=sorted((ps[0],ps[-1],w,ps) for w,ps in units if not (set(ps)&prohibited))
    options=[]
    for start in range(len(ordinary)):
        for stop in range(start+1,min(start+width+1,len(ordinary))+1):
            span=ordinary[start:stop]
            coord=sorted({j for _,_,_,ps in span for j in ps})
            if len(coord)!=width or coord != list(range(coord[0],coord[-1]+1)):
                continue
            if sorted(word_class(w) for _,_,w,_ in span)!=classes:
                continue
            if any(state[j] in (MASK,EOT) or j not in history for j in coord):
                continue
            distance=abs(mean(target)-mean(coord))
            age_gap=abs(ages-mean(F-int(history[j]["forward"]) for j in coord))
            p_gap=abs(p-mean(float(history[j]["p"]) for j in coord))
            ctx_gap=abs(context-context_fraction(state,coord))
            if distance>L//4 or age_gap>max(2,(S+7)//8) or p_gap>.20 or ctx_gap>.25:
                continue
            options.append(dict(positions=coord, words=[w for _,_,w,_ in span],
                                distance=distance,age_gap=age_gap,p_gap=p_gap,local_mask_fraction_gap=ctx_gap,
                                history=[history[j] for j in coord],classes=classes))
    return min(options,key=lambda r:(r["p_gap"],r["age_gap"],r["local_mask_fraction_gap"],r["distance"],r["positions"])) if options else None


def freeze_b(trace,history,op,panel,detector):
    F=int(op["first_B"])
    item=trace[op["path"]]
    S,L=item["S"],item["L"]
    suffix=item["trace"][F-1:]
    frame=suffix[0]
    state=frame["before"]
    eot=state.index(EOT) if EOT in state else None
    veto=json.loads(op["pending_selected_now"])
    remask=json.loads(op["remask_positions"])
    target_sig=(op["kind"],tuple(json.loads(op["words"])),tuple(json.loads(op["first"])),tuple(json.loads(op["second"])))
    forecast=state.copy()
    for j,p in frame["native_candidates"]:
        assert state[j]==MASK
        forecast[j]=p
    real,_,units,_=detector.run(tuple(state[:eot]))
    virtual,_,_,_=detector.run(tuple(forecast))
    if target_sig not in virtual:
        return None
    pair_units=virtual[target_sig]
    category,new_k,ref,_=assessment(target_sig,pair_units,state,real,units)
    if category!="B" or list(new_k)!=remask or sorted(set(veto)&set(frame["positions"]))!=veto:
        return None
    remask_set=set(remask)
    first=target_sig[2];second=target_sig[3]
    assert ref in (first,second)
    forming=second if ref==first else first
    assert set(remask)<=set(forming) and set(veto)<=set(forming)
    assert remask and len(suffix)>1 and veto
    quota=[len(t["positions"]) for t in suffix]
    active=sum(i<eot and token==MASK for i,token in enumerate(state)) if eot is not None else None
    budgets=dict(active=active,stable_eot=eot,trigger=quota[0],native=quota,
      scope="CPU slot proof assumes the observed endpoint; honor native EOT, flag mismatched NFE or quota when the prefix changes")
    if not ((eot is not None and eot==len(item["ids"]) and active==sum(quota) and min(quota)>0 and
            active-len(veto)>=quota[0]) and all(
        all(0<=j<eot and r["before"][j]==MASK and id_ not in detector.special
            for j,id_ in zip(r["positions"],r["proposed"])) for r in suffix)):
        return None
    add,rem=divmod(len(remask),len(suffix)-1)
    compensation=[0]+[add+(i<rem) for i in range(len(suffix)-1)]
    budget_extra=[q+a for q,a in zip(quota,compensation)]
    assert sum(budget_extra)==active+len(remask)
    budgets.update(compensation=compensation,remask=budget_extra,after_veto_eligible=active-len(veto))
    history=history[op["path"]]
    prohibited=set().union(*(set(k[2]+k[3]) for k in real.keys()|virtual.keys()))
    prohibited.update(remask_set)
    ordinary=match_control(state,remask,units,pair_units[1 if ref==first else 0],prohibited,history,F,S,L)
    geometry={k:item["geometry"][k] for k in ("g0","vision_start","vision_end","processed_shapes","raw_input_ids",
                    "full_prompt","image_sha256","prompt_embedding_sha256")}
    return dict(path=op["path"],F=F,image_id=item["image_id"],L=L,S=S,actual_nfe=item["nfe"],kind=target_sig[0],
        words=target_sig[1],left=first,right=second,reference=ref,forming=forming,remask=remask,veto=veto,
        first_virtual=int(op["T_virtual"]),state=state,virtual=forecast,history=[history[i] for i in remask],
        budget=budgets,ordinary=ordinary,source_artifact_sha256=item["sha256"],native_suffix=suffix,
        native_ids=item["ids"],native_raw_ids=item["raw_ids"],geometry=geometry,
        image=panel[item["image_id"]],offline_formation=op["T_real"],offline_lead=op["B_lead"],
        state_sha256=sha256(json.dumps(state,separators=(",",":")).encode()).hexdigest())


def main():
    p2=BASE/"PR2"
    m=read(p2/"pr2_manifest.json")
    assert m["completed_threshold_paths"]==16 and m["completed_fixed_paths"]==40
    inputs={}
    for name in ("threshold_plan.json","frozen_visual_facts.json","pr2_actionable_remask_opportunities.csv",
                 "pr2_historical_commitment_risk.csv","pr2_pr1_witness_75051.csv","pr2_threshold_generation_results.csv"):
        p=p2/name
        h=digest(p)
        assert (m["deliverable_sha256"]|m["frozen_sha256"])[f"PR2/{name}"]==h
        inputs[f"PR2/{name}"]=h
    p=BASE/"PR1/states.json.gz"
    assert digest(p)==m["source_sha256"]["PR1/states.json.gz"]
    inputs["PR1/states.json.gz"]=digest(p)
    with gzip.open(p,"rt") as f:
        trace=json.load(f)
    p2plan=read(p2/"threshold_plan.json")
    panel={r["image_id"]:r for r in p2plan["panel"]}
    facts={r["image_id"]:r for r in read(p2/"frozen_visual_facts.json")}
    p2meta={(int(r["image_id"]),int(r["L"])):r for r in rows(p2/"pr2_threshold_generation_results.csv")}
    images=selection_a(p2plan["panel"])
    a=[]
    for im in images:
        for L in (128,256):
            meta=p2meta[im["image_id"],L]
            assert meta["threshold_f1_pass"]=="True"
            nfe=int(meta["nfe"])
            assert 0<nfe<=L
            a.append(dict(image=im,L=L,reference=p2plan["f1"][str(L)][str(im["image_id"])],
                          threshold_path=meta["path"],threshold_nfe=nfe,arms={"A1":L,"A2":nfe}))
    detector=Detector(BASE.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",p2plan["tokenizer_sha256"])
    history=defaultdict(dict)
    for r in rows(p2/"pr2_historical_commitment_risk.csv"):
        if r["policy"]=="fixed":
            r={**r,"position":int(r["position"]),"forward":int(r["forward"]),"p":float(r["p"]),"entropy":float(r["entropy"]),
               "token":int(r["token"]),"historical_virtual_events":json.loads(r["historical_virtual_events"])}
            history[r["path"]][r["position"]]=r
    partial=[r for r in rows(p2/"pr2_actionable_remask_opportunities.csv") if r["policy"]=="fixed" and
             r["pending_selected_now"]!="[]" and int(r["B_remaining_observed_forwards"])>0]
    w=next(rows(p2/"pr2_pr1_witness_75051.csv"))
    exact=lambda x,k: json.loads(x[k])==json.loads(w[k])
    witness=next(x for x in partial if x["path"]==w["path"] and x["first_B"]==w["F"] and
                 x["kind"]=="R3" and exact(x,"first") and exact(x,"second") and json.loads(x["remask_positions"])==[156])
    selected=[freeze_b(trace,history,witness,panel,detector)]
    assert selected[0]
    excluded=[]; seen=set(); candidates=[]
    for x in sorted((r for r in partial if r["kind"]=="PARTIAL_PHRASE"),
          key=lambda r:(int(r["first_B"]),int(r["K"]),int(r["image_id"]),r["path"],r["first"],r["second"])):
        key=(x["path"],x["first_B"],x["remask_positions"],x["pending_selected_now"])
        if key in seen:
            continue
        seen.add(key)
        candidate=freeze_b(trace,history,x,panel,detector)
        if candidate:
            candidates.append(candidate)
        else:
            excluded.append(key)
    def rank(x):
        return (x["ordinary"] is None,x["F"],len(x["remask"]),x["image_id"],x["L"],x["S"],x["left"],x["right"])
    candidates.sort(key=rank)
    # First take one state per new image. A sixth state must be a new native
    # path. Priority to a prequalified ordinary span enhances support.
    for c in candidates:
        if len(selected)>=6:
            break
        if c["image_id"] not in {x["image_id"] for x in selected}:
            selected.append(c)
    for c in candidates:
        if len(selected)>=6:
            break
        if c["path"] not in {x["path"] for x in selected}:
            selected.append(c)
    for i,c in enumerate(selected,1):
        c["case_id"]=f"B{i:02}"
        c["ordinary_status"]="MATCHED" if c["ordinary"] else "NOT_RUN_NO_LEGAL_MATCH"
    jsonl(ROOT/"pr3_frozen_revision_states.jsonl",selected)
    eligible_counts=dict(pr2_partial_rows=len([r for r in partial if r["kind"]=="PARTIAL_PHRASE"]),
                         deduplicated_by_physical_action=len(seen),budget_and_trigger_eligible=len(candidates),
                         excluded_by_geometry_or_writes=len(excluded),matched_ordinary=sum(c["ordinary"] is not None for c in candidates))
    csvout(ROOT/"pr3_budget_validation.csv",[
        dict(case_id=c["case_id"],image_id=c["image_id"],path=c["path"],F=c["F"],native_observed_nfe=c["actual_nfe"],
             remaining_after_trigger=c["actual_nfe"]-c["F"],K=len(c["remask"]),veto=c["veto"],matching=c["ordinary_status"],
             matched_ordinary=c["ordinary"],native_writes=sum(c["budget"]["native"]),extra_natural_writes=len(c["remask"]),
             budget_status="CPU_CAPACITY_PASS_CONDITIONAL_ON_EOT_AND_LEGALITY",**c["budget"]) for c in selected])
    study=dict(A=a,B=selected,SHA=inputs,screen=eligible_counts,
        selection_b="Fixed-policy archived B geometry only, with the specified R3 witness. Partial four-word candidates selected without final formation or lead labels. Prefer valid same-K ordinary match, then earliest F, smaller K and stable image/path/coordinates. First pass unique images, sixth new path.",
        match_b="Same K, consecutive fully committed normal word(s) lacking any current lexical repeat membership; same coarse lexical classes, distance<=L/4, mean age gap<=ceil(S/8), mean historical confidence gap<=.20 and local MASK fraction gap<=.25.",
        timing_b="Share original trigger Forward. Commit or veto from original live masks. Remask after current writes. Only next Forward scores newly revoked positions.",
        compensation_b="Leave trigger and native quota untouched for non-remask arms. Over original remaining rounds add K / rounds evenly, extra remainder assigned to earliest rounds. Apply same frozen quotas to B2/B3/B4.",
        environment=p2plan["environment"],source_lock=p2plan["source_lock"],tokenizer_sha256=p2plan["tokenizer_sha256"],
        seed=p2plan["seed"],facts=[facts[i] for i in sorted({r['image_id'] for r in images}|{r['image_id'] for r in selected})])
    p=ROOT/"plan.json"
    p.write_text(json.dumps(study,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    (ROOT/"plan.sha256").write_text(digest(p)+"\n")
    print([(r["case_id"],r["path"],r["F"],r["kind"],r["remask"],r["veto"],r["ordinary_status"]) for r in selected])
    print(eligible_counts)


if __name__=="__main__":
    main()
