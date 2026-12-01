"""Integrate PR1's raw replay, archived distributions, and fixed-query timelines."""
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import shutil
from statistics import median, correlation

from common import HERE, PR0, LAYERS, MASK, MISSING, avg, digest, get_events, load_predictions, read, rows, save, table
from collision import FIELDS

RATIO_FIELDS=("ref_over_vis","local_c_over_vis","committed_over_vis","text_committed_mass")
REGION_METRICS=("mass","density","entropy","top1_abs","top4_abs","top8_abs","top1_cond","top4_cond","top8_cond")
BASE=("case_id","kind","state_id","path","image_id","forward","lead","side","view","q","layer")
FILES={
  "pr1_region_attention.csv":["state_id","status"],
  "pr1_attention_head_statistics.csv":["state_id","status"],
  "pr1_attention_matched_controls.csv":["state_id","matching_status"],
  "pr1_attention_redistribution.csv":["case_id","status"],
  "pr1_joint_dynamics.csv":["case_id","status"],
  "pr1_layerwise_entropy.csv":["state_id","status"],
  "pr1_layerwise_candidate_rank.csv":["state_id","status"],
}


def region_readout(panel):
    folder=HERE/"evidence_attention"/"run"
    states=panel["states"]
    flat=[];heads=[];qvalues={};validations=[]
    for s in states.values():
        file=folder/(s["state_id"]+".json")
        extra=HERE/"evidence_r2/run"/(s["state_id"]+".json")
        if extra.exists() and read(extra)["audit"]["status"]=="PASS":
            file=extra
        if not file.exists():
            validations.append(dict(state_id=s["state_id"],status="NOT_RUN"))
            continue
        r=read(file)
        audit=r["audit"]
        assert audit["state_id"]==s["state_id"] and audit["input_ids"]==s["frame"]["before"]
        audit["artifact_sha256"]=digest(file)
        validations.append(audit)
        for record in r["regions"]:
            for region,d in record["regions"].items():
                flat.append({k:record.get(k,audit.get(k)) for k in BASE}|dict(region=region,head=record["head"],status=audit["status"],
                    visual_mass_stable=record["visual_mass_stable"],**{k:record[k] for k in RATIO_FIELDS},**d))
        if audit["status"]!="PASS":
            continue
        key_fields=("case_id","kind","side","view","lead","q","layer")
        gi=defaultdict(list)
        for z in r["regions"]:
            gi[tuple(z[k] for k in key_fields)].append(z)
        for key,block in gi.items():
            base=dict(zip(key_fields,key,strict=True))|{i:audit[i] for i in ("state_id","image_id","forward","path")}
            assert len(block)==32 and {z["head"] for z in block}==set(range(32))
            by={}
            for region in block[0]["regions"]:
                group=[z["regions"][region] for z in block]
                n=group[0]["n"]
                out_row=base|dict(region=region,n_keys=n,number_heads=len(group),status="PASS")
                for metric in REGION_METRICS:
                    actual=[x[metric] for x in group if x[metric] is not None]
                    vals=dict(mean=avg(actual),median=median(actual) if actual else None,
                              min=min(actual,default=None),max=max(actual,default=None),eligible=len(actual))
                    out_row.update({f"{metric}_{k}":v for k,v in vals.items()})
                for field in RATIO_FIELDS:
                    valid=[v[field] for v in block if v[field] is not None]
                    out_row[f"{field}_mean"]=avg(valid)
                    out_row[f"{field}_median"]=median(valid) if valid else None
                    out_row[f"{field}_valid_heads"]=len(valid)
                unique={k:sum(x["entropy_status"]==k for x in group) for k in sorted(set(x["entropy_status"] for x in group))}
                out_row["conditional_entropy_status"]=unique
                heads.append(out_row)
                by[region]=out_row
            qvalues[base["case_id"],base["forward"],base["side"],base["view"],base["layer"]]=dict(
                regions=by,meta=base,ratios={k:avg(b[k] for b in block) for k in (
                    "ref_over_vis","local_c_over_vis","committed_over_vis","text_committed_mass")})
    table("pr1_region_attention.csv",flat,None if flat else FILES["pr1_region_attention.csv"])
    table("pr1_attention_head_statistics.csv",heads,None if heads else FILES["pr1_attention_head_statistics.csv"])
    matches=[]
    for a in panel["cases"]:
        ctl=a["control"]
        for f in a["steps"]:
            for layer in LAYERS:
                x=qvalues.get((a["case_id"],f,"repeat","retrospective",layer))
                y=qvalues.get((a["case_id"],f,"normal","matched_control",layer))
                if not x or not y or not ctl:
                    continue
                m=ctl["matches"][str(f)]
                for region,r in x["regions"].items():
                    normal=y["regions"][region]
                    result=dict(case_id=a["case_id"],kind=a["kind"],state_id=r["state_id"],image_id=a["image_id"],
                         path=a["path"],forward=f,lead=a["form"]-f,layer=layer,region=region,
                         q=a["q"],control_q=ctl["q"],repeat_keys=r["n_keys"],normal_keys=normal["n_keys"],
                         matching_status="STRICT" if m["strict"] else "WEAK",**m)
                    for metric in ("mass_mean","density_mean","entropy_mean","top8_cond_mean"):
                        a1,a2=r[metric],normal[metric]
                        result.update({f"repeat_{metric}":a1,f"normal_{metric}":a2,f"delta_{metric}":a1-a2 if a1 is not None and a2 is not None else None})
                    matches.append(result)
    table("pr1_attention_matched_controls.csv",matches,None if matches else FILES["pr1_attention_matched_controls.csv"])
    return validations,qvalues,matches


def lens_readout(panel):
    evidence=HERE/"evidence_lens/run/lens.json"
    if not evidence.exists():
        for name in ("pr1_layerwise_entropy.csv","pr1_layerwise_candidate_rank.csv"):
            table(name,[],FILES[name])
        return {},[],[]
    doc=read(evidence)
    if doc["audit"]["status"]=="COMPLETE":
        assert doc["audit"]["exact_logit_bytes"] and doc["audit"]["language_forwards"]==0
    archived={(d["path"],d["forward"],d["q"],d["layer"]):d for d in doc["layers"]}
    lens_rows=[]
    for s in panel["states"].values():
        for entry in s["entries"]:
            for v in entry["views"]:
                for layer in LAYERS:
                    row=archived.get((s["path"],s["forward"],v["q"],layer))
                    if row:
                        lens_rows.append(row|dict(state_id=s["state_id"],case_id=entry["case_id"],kind=entry["kind"],
                                           side=v["side"],view=v["view"],lead=entry["lead"],
                                           normalized_filtered_entropy=row["entropy"]/math.log(doc["audit"]["vocab"]),
                                           status="PASS_ARCHIVE_PROJECTION"))
    table("pr1_layerwise_entropy.csv",lens_rows,None if lens_rows else FILES["pr1_layerwise_entropy.csv"])
    output=[]
    for z in lens_rows:
        output.append({k:z[k] for k in ("state_id","case_id","kind","path","image_id","forward","lead","side","view",
                       "q","layer","top1","top5_ids","top5_probs","native_final_top1","matches_native_final_top1",
                       "future_id","future_probability","future_rank","raw_candidate_probability","raw_candidate_rank","status")})
    table("pr1_layerwise_candidate_rank.csv",output,None if output else FILES["pr1_layerwise_candidate_rank.csv"])
    hashes=doc["audit"].get("f1_hidden_hashes",{})
    f1=list(rows(HERE/"pr1_f1_archive_equivalence.csv"))
    for line in f1:
        left,right=hashes.get(line["left"]),hashes.get(line["right"])
        line["pre_norm_layer31_bytes_equal"]=left==right if left and right else None
        if left and left==right and line["same_input"]=="True":
            line["full_logit_comparison"]="IDENTICAL_ARCHIVED_LAYER31_AND_HEAD_INPUT_DETERMINISTIC_INFERENCE"
    table("pr1_f1_archive_equivalence.csv",f1)
    return doc["audit"],lens_rows,doc["pairs"]


def merge_collision(panel,lens_pairs):
    file=HERE/"archive_prediction_collision.csv"
    if not file.exists():
        return
    p=HERE/"pr1_prediction_collision.csv"
    with file.open() as original,p.with_suffix(".tmp").open("w",newline="") as f:
        shutil.copyfileobj(original,f)
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        for c in lens_pairs:
            shape=panel["paths"][c["path"]]
            state=panel["states"][c["state_id"]]["frame"]
            q,peer=c["q"],c["peer"]
            writer.writerow(dict(source="PR1_FULL_VOCAB_LOGIT_LENS",path=c["path"],image_id=c["image_id"],L=shape["L"],S=shape["S"],
                forward=c["forward"],q=q,peer=peer,distance=abs(q-peer),scope=c["view"],labels=c["kind"],layer=c["layer"],
                case_id=c["case_id"],side=c["side"],selection=c["selection"],state_id=c["state_id"],
                top1_equal=c["deterministic_top1_equal"],full_js=c["full_js"],normalized_similarity=1-c["full_js"]/math.log(2),
                complete_collision=c["full_collision"],top5_jaccard=c["top5_jaccard"],commit_state="both_mask",
                native_planned_n=sum(j in state["positions"] for j in (q,peer))))
    p.with_suffix(".tmp").replace(p)


def linear_corr(x,y,z):
    data=[(v[x],v[y]) for v in z if v[x] is not None and v[y] is not None]
    n=len(data)
    if n<3 or any(len(set(d))<2 for d in zip(*data)):
        return None,n
    return correlation(*zip(*data)),n


def timeline(panel,qvalues,layers,lens_pairs):
    predictions=load_predictions()
    native=read(HERE/"states.json.gz")
    layer_index={(d["case_id"],d["side"],d["view"],d["forward"],d["layer"]):d for d in layers}
    sim=defaultdict(list)
    for pair in lens_pairs:
        k=pair["case_id"],pair["side"],pair["view"],pair["forward"],pair["layer"]
        sim[k].append(pair)
    redistribution=[];joint=[]
    tfile=HERE/"pr1_event_timelines.jsonl"
    with tfile.open("w") as fo:
        for a in panel["cases"]:
            p=native[a["path"]]
            comp=[dict(side="repeat",view="retrospective",q=a["q"],local=a["local"],ref=a["ref"])]
            if a["control"]:
                comp.append(dict(side="normal",view="matched_control",**a["control"]))
            for view in comp:
                side,v,q=view["side"],view["view"],view["q"]
                points=[]
                for f in p["trace"]:
                    step,x=f["forward"],f["before"]
                    features=predictions[a["path"]][step].get(q)
                    ref_live=[i for i in view["ref"] if x[i]!=MASK]
                    local_live=[i for i in view["local"] if x[i]!=MASK]
                    detail={}
                    for layer in LAYERS:
                        item=qvalues.get((a["case_id"],step,side,v,layer))
                        stat=layer_index.get((a["case_id"],side,v,step,layer))
                        if stat is not None and stat["q"]!=q:
                            stat=None
                        collision=[m for m in sim.get((a["case_id"],side,v,step,layer),[]) if m["q"]==q]
                        detail[str(layer)]=dict(offline_attention=item or MISSING,
                                                projected_readout=stat or MISSING,full_prediction_pairs=collision or MISSING)
                    points.append(dict(forward=step,before=x,after=f["after"],q_token_before=x[q],reference_visible=ref_live,
                        local_component_committed=local_live,mask_positions=[i for i,y in enumerate(x) if y==MASK],
                        native_plan=f["positions"],native_commits=[i for i in f["positions"] if x[i]==MASK and f["after"][i]!=MASK],
                        native_q_prediction=features or MISSING,analysis=detail))
                fo.write(json.dumps(dict(case_id=a["case_id"],kind=a["kind"],view=v,side=side,path=a["path"],
                    image_id=a["image_id"],form=a["form"],reference_original=view["ref"],target_local=view["local"],q=q,
                    text=p["text"],points=points),ensure_ascii=False,allow_nan=False)+"\n")
                for layer in LAYERS:
                    values=[]
                    for u in points:
                        f=u["forward"]
                        obs=qvalues.get((a["case_id"],f,side,v,layer))
                        if obs is None:
                            continue
                        rr=obs["regions"]
                        pred=u["native_q_prediction"]
                        ps=[y for y in sim.get((a["case_id"],side,v,f,31),[]) if y["q"]==q]
                        groups=dict(case_id=a["case_id"],image_id=a["image_id"],kind=a["kind"],path=a["path"],
                                    side=side,layer=layer,forward=f,lead=a["form"]-f,record="STATE")
                        values.append(groups|dict(visual=rr["VIS"]["mass_mean"],ref=rr["REF"]["mass_mean"],local_c=rr["LOCAL-C"]["mass_mean"],
                            committed=obs["ratios"]["text_committed_mass"],ref_density=rr["REF"]["density_mean"],local_density=rr["LOCAL-C"]["density_mean"],
                            ref_key_count=rr["REF"]["n_keys"],local_key_count=rr["LOCAL-C"]["n_keys"],entropy=pred["entropy"] if pred!=MISSING else None,
                            confidence=pred["confidence"] if pred!=MISSING else None,
                            top1=pred["prediction"] if pred!=MISSING else None,
                            planned=q in u["native_plan"],q=q,local_committed=len(u["local_component_committed"]),
                            pair_similarity=next((1-e["full_js"]/math.log(2) for e in ps if e["selection"] in
                                                  ("FINAL_ALIGNED_PAIR","NORMAL_SPAN_PAIR")),None)))
                    joint.extend(values)
                    for p1,p2 in zip(values,values[1:]):
                        d={k:p2[k]-p1[k] if p2[k] is not None and p1[k] is not None else None
                           for k in ("visual","ref","local_c","committed","ref_density","local_density","entropy","pair_similarity")}
                        redistribution.append({k:p2[k] for k in ("case_id","image_id","kind","path","side","layer","q")}
                           |dict(f_from=p1["forward"],f_to=p2["forward"],changed_top1=p2["top1"]!=p1["top1"],
                                 ref_keys_before=p1["ref_key_count"],ref_keys_after=p2["ref_key_count"],
                                 local_keys_before=p1["local_key_count"],local_keys_after=p2["local_key_count"],**{f"delta_{k}":x for k,x in d.items()}))
                    def first_interval(which):
                        return next(([a["forward"],b["forward"]] for a,b in zip(values,values[1:]) if which(a,b)),None)
                    joint.append(dict(case_id=a["case_id"],kind=a["kind"],image_id=a["image_id"],path=a["path"],
                        side=side,layer=layer,record="FIRST_OBSERVED_CHANGE_WITHIN_SAMPLED_INTERVAL",
                        first_vis_drop=first_interval(lambda a,b:b["visual"]<a["visual"]),
                        first_ref_gain=first_interval(lambda a,b:b["ref"]>a["ref"]),
                        first_local_gain=first_interval(lambda a,b:b["local_c"]>a["local_c"]),
                        first_entropy_drop=first_interval(lambda a,b:a["entropy"] is not None and b["entropy"] is not None and b["entropy"]<a["entropy"]),
                        first_top1_change=first_interval(lambda a,b:b["top1"]!=a["top1"])))
                    for x,y in (("visual","ref"),("visual","local_c"),("ref","entropy"),("local_c","entropy"),
                                ("pair_similarity","entropy"),("pair_similarity","planned")):
                        c,n=linear_corr(x,y,values)
                        joint.append(dict(case_id=a["case_id"],kind=a["kind"],image_id=a["image_id"],path=a["path"],
                          side=side,layer=layer,record="WITHIN_FIXED_QUERY_DESCRIPTIVE_CORRELATION",x=x,y=y,
                          observations=n,pearson=c))
    table("pr1_attention_redistribution.csv",redistribution,None if redistribution else FILES["pr1_attention_redistribution.csv"])
    table("pr1_joint_dynamics.csv",joint,None if joint else FILES["pr1_joint_dynamics.csv"])
    return joint,redistribution


def main():
    panel=read(HERE/"frozen_panel.json")
    assert digest(HERE/"frozen_panel.json")==read(HERE/"frozen_panel_seal.json")["sha256"]
    analysis_panel=panel
    extra=HERE/"evidence_r2/run/attention_complete.json"
    if extra.exists() and read(extra)["passing"]==8:
        patch=read(HERE/"r2_full_panel.json")
        assert digest(HERE/"r2_full_panel.json")==read(HERE/"r2_full_panel_seal.json")["sha256"]
        cases={c["case_id"]:c for c in patch["cases"]}
        analysis_panel=panel|dict(cases=[cases.get(c["case_id"],c) for c in panel["cases"]],
                                  states=panel["states"]|patch["states"])
    validations,q,matches=region_readout(analysis_panel)
    audit,projected,pairs=lens_readout(panel)
    merge_collision(panel,pairs)
    joint,red=timeline(analysis_panel,q,projected,pairs)
    original=[read(f)["audit"] for f in sorted((HERE/"evidence_attention/run").glob("*_F*.json"))]
    corrected=[read(f)["audit"] for f in sorted((HERE/"evidence_r2/run").glob("*_F*.json"))]
    save("pr1_state_validation.json",dict(lens=audit,original_replay=original,current_r2_geometry_replay=corrected,native_replay=validations))
    cost=[dict(phase="CPU_ARCHIVE",actual_forward=0,status="COMPLETE",reused_native_paths=40)]
    if audit:
        cost.append(dict(phase="ARCHIVED_HIDDEN_LENS",actual_forward=0,status=audit["status"],
                         seconds=audit.get("seconds"),peak_reserved_mib=audit.get("peak_reserved_mib"),
                         projected_query_layers=audit.get("projected_query_layers")))
    for d in original+corrected:
        cost.append(dict(phase="ATTENTION_R2_GEOMETRY_CORRECTION" if d.get("same_state_reference_readout") else "ATTENTION_REPLAY",state_id=d["state_id"],actual_forward=d.get("actual_nfe",0),
                     seconds=d.get("seconds"),peak_reserved_mib=d.get("reserved_mib"),status=d["status"]))
    initial=HERE/"evidence_lens/run/failed.json"
    if initial.exists():
        why=read(initial)["reason"]
        cost.append(dict(phase="ATTENTION_INITIAL_ATTEMPT",actual_forward=0,status="FAILED_BEFORE_REPLAY",reason=why))
    if (HERE/"evidence_attention_abort/run/failed.json").exists():
        cost.append(dict(phase="ATTENTION_ASSERTION_ABORT",actual_forward=0,attempted_partial_forward=1,
                         status="ABORTED_BEFORE_FIRST_LAYER_SDPA",reason="The native forward constructed an empty transient DynamicCache; observer now uses explicit use_cache=False. Successful paths verified exact." ))
    table("pr1_cost_report.csv",cost)
    report_summary=dict(attention_states=len(validations),attention_pass=sum(d["status"]=="PASS" for d in validations),
        replay_nfe=sum(d.get("actual_nfe",0) for d in original+corrected),r2_corrected_pass=sum(d["status"]=="PASS" for d in corrected),
        lens_rows=len(projected),lens_pairs=len(pairs),
        strict_match_frames=len({(p["case_id"],p["forward"]) for p in matches if p["matching_status"]=="STRICT"}),
        strict_match_images=len({p["image_id"] for p in matches if p["matching_status"]=="STRICT"}))
    save("analysis_summary.json",report_summary)

if __name__=="__main__":
    main()
