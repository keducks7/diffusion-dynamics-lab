"""Offline reports for each experiment group. No model forwards."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import re
from statistics import mean, median
import sys

from records import (EOT, MASK, PROTOCOL, STUDY, append, committed, fingerprint, read, rows, save, sha,
                     table, validate_path)

sys.path[1:1] = [str(STUDY/"PR2"),str(STUDY)]
from virtual import Detector
import e1

CONTENT={"R1","R2","R3"}
GROUP={"R1":"G2","R2":"G3","R3":"G4"}
CLAIMS={"NOVEL_SUPPORTED","REPEATED_SUPPORTED","CONTRADICTED","UNVERIFIABLE","NON_VISUAL","UNPARSED"}
P_BINS=(0.,.3,.5,.7,.9,.95,1.00000001)
DYNAMICS=("entropy","p_max","margin_probability","margin_logit","stable_2","stable_4","stable_8",
          "temporal_js","consecutive")
VISUAL=("mass","visual_entropy","top01","top05","top10","effective_visual_tokens","drift")
HORIZONS=PROTOCOL["detection"]["horizons"]


def finite_mean(values):
    clean=[v for v in values if type(v) in (float,int) and math.isfinite(v)]
    return mean(clean) if clean else None


def trim(ids):
    return ids[:ids.index(EOT)] if EOT in ids else ids


def forecast(det, ids, boundary=None):
    # Use only an actual EOT to bound the live window. A predicted EOT is just
    # a segmentation boundary for Detector, never an imposed terminal output.
    region=ids if boundary is None else ids[:boundary]
    return det.run(tuple(region))


def safe_text_facts(r, review, det):
    if review is None or review.get("status")!="REVIEWED":
        return [],dict(review_status="PENDING_REVIEW",reviewer_type=None)
    if review.get("text_digest")!=fingerprint(r["text"]) or review.get("image_sha256")!=r["image_sha256"]:
        raise ValueError(f"Annotation belongs to another output: {r['path']}")
    if review["reviewer_type"] not in ("HUMAN_INDEPENDENT","ASSISTANT","AUTOMATED"):
        raise ValueError("Explicit reviewer type is required")
    encoded=det.tokenizer.encode(r["text"],add_special_tokens=False)
    exact=encoded.ids==r["ids"] and "\ufffd" not in r["text"]
    claims=sorted(review["claims"],key=lambda c:c["chars"])
    seen={}
    result=[]
    for c in claims:
        a,b=c["chars"]
        status=c["label"]
        if not 0<=a<b<=len(r["text"]) or status not in CLAIMS or r["text"][a:b]!=c["quote"]:
            raise ValueError(f"Invalid reviewed claim in {r['path']}")
        if not c.get("fact_id") or not c.get("type"):
            raise ValueError("Each reviewed proposition needs an identity and type")
        positions=[i for i,(lo,hi) in enumerate(encoded.offsets) if lo<hi and lo<b and hi>a] if exact else []
        legal=bool(positions) and all(
            r["ids"][i] not in det.special
            and not r["text"][encoded.offsets[i][0]:a].strip()
            and not r["text"][b:encoded.offsets[i][1]].strip()
            for i in positions)
        fact=c["fact_id"]
        parent=seen.get(fact)
        if status=="REPEATED_SUPPORTED" and (parent is None or parent["label"]!="NOVEL_SUPPORTED"):
            raise ValueError(f"Repeat lacking reviewed supported predecessor: {fact}")
        if status=="NOVEL_SUPPORTED" and parent is not None:
            raise ValueError(f"Review labels a repeated identity novel: {fact}")
        rec=dict(c,positions=positions if legal else [],token_mapping="EXACT" if legal else "MISSING",
                 reference=parent["positions"] if parent else [],
                 repeated_unsupported=bool(parent and status in ("CONTRADICTED","UNVERIFIABLE")
                                           and parent["label"]==status))
        result.append(rec)
        seen.setdefault(fact,rec)
    count=Counter(c["label"] for c in claims)
    rep=count["REPEATED_SUPPORTED"]
    supported=count["NOVEL_SUPPORTED"]+rep
    return result,dict(review_status="REVIEWED",reviewer_type=review["reviewer_type"],
         semantic_positive=bool(rep) if supported else None,semantic_ratio=rep/supported if supported else None,
         semantic_denominator=supported,unique_supported=count["NOVEL_SUPPORTED"],repeated_supported=rep,
         repeated_unsupported=sum(c["repeated_unsupported"] for c in result),false_facts=count["CONTRADICTED"],
         unverifiable_facts=count["UNVERIFIABLE"],unparsed=count["UNPARSED"],language=review.get("language"),
         refusals=review.get("refusal"),invalid_output=review.get("invalid"),
         supported_fact_ids=sorted({c["fact_id"] for c in claims if c["label"]=="NOVEL_SUPPORTED"}),
         shared_fact_inventory_sha256=review.get("shared_fact_inventory_sha256"))


def per_event(key, group, t_real, tv, tp, reference, target, source):
    return dict(event_id=fingerprint([key,source]),kind=key[0],group=group,t_real=t_real,
                t_virtual=tv,t_planned=tp,reference=list(reference),target=list(target),signature=list(key[1]),
                source=source)


def events_and_candidates(r, det, facts):
    trace=r["trace"]
    first={}
    observed={}
    writing={}
    formed={}
    prefixes=[]
    for f in trace:
        step=f["forward"]
        for j,tid in committed(f):
            writing[j]=step
        stop_before=len(trim(f["before"]))
        real=forecast(det,f["before"],stop_before)[0]
        virtual=forecast(det,f["virtual"],stop_before)[0] if f.get("virtual") is not None else {}
        planned=forecast(det,trim(f["planned"]))[0]
        after=forecast(det,trim(f["after"]))[0]
        for key in after:
            formed.setdefault(key,step)
        for kind,view in (("VIRTUAL",virtual),("PLANNED",planned)):
            for key in view:
                if key not in real:
                    first.setdefault((kind,key),step)
        prefixes.append((f,real,virtual,planned))
    final,invalid,units,word_count=forecast(det,r["ids"])
    lexical_flags=e1.content_metrics(r["text"])
    closed=[]
    for m in e1.SENTENCE.finditer(r["text"]):
        terminal=e1.TERMINAL.match(r["text"],m.end())
        value=tuple(w.casefold() for w in re.findall(e1.WORD,m.group()))
        if terminal and len(value)>=4 and (len(terminal.group())<3 or set(terminal.group())!={"."}):
            closed.append(value)
    r3_pairs=sum(n*(n-1)//2 for n in Counter(closed).values())
    flags=dict(R1=bool(lexical_flags["R1"]) if lexical_flags["content_words"] else None,
               R2=bool(lexical_flags["R2"]) if lexical_flags["content_words"] else None,
               R3=bool(r3_pairs) if len(closed)>=2 else None)
    descriptors=[]
    common=dict(path=r["path"],image_id=r["image_id"],config=r["config"])
    for event in e1.spans(r["text"]):
        kind=event["kind"]
        if event["type"]=="S":kind="R3"
        elif kind=="R3":continue
        if kind in CONTENT:
            descriptors.append(dict(**common,kind=kind,source="CONTENT_TEXT",char_first=event["first_chars"],
                                    char_later=event["later_chars"],text=event["later_text"]))
    active=Counter()
    groups=[]
    for key in final:
        kind,terms,left,right=key
        if kind in GROUP or kind=="R1_FUNCTION":
            groups.append(per_event(key,GROUP.get(kind,"FUNCTION"),formed.get(key),
                                    first.get(("VIRTUAL",key)),first.get(("PLANNED",key)),left,right,"TOKEN_ALIGNED"))
            for j in right:active[kind,j]+=1
    for c in facts:
        if not c["positions"]:continue
        pos=c["positions"]
        if not all(j in writing for j in pos):continue
        if c["label"]=="NOVEL_SUPPORTED":
            g="G1"
        elif c["label"]=="REPEATED_SUPPORTED":
            g="G5" if all(v is False for v in flags.values()) else "SEMANTIC_OVERLAP_OR_UNKNOWN"
            for j in pos:active["SEMANTIC",j]+=1
        else:
            continue
        form=max(writing[j] for j in pos)
        groups.append(per_event(("SEMANTIC",(c["fact_id"],),tuple(c["reference"]),tuple(pos)),g,form,None,None,
                                c["reference"],pos,"REVIEWED_FACT"))
    observations=[]
    for f,real,virtual,planned in prefixes:
        step=f["forward"]
        keys=(virtual.keys()|planned.keys())-real.keys()
        if f.get("virtual") is None:continue
        ordered=sorted(k for k in keys if k[0] in CONTENT or k[0]=="PARTIAL_PHRASE")
        for key in ordered:
            kind,terms,left,right=key
            t=formed.get(key)
            risk=tuple(j for j in sorted(set(left+right)) if f["before"][j]==MASK)
            if not risk:continue
            disappeared=key not in final and t is None and not invalid
            prev_unresolved=bool(t is not None and t<step)
            if prev_unresolved:continue
            status="PERSISTENT" if key in final and t is not None else "NATURALLY_DISAPPEARED" if disappeared else "UNRESOLVED"
            origin="PLANNED" if key in planned else "VIRTUAL"
            if step==first.get((origin,key)) and status!="UNRESOLVED":
                let="G7" if status=="PERSISTENT" else "G6"
                event=per_event(key,let,t,first.get(("VIRTUAL",key)),first.get(("PLANNED",key)),left,risk,origin)
                # Naturally disappearing has no real t; align this group to the candidate's first frame.
                groups.append(dict(event,observation_anchor=step,candidate_status=status))
            for j in risk:
                observed[step,j]=max(observed.get((step,j),0),2 if key in planned else 1)
            if step!=first.get((origin,key)):
                continue
            observations.append(dict(task="B",forward=step,kind=kind,origin=origin,query_positions=list(risk),
                 event_id=fingerprint(key),candidate_status=status,label_time=t,
                 horizons={h:(bool(step<=t<step+h) if t is not None and t>=step else
                               False if status=="NATURALLY_DISAPPEARED" else None) if step+h-1<=r["nfe"] else None
                           for h in HORIZONS},
                 lexical=float(key in planned)+1.,reference=[j for j in left if f["before"][j]!=MASK]))
    opportunity={}
    for e in groups:
        if e["group"] not in ("G2","G3","G4") or e["t_real"] is None:
            continue
        for j in e["target"]:
            opportunity[j]=min(opportunity.get(j,e["t_real"]),e["t_real"])
    for f,_,_,_ in prefixes:
        step=f["forward"]
        eligible=[j for j in f.get("eligible",[]) if f["before"][j]==MASK]
        # Systematic position sample chosen before offline repeat labels are consulted.
        sample=eligible if len(eligible)<=8 else [eligible[k*len(eligible)//8] for k in range(8)]
        for j in sample:
            t=opportunity.get(j)
            observations.append(dict(task="A",forward=step,kind="MASK_POSITION",origin="ELIGIBLE",query_positions=[j],
                 event_id=f"mask_{j}",candidate_status="MAPPED_POSITIVE" if t is not None else "NEGATIVE_OR_UNKNOWN",
                 label_time=t,lexical=observed.get((step,j),0),reference=[],
                 eligible_population=len(eligible),sampled_positions=len(sample),
                 horizons={h:(step<=t<step+h if t is not None else False if not invalid else None)
                           if step+h-1<=r["nfe"] else None for h in HORIZONS}))
    out=dict(flags, raw_adjacent_pairs=sum(a==b for a,b in zip(r["ids"],r["ids"][1:])),
             content_r1r2_coverage=lexical_flags["repeat_coverage_R1_R2"],r3_pairs=r3_pairs,
             mapped_word_count=word_count,invalid_token_runs=invalid,
             detected_text_events=dict(Counter(e["kind"] for e in descriptors)),
             aligned_events=dict(Counter(g["kind"] for g in groups if g["source"]=="TOKEN_ALIGNED")))
    return out,groups,descriptors,observations,active,units


def attach_visual(out,r,needed):
    files=[]
    for dirname in ("measured","replays"):
        p=out/"groups"/r["config"]/dirname/f'{r["path"]}.attention.jsonl.gz'
        rec=p.with_name(f'{r["path"]}.json.gz')
        if p.exists() and rec.exists():
            matching=read(rec) if dirname=="replays" else r
            if matching["ids"]!=r["ids"] or matching["nfe"]!=r["nfe"] or sha(p)!=matching["attention_sha256"]:
                raise ValueError("Attention provenance or exact trajectory mismatch")
            files.append((p,dirname))
    by_query=defaultdict(dict)
    for p,source in files:
        for obs in rows(p):
            k=(obs["forward"],obs["query"])
            if k in needed:
                by_query[k][obs["layer"]]=dict(obs,observation_source=source)
    return by_query


def confidence_rows(r,active,units):
    used=[]
    word_roles=defaultdict(set)
    for w,positions in units:
        for j in positions:word_roles[j].add("FUNCTION" if w in e1.FUNCTION else "CONTENT")
    for f in r["trace"]:
        step=f["forward"]
        stop=len(trim(r["raw_ids"]))
        by_pos=dict(zip(f.get("positions",[]),f.get("commit_probabilities",[]),strict=True))
        pred={p["pos"]:p for p in f["predictions"]}
        for j,token in committed(f):
            if j>=stop:continue
            p=by_pos.get(j)
            by=pred.get(j,{})
            bin_idx=next((i for i,(left,right) in enumerate(zip(P_BINS,P_BINS[1:])) if left<=p<right),None) if p is not None else None
            used.append(dict(path=r["path"],image_id=r["image_id"],config=r["config"],query=j,forward=step,id=token,
                 confidence=p,entropy=by.get("entropy"),bin=bin_idx,word_role="+".join(sorted(word_roles[j])) or "UNMAPPED",
                 commit_mode="FALLBACK" if f["fallback"] else "PASSED" if f["fallback"] is False else "FIXED",
                 **{k:bool(active[k,j]) for k in ("R1","R1_FUNCTION","R2","R3","SEMANTIC")}))
    return used


def measure_record(out,r,det,review,streams):
    validate_path(r)
    facts,sem=safe_text_facts(r,review,det)
    metrics,events,descriptors,candidates,active,units=events_and_candidates(r,det,facts)
    predicted={(f["forward"],p["pos"]):p for f in r["trace"] for p in f.get("predictions",[])}
    used=confidence_rows(r,active,units)
    commit_by={a["query"]:a for a in used}
    context=dict(path=r["path"],image_id=r["image_id"],config=r["config"])
    repeats={i for e in events if e["group"]!="G1" for i in e["target"]}
    normal=sorted({i for e in events if e["group"]=="G1" for i in e["target"]}-repeats)
    needed=set()
    matched=[]
    windows=[]
    f_index={f["forward"]:f for f in r["trace"]}
    for e in events:
        t=e.get("observation_anchor",e["t_real"])
        if t is not None:
            for step in range(max(1,t-4),min(r["nfe"],t+4)+1):
                f=f_index[step]
                for q in e["target"]:
                    state="COMMIT" if (step,q) in predicted and q in f["positions"] else (
                           "PRE_MASK" if f["before"][q]==MASK else "POST_COMMIT")
                    if state in ("COMMIT","PRE_MASK") and f["before"][q]==MASK:
                        state="PRE_MASK" if q not in f["positions"] else "COMMIT"
                    info=dict(**context,event_id=e["event_id"],group=e["group"],kind=e["kind"],
                              forward=step,delta=step-t,query=q,query_state=state,
                              anchor="FIRST_CANDIDATE" if "observation_anchor" in e else "EARLIEST_ALIGNED_REAL",
                              reference=e["reference"])
                    windows.append(info)
                    needed.add((step,q))
                    if e["group"] not in ("G1","G6") and normal:
                        def ratio(pos):
                            block=f["before"][max(0,pos-8):pos+9]
                            return block.count(MASK)/len(block)
                        role=commit_by.get(q,{}).get("word_role")
                        matches=[(abs(q-i),abs(ratio(q)-ratio(i)),i) for i in normal if
                          i!=q and (f["before"][i]==MASK)==(f["before"][q]==MASK)
                          and (i in f["positions"])==(q in f["positions"])
                          and commit_by.get(i,{}).get("word_role")==role]
                        if matches:
                            distance,delta,i=min(matches)
                            bounds=PROTOCOL["matching"]
                            if distance<=bounds["position_max"] and delta<=bounds["local_mask_ratio_max"]:
                                needed.add((step,i))
                                matched.append(dict(**info,control=i,position_delta=distance,global_mask_ratio=f["mask_ratio"],
                                     local_mask_ratio_delta=delta,word_role=role,match_status="SAME_IMAGE_STEP_STATE_ROLE",
                                     fact_type_match=None,span_length_match=None))
        written=[commit_by[j] for j in e["target"] if j in commit_by]
        confidences=[x["confidence"] for x in written if x["confidence"] is not None]
        need=len(set(e["target"]))
        append(streams["events"],dict(**context,**e,expected_target_positions=need,
             observed_target_confidence=len(confidences),mean_confidence=finite_mean(confidences),
             min_confidence=min(confidences) if confidences else None,
             confidence_ge_090_count=sum(p>=.9 for p in confidences),confidence_ge_095_count=sum(p>=.95 for p in confidences),
             fallback_count=sum(x["commit_mode"]=="FALLBACK" for x in written),
             content_positions=sum(x["word_role"]=="CONTENT" for x in written),
             function_positions=sum(x["word_role"]=="FUNCTION" for x in written),
             no_fallback=not any(x["commit_mode"]=="FALLBACK" for x in written) if len(confidences)==need and need else None,
             all_confidence_ge_090=all(p>=.9 for p in confidences) if len(confidences)==need and need else None))
    for c in candidates:
        needed.update((c["forward"],j) for j in c["query_positions"])
    vis=attach_visual(out,r,needed)
    def av(obs):
        if not obs:return {name:None for name in VISUAL}
        result={name:finite_mean(finite_mean(x[name]) for x in obs.values()) for name in VISUAL}
        result["reference_mass"]=finite_mean(finite_mean(x["region_mass"]["reference"]) for x in obs.values()
                               if x["reference_annotation"] and x["region_count"]["reference"])
        return result
    for l in windows:
        t,q=l["forward"],l["query"]
        val=predicted.get((t,q),{})
        append(streams["uncertainty"],dict(**l,**{name:val.get(name) for name in DYNAMICS},
             observed_lengths={k:val.get(f"observed_{k}") for k in (2,4,8)}))
        for record in vis.get((t,q),{}).values():
            append(streams["attention"],dict(**l,features=record))
    for pair in matched:
        t,i,q=pair["forward"],pair["control"],pair["query"]
        append(streams["matched"],dict(**pair,risk_features=av(vis.get((t,q))),control_features=av(vis.get((t,i))),
               risk_entropy=predicted.get((t,q),{}).get("entropy"),control_entropy=predicted.get((t,i),{}).get("entropy")))
    for c in candidates:
        step=c["forward"]
        qs=c["query_positions"]
        previous=[predicted.get((step,j),{}) for j in qs]
        vision=[av(vis.get((step,j))) for j in qs]
        append(streams["risk"],dict(**context,**c,
          features={**{k:finite_mean(v.get(k) for v in previous) for k in DYNAMICS},
                    **{k:finite_mean(v.get(k) for v in vision) for k in (*VISUAL,"reference_mass")}, "lexical":c["lexical"]}))
    for x in used:append(streams["commits"],x)
    for x in descriptors:append(streams["text_events"],x)
    for f in r["trace"]:
        append(streams["trace"],dict(**context,**f))
    for c in facts:
        append(streams["facts"],dict(**context,**c,reviewer_type=sem["reviewer_type"],
               complete_by=max((commit_by[j]["forward"] for j in c["positions"]), default=None)
               if c["positions"] and all(j in commit_by for j in c["positions"]) else None))
    append(streams["query_plan"],dict(path=r["path"],plan=_reference_plan(windows,r)))
    fallbacks=sum(f["fallback"] is True for f in r["trace"])
    semantic=sem.get("semantic_positive")
    sem["pure_semantic"]=(semantic and not any(metrics[k] for k in CONTENT)) if semantic is not None and all(
        metrics[k] is not None for k in CONTENT) else None
    return dict(**context,**metrics,**sem,text=r["text"],effective_tokens=len(r["ids"]),actual_nfe=r["nfe"],
         content_tokens_per_forward=len(r["ids"])/r["nfe"],fallback_forwards=fallbacks if r["tau"] else None,
         fallback_forward_ratio=fallbacks/r["nfe"] if r["tau"] else None,
         fallback_token_ratio=sum(x["commit_mode"]=="FALLBACK" for x in used)/len(used) if r["tau"] and used else None,
         unique_write_counts=sorted({len(committed(f)) for f in r["trace"]}),
         every_round_single_write=all(len(committed(f))==1 for f in r["trace"]),
         nfe_source="ACTUAL_MODEL_HOOK",latency=r.get("total_path_seconds"),peak_reserved_mib=r.get("peak_reserved_mib"),
         peak_allocated_mib=r.get("peak_allocated_mib"),runtime=r.get("runtime"))


def _reference_plan(windows,r):
    plan=defaultdict(lambda:defaultdict(set))
    for w in sorted(windows,key=lambda x:(abs(x["delta"]),x["event_id"],x["query"])):
        lookup=plan[w["forward"]]
        q=w["query"]
        if len(lookup)>=64 and q not in lookup:
            continue
        lookup[q].update(i for i in w["reference"] if r["trace"][w["forward"]-1]["before"][i]!=MASK)
    return {f:{q:sorted(v) for q,v in lookup.items()} for f,lookup in plan.items()}


def summarize_group(output,records,expected):
    path=output/"generation_results.jsonl"
    with path.open("w",encoding="utf-8") as dst:
        for r in records:append(dst,r)
    metrics={}
    for kind in ("R1","R2","R3","semantic_positive","pure_semantic"):
        known=[r[kind] for r in records if r.get(kind) is not None and not r.get("invalid_output") and not r.get("refusals")]
        k=sum(known); n=len(known)
        metrics[kind]={"positive":k,"denominator":n,"missing":len(records)-n,"wilson95":wilson(k,n)}
    summary=dict(expected=expected,completed=len(records),metrics=metrics,semantic_reviewed=sum(r["review_status"]=="REVIEWED" for r in records),
                 **{k:finite_mean(r.get(k) for r in records) for k in ("semantic_ratio","unique_supported","false_facts","unverifiable_facts",
                 "effective_tokens","actual_nfe","content_tokens_per_forward","fallback_token_ratio","fallback_forward_ratio","latency","peak_reserved_mib")})
    save(output/"group_summary.json",summary)
    table(output/"cost_report.csv",[{k:r[k] for k in ("path","image_id","config","actual_nfe","effective_tokens",
          "content_tokens_per_forward","fallback_token_ratio","fallback_forward_ratio","latency","peak_reserved_mib","peak_allocated_mib",
          "every_round_single_write","runtime")} for r in records])
    return summary


def wilson(k,n):
    if not n:return None
    z=1.95996398454
    center=(k/n+z*z/(2*n))/(1+z*z/n)
    margin=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-margin),min(1.,center+margin)]


def write_wide_csv(dest, source):
    import csv
    import json
    fields=list(dict.fromkeys(k for row in rows(source) for k in row)) or ["status"]
    with dest.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fields)
        writer.writeheader()
        for r in rows(source):
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,tuple,dict)) else v
                             for k,v in r.items()})


def main(args):
    from contextlib import ExitStack
    output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest=read(args.run/"manifest.json")
    det=Detector(args.tokenizer,read(args.run/"model_revision.json")["tokenizer_sha256"])
    reviews={}
    if args.review:
        for r in rows(args.review):
            if r["path"] in reviews:raise ValueError(f"Duplicate review {r['path']}")
            reviews[r["path"]]=r
    paths=defaultdict(list)
    for t in manifest["tasks"]:paths[t["config"]].append(t)
    total=[]
    status={}
    for cfg,tasks in paths.items():
        if args.config and cfg not in args.config:continue
        target=output/cfg
        target.mkdir()
        records=[]
        with ExitStack() as stack:
            streams={k:stack.enter_context((target/n).open("w",encoding="utf-8")) for k,n in {
                "trace":"token_commit_trace.jsonl","events":"event_details.jsonl","text_events":"content_text_events.jsonl",
                "uncertainty":"uncertainty_rows.jsonl","attention":"attention_rows.jsonl","matched":"matched_rows.jsonl",
                "facts":"semantic_fact_annotations.jsonl","risk":"detection_input.jsonl","commits":"confidence_at_commit.jsonl",
                "query_plan":"reference_query_plan.jsonl","review":"semantic_review_queue.jsonl"}.items()}
            for t in tasks:
                path=args.run/"groups"/cfg/"measured"/f'{t["path"]}.json.gz'
                if not path.exists():continue
                r=read(path)
                if r["status"]!="COMPLETE" or r["path"]!=t["path"] or r["image_sha256"]!=t["image"]["image_sha256"]:
                    raise ValueError("Measured path does not match frozen task")
                if [r[k] for k in ("L","B","S","tau")]!=[t[k] for k in ("L","B","S","tau")]:
                    raise ValueError("Measured path config mismatch")
                review=reviews.get(r["path"])
                append(streams["review"],dict(path=r["path"],image_id=r["image_id"],image=t["image"]["image"],
                       prompt=t["image"]["prompt"],image_sha256=r["image_sha256"],text=r["text"],
                       text_digest=fingerprint(r["text"]),status="PENDING_REVIEW",reviewer_type=None,claims=[]))
                records.append(measure_record(args.run,r,det,review,streams))
        summary=summarize_group(target,records,len(tasks))
        status[cfg]=dict(complete_paths=len(records),expected=len(tasks),
            generation="COMPLETE" if len(records)==len(tasks) else "PARTIAL" if records else "NOT_RUN",
            review=summary["semantic_reviewed"])
        total.extend(records)
        for source, dest in (("event_details.jsonl","repetition_events.csv"),("uncertainty_rows.jsonl","uncertainty_metrics.csv"),
                ("attention_rows.jsonl","attention_metrics.csv"),("matched_rows.jsonl","matched_controls.csv")):
            write_wide_csv(target/dest, target/source)
        save(target/"reference_query_plan.json",{r["path"]:r["plan"] for r in rows(target/"reference_query_plan.jsonl")})
    from dvlm_report import paired, summarize_mechanisms, final_report
    table(output/"paired_config_differences.csv",paired(total))
    save(output/"stage_status.json",status)
    for cfg in status:
        summarize_mechanisms(output/cfg)
    final_report(output,status)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("run","out","tokenizer"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--review",type=Path)
    p.add_argument("--config",nargs="+")
    main(p.parse_args())
