"""Manifest-safe PR8-M metrics, with missing semantic and GPU rows explicit."""
import html
import json
import math
import sys
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from common import HERE,ROOT,readdata,jsonlines,write_csv,write_json
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector

plan=readdata("PR8-M/pr8m_independent_panel.json")
fixed_cases={r["case"]:r for r in jsonlines("PR8-M/pr8m_frozen_states.jsonl")}
det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
ev=HERE/"evidence"
types=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")
semantic=[]
cost=[]
cards=[]
props=[]
blind_index={}
h=html.escape
review_file=HERE/"independent_reviews.json"
manual=readdata(review_file) if review_file.exists() else {}


def stream(name, rows):
    with (HERE/name).open("w") as f:
        for r in rows: f.write(json.dumps(r,separators=(",",":"),ensure_ascii=False)+"\n")


def lex(ids):
    events,invalid,_,_=det.run(tuple(ids))
    by={k:{j for e in events if e[0]==k for j in e[2]+e[3]} for k in types}
    union=set.union(*by.values())
    longest=cur=0
    for j in range(len(ids)):
        cur=cur+1 if j in union else 0
        longest=max(longest,cur)
    return dict(**{k:sum(e[0]==k for e in events) for k in types},
        **{k+"_coverage":len(v)/max(1,len(ids)) for k,v in by.items()},
        word_roundtrip=not invalid,unparseable_token_fraction=sum(b-a for a,b in invalid)/max(1,len(ids)),
        union=len(union)/max(1,len(ids)),longest_contiguous_repeat=longest)


def annotate(identity, scope, image_id, caption, ids, labels, frozen, img):
    p=dict(identity=identity,scope=scope,image_id=image_id,length=len(ids),**lex(ids))
    number=str(len(cards)+1).zfill(2)
    label="Q"+number
    blind_index[label]=identity
    cards.append((label,img,caption,identity))
    if not labels:
        return dict(**p,semantic_status="MISSING_FULL_IMAGE_PAIRED_REVIEW")
    seen=Counter(labels["correct"])
    errors=Counter(labels["error"])
    known=set(seen)&frozen
    unique=sum(seen.values())
    repeated=unique-len(seen)
    out=dict(**p,semantic_status="IMAGE_PAIRED_ASSISTANT",correct_unique=len(seen),correct_mentions=unique,
      repeated_correct_mentions=repeated,repeat_error_mentions=sum(errors.values())-len(errors),
      errors=len(errors),unverifiable=len(set(labels["uncertain"])),unparsed_fragment_blocks=labels.get("fragment"),
      factual_density=len(seen)*100/max(1,len(ids)),semantic_repeat_ratio=(repeated/unique if unique else None),
      frozen_facts=sorted(known),frozen_denominator=len(frozen),frozen_coverage=len(known)/len(frozen) if frozen else None,
      language=labels.get("language","FLUENT" if labels.get("fragment")==0 else "MISSING"))
    props.append(dict(identity=identity,image_id=image_id,correct_mention_ids=labels["correct"],repeated_error_ids=labels["error"],
                      uncertain=labels["uncertain"],full_text=caption,
                      mapping="reviewed caption propositions, exact token attribution not assumed"))
    return out


def cost_row(r,identity,scope):
    cost.append(dict(identity=identity,scope=scope,nfe=r.get("nfe"),seconds=r.get("seconds"),
                     vision_seconds=r.get("vision_seconds_shared",r.get("vision_seconds")),
                     observer_seconds=r.get("observer_seconds"),peak_reserved_mib=r.get("peak_reserved_mib"),
                     vision_sharing="ONCE_PER_IMAGE_PER_BATCH_NOT_ADDITIVE" if "vision_seconds_shared" in r else None,
                     forward_counts=r.get("forward_counts")))


def capacity():
    all_rows=[]
    for image in plan["images"]:
        i=image["image_id"]
        for arm,(L,S) in plan["configs"].items():
            identity=f"{i}_{arm}"
            hits=list(ev.glob("capacity_*/"+identity+".json.gz"))
            if not hits:
                all_rows.append(dict(image_id=i,arm=arm,L=L,S=S,status="NOT_RUN_OR_PENDING"))
                continue
            p,=hits
            r=readdata(p)
            assert r["geometry"]["image_sha256"]==image["image_sha256"] and r["L"]==r["B"]==L and r["S"]==S
            assert len(r["trace"])==r["nfe"]
            assert all(a["after"]==b["before"] for a,b in zip(r["trace"],r["trace"][1:]))
            writes=dict(Counter(len(f["actual_writes"]) for f in r["trace"]))
            if S==L:assert writes=={1:r["nfe"]}
            s=annotate(identity,"INDEPENDENT_PR8",i,r["text"],r["ids"],manual.get(identity),set(image["core"])|set(image["detail"]),"images/"+image["image"])
            semantic.append(s)
            out=dict(arm=arm,L=L,S=S,nfe=r["nfe"],eot=r["first_eot"],writes=writes,status="COMPLETE",**s)
            all_rows.append(out)
            cost_row(r,identity,"CAPACITY")
    write_csv("pr8m_independent_capacity_results.csv",all_rows)
    return all_rows


def history():
    archived=readdata("PR8-M/historical_reviews.json")
    facts={x["image_id"]:{v["fact_id"] for v in x["frozen_reference"]} for x in jsonlines("PR7-M/pr7m_visual_fact_annotations.jsonl")}
    for key,a in archived.items():
        i,L=map(int,key.split("_"))
        p=(f"PR3/gpu_evidence/L{L}/{i}_A1.json.gz" if L!=64 else
           f"PR7-M/gpu_evidence/worker_results/{i}_L64_Top1.json.gz")
        r=readdata(p)
        semantic.append(annotate(key,"DEVELOPMENT_PR7_REVIEWED",i,r["text"],r["ids"],a,facts[i],f"../PR6/images/COCO_val2014_{i:012d}.jpg"))


def fixed():
    attn=[];pred=[];virtual=[];cand=[]
    validate=[]
    reviewer=HERE/"candidate_reviews.json"
    reviewed=readdata(reviewer) if reviewer.exists() else {}
    for c,case in fixed_cases.items():
        source=ev/"fixed_results"/f"{c}.json.gz"
        r=readdata(source) if source.exists() else dict(status="NOT_RUN_OR_PENDING")
        validate.append(dict(case=c,status=r["status"],geometry=r.get("geometry"),native_observer_equal=r.get("observer_native_bitwise_equal"),
            native_archive_equal=r.get("native_archive_parity"),mapping_status=r.get("mapping",{}).get("status")))
        if source.exists():cost_row(r,c,"FIXED_STATE")
        for arm in ("D0","D1","D2","D3","D4","D5"):
            a=r.get("arms",{}).get(arm,{})
            if a.get("status")!="COMPLETE":
                cand.append(dict(case=c,arm=arm,status=a.get("status",r["status"] if arm!="D5" else "NOT_RUN_OPTIONAL")))
                continue
            if "seconds" in a:
                cost.append(dict(identity=c+"_"+arm,scope="FIXED_ARM_COST_SUBSET_DO_NOT_ADD_NFE",
                                 nfe=0,seconds=a["seconds"],included_in_case_nfe=True))
            sels=r["regions"].get(arm,[])
            d0=r["arms"]["D0"]
            stop=case["before"].index(126348) if 126348 in case["before"] else len(case["before"])
            exact_signature=(case["target_kind"],tuple(case["terms"]),*(tuple(z) for z in case["spans"]))
            target_retained=exact_signature in det.run(tuple(a["virtual_ids"][:stop]))[0]
            virtual.append(dict(case=c,arm=arm,actual_write=False,ids=a["virtual_ids"],text=a["virtual_text"],target_retained=target_retained))
            dqa=reviewed.get(c,{}).get(arm,{})
            cand.append(dict(case=c,arm=arm,status="COMPLETE",queries=len(a["queries"]),target_retained=target_retained,
                    changed_top1=sum(q["top1"]!=q["native_top1"] for q in a["queries"]),
                    mean_original_p=mean(q["original_probability"] for q in a["queries"]),
                    mean_guided_p=mean(q["guided_probability"] for q in a["queries"]),mean_JS=mean(q["js"] for q in a["queries"]),
                    match=r["match"] if arm=="D4" else None,candidate_review=dqa or "MISSING"))
            for q in a["queries"]:
                pred.append(dict(case=c,arm=arm,**q))
            for j,layer in enumerate(a["attention"]):
                avg=lambda s:mean(v for row in s for v in row)
                before=layer["selected_before"]
                after=layer["selected_after"]
                d0_region=sum(d0["attention"][j]["native_per_key"][ix] for ix in sels)
                attn.append(dict(case=c,arm=arm,layer=layer["layer"],keys=len(sels),mask_queries=len(layer["watch"]),
                         region_D0_mass=d0_region if sels else None,region_same_layer_QK_before=avg(before) if before else None,
                         region_biased_mass=avg(after) if after else None,
                         delta=avg(after)-avg(before) if before else None,
                         relative_delta=(avg(after)-avg(before))/avg(before) if before and avg(before)>0 else None,
                         **{f"mass_{key}":avg(z) for key,z in layer["mass"].items()}))
    for name, records in (("pr8m_guidance_attention.csv",attn),("pr8m_prediction_distribution.csv",pred)):
        write_csv(name,records or [dict(status="NOT_RUN_OR_PENDING")])
    write_csv("pr8m_candidate_quality.csv",cand)
    stream("pr8m_virtual_sequence_comparison.jsonl",virtual or [dict(status="NOT_RUN_OR_PENDING")])
    write_json("pr8m_model_equivalence.json",validate)
    return cand


def revision():
    result=[];trace=[];persist=[];gain=[];mig=[];ablation=[]
    for c in ("street","baseball","toilet"):
        for arm in ("B0","B1","B2","B3","B4","B5","B6"):
            p=ev/"continuation_results"/f"{c}_{arm}.json.gz"
            r=readdata(p) if p.exists() else dict(status="NOT_RUN_NO_REVIEWED_CANDIDATE_GATE")
            result.append(dict(case=c,arm=arm,status=r["status"],nfe=r.get("nominal_total_nfe"),length=len(r["ids"]) if "ids" in r else None,
                **(lex(r["ids"]) if "ids" in r else {})))
            for t in r.get("trace",[]):
                trace.append(dict(case=c,arm=arm,**t))
                if t["forward_guided"]:
                    persist.extend(dict(case=c,arm=arm,forward=t["forward"],**q,
                       preserved_to_end=r["ids"][q["index"]]==q["top1"] if q["index"]<len(r["ids"]) else False) for q in t["queries"])
    for control in ("B0","B1","B2","B3","B5","B6"):
        ablation.append(dict(contrast=f"B4 vs {control}",status="NOT_RUN_NO_FULL_COMPARABLE_SUFFIX"))
    ablation.append(dict(contrast="B6 vs B0",status="NOT_RUN_NO_FULL_COMPARABLE_SUFFIX"))
    for label,records in (("revision_results",result),("guided_candidate_persistence",persist),("ablation_summary",ablation),
                   ("fact_gain_loss",gain),("repetition_migration",mig)):
        write_csv("pr8m_"+label+".csv",records or [dict(status="MISSING_NO_REVIEWED_PAIR")])
    stream("pr8m_commitment_trace.jsonl",trace or [dict(status="NOT_RUN_NO_REVIEWED_CANDIDATE_GATE")])


def quality_html():
    import random
    shuffled=cards.copy()
    random.Random(817).shuffle(shuffled)
    records=[]
    for _,img,cap,ident in shuffled:
        label=f"V{len(records)+1:02d}"
        records.append(f'<article><h2>{label}</h2><img src="{h(img)}" alt="原图"><p>{h(cap)}</p><details><summary>配置与来源</summary>{h(ident)}</details></article>')
    (HERE/"pr8m_quality_review.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR8-M 图文核查</title>'
           '<style>body{max-width:70rem;margin:2rem;font:16px/1.6 system-ui}img{max-width:min(420px,100%)}p{white-space:pre-wrap}</style>'
           '<h1>PR8-M 图文核查</h1><p>原图配对，默认折叠方法和配置。统计来自助手审阅。</p>'+"".join(records)+"</html>")


if __name__=="__main__":
    fixed()
    result=capacity()
    history()
    revision()
    quality_html()
    write_csv("pr8m_unified_semantic_metrics.csv",semantic)
    zero=ev/"backend_validation/validation.json"
    if zero.is_file():
        for row in readdata(zero):
            cost.append(dict(identity=row["case"],scope="EXPLICIT_ZERO_MASK_DIAGNOSTIC",nfe=row["nfe"],
                             seconds=row["native_seconds"]+row["explicit_seconds"],peak_reserved_mib=row["peak_reserved_mib"]))
    write_csv("pr8m_cost_report.csv",cost or [dict(status="NO_GPU_MEASURED")])
    stream("pr8m_semantic_propositions.jsonl",props)
