"""Audit and export PR9-M outcomes without treating unreviewed text as a quality result."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re,html,random,sys
from statistics import mean
from common import ROOT,HERE,readdata,write_json,write_csv
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,MASK,EOT

plan=readdata("PR9-M/pr9m_plan.json")
det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
RES=HERE/"evidence/results"
qa=readdata("PR9-M/quality_labels.json") if (HERE/"quality_labels.json").exists() else {}
dq=readdata("PR9-M/virtual_review.json") if (HERE/"virtual_review.json").exists() else {}
MISSING="MISSING"
KINDS=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")


def stream(name,rows):
    with (HERE/name).open("w") as out:
        for r in rows:
            out.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")


def lexical(ids,c):
    ev,invalid,_,_=det.run(tuple(ids))
    by={k:{j for a in ev if a[0]==k for j in a[2]+a[3]} for k in KINDS}
    union=set().union(*by.values())
    run=long=0
    for j in range(len(ids)):
        run=run+1 if j in union else 0
        long=max(long,run)
    target=(c["target_kind"],tuple(c["terms"]),*(tuple(x) for x in c["spans"]))
    return dict(**{k:sum(a[0]==k for a in ev) for k in KINDS},**{k+"_coverage":len(d)/max(1,len(ids)) for k,d in by.items()},
      union_coverage=len(union)/max(1,len(ids)),longest_covered_run=long,invalid_word_runs=invalid,
      target_original_coordinates=target in ev if target in ev or not invalid else MISSING,
      target_signature_any_location=any(a[:2]==target[:2] for a in ev) if not invalid or any(a[:2]==target[:2] for a in ev) else MISSING)


def echo(text,instruction):
    t=re.findall(r"\w+",text.casefold())
    p=re.findall(r"\w+",instruction.casefold())
    length=0;witness=None
    for n in range(min(len(p),len(t)),4,-1):
        possible={tuple(t[i:i+n]) for i in range(len(t)-n+1)}
        found=next((" ".join(p[j:j+n]) for j in range(len(p)-n+1) if tuple(p[j:j+n]) in possible),None)
        if found:
            length=n;witness=found;break
    return dict(shared_prompt_span_words=length,shared_prompt_span=witness,overlap_is_review_flag_only=True)


def read_contract(c,arm,r,notes):
    result=dict(quality_review="MISSING",level_D=MISSING)
    if notes is None:return result
    fact=notes.get("facts",{})
    mentions=notes["mentions"]
    count=Counter(mentions)
    repeated=sum(count.values())-len(count)
    semantic=repeated/sum(count.values()) if count else None
    supplied=notes.get("prompt_supplied_claims",[])
    out=dict(quality_review="IMAGE_PAIRED_ASSISTANT",level_D=notes.get("level_D",MISSING),correct_distinct=len(count),
      correct_mentions=sum(count.values()),correct_repeated=repeated,semantic_ratio=semantic,
      visual_errors=notes.get("errors",[]),unverifiable=notes.get("uncertain",[]),language=notes.get("language","MISSING"),
      prompt_supplied_claims=supplied,additional_verified_target=notes.get("new_target_attributes",[]),target_named=notes.get("target_named",False),
      echo_review=notes.get("echo",False),facts_retained_from_trigger=notes.get("retains_trigger",MISSING),
      repeated_wrong_prop=notes.get("repeat_error",[]),breakdown_reason=notes.get("reason",MISSING))
    return out


def match_target(c,arm,r,note):
    text=r["text"]; ids=r["ids"]
    enc=det.tokenizer.encode(text,add_special_tokens=False)
    aligned=enc.ids==ids
    f_by_pos={j:x["forward"] for x in r["trace"] for j in x["positions"]}
    records=[]
    proof=note.get("witnesses",[]) if note else []
    for claim in proof:
        quote=claim["quote"]
        begin=text.casefold().find(quote.casefold())
        assert begin>=0,(c["case"],arm,quote)
        end=begin+len(quote)
        coordinates=[j for j,(a,b) in enumerate(enc.offsets) if a<end and b>begin] if aligned else []
        fwd=[f_by_pos.get(j) for j in coordinates]
        records.append(dict(case=c["case"],arm=arm,**claim,matched_coords=coordinates if aligned else MISSING,
                            exact_roundtrip=aligned,commit_times=fwd,verified_complete_by=max(fwd) if fwd and all(fwd) else MISSING,
                            retained_in_final=True))
    if not records:
        records.append(dict(case=c["case"],arm=arm,exact_roundtrip=aligned,
                            status="NO_REVIEWED_TARGET_CLAIM" if note is not None else "MISSING_REVIEW"))
    return records


def main():
    pred=[];geo=[];quality=[];fixed=[];echoes=[];generation=[];traces=[];sem=[];target=[];cost=[];comparisons=[];migrate=[]
    results={}
    for c in plan["cases"]:
        label=c["case"];i=c["image"]["image_id"]
        prefix=RES/label
        p=prefix/"fixed.json"
        if p.exists():
            f=readdata(p)
            geo.append(dict(case=label,native_state_parity=f["native_prefill_and_F0_matches"],geometry=f["geometry"]))
            for g,d in zip(f["geometry"],f["reports"]):
                arm=d["arm"];k=int(arm[1:]);x=d["virtual"];text=d["virtual_text"]
                status=lexical(x[:x.index(EOT)] if EOT in x else x,c)
                query=d["risk"]
                n=dq.get(label,{}).get(arm,{})
                fixed.append(dict(case=label,image_id=i,arm=arm,nq=len(query),flips=d["selected_delta"],virtual_changes=d["full_virtual_delta"],
                                  mean_old_p=mean(x["original_p"] for x in query),mean_new_old_p=mean(x["p"] for x in query),
                                  mean_js=mean(x["js"] for x in query),classification=n or MISSING,**status))
                for q in query:pred.append(dict(case=label,image_id=i,arm=arm,**q))
                echoes.append(dict(case=label,arm=arm,scope="VIRTUAL",review=n,**echo(text,c["prompt_addenda"][k])))
                cost.append(dict(case=label,arm=arm,scope="FIXED",physical_nfe=d["nfe"],seconds=d["seconds"],
                                 peak_reserved_mib=d["peak_reserved_mib"],prefill_seconds=g["prefill_seconds"],added_prompt_tokens=g["generation_position_shift"]))
        for arm in (*plan["branches"],"S0","S1","S2","S3","S4"):
            file=prefix/(arm+".json.gz")
            if not file.exists():
                generation.append(dict(case=label,image_id=i,arm=arm,status="PENDING_OR_NOT_RUN"))
                continue
            r=readdata(file)
            k=r["condition"]
            ls=lexical(r["ids"],c)
            assert all(a["after"]==b["before"] for a,b in zip(r["trace"],r["trace"][1:]))
            if r["status"]=="COMPLETE": assert MASK not in r["ids"]
            note=qa.get(label,{}).get(arm)
            text=r["text"]
            eq_baseline=r["ids"]==c["native_ids"]
            data=dict(case=label,image_id=i,arm=arm,condition=k,status=r["status"],same_native_ids=eq_baseline,
                    eot=r["first_eot"],length=r["effective_length"],trajectory_nfe=r["trajectory_nfe"],
                    trigger_veto_count=len(r["trace"][0].get("veto",[])),fallbacks=sum(x.get("fallback",False) for x in r["trace"]),
                    **ls,**read_contract(c,arm,r,note))
            generation.append(data)
            results[label,arm]=data
            quality.append((label,arm,i,c["image"]["image"],text,note))
            for x in r["trace"]:traces.append(dict(case=label,arm=arm,**x))
            semantic_data=dict(case=label,arm=arm,text=text,image_id=i,quality=note if note is not None else MISSING)
            sem.append(semantic_data)
            target.extend(match_target(c,arm,r,note))
            echoes.append(dict(case=label,arm=arm,scope="FINAL",review=note.get("echo",MISSING) if note else MISSING,
                     **echo(text,c["prompt_addenda"][k])))
            physical=r.get("new_suffix_nfe",r.get("new_static_nfe"))
            if r.get("static_reused_from_case"):physical=0
            cost.append(dict(case=label,arm=arm,scope="DYNAMIC" if arm.startswith("B") else "STATIC",
              physical_nfe=physical,trigger_reused_from_D=r.get("reused_trial_trigger"),seconds=r["seconds"],input_prefix_tokens=r["input_prefix_tokens"],
              input_total_tokens=r["input_prefix_tokens"]+c["L"],peak_reserved_mib=r["peak_reserved_mib"],
              added_prompt_tokens=c["prompt_append_counts"][k],projected_online_extra_trigger=r.get("online_extra_conditioned_trigger"),
              historical_prefix_nfe=r.get("historical_prefix_nfe"),static_reused_from_case=r.get("static_reused_from_case")))
    for c in plan["cases"]:
        label=c["case"]
        reference=results.get((label,"B0"))
        for arm in (*plan["branches"],"S0","S1","S2","S3","S4"):
            current=results.get((label,arm))
            if not reference or not current:continue
            note=qa.get(label,{}).get(arm)
            refnote=qa.get(label,{}).get("B0")
            old=reference["union_coverage"];new=current["union_coverage"]
            migrate.append(dict(case=label,arm=arm,union_before=old,union_after=new,
                   composition_delta={k:current[k]-reference[k] for k in KINDS},
                   migration_status=note.get("migration","NEEDS_COORDINATE_OR_SEMANTIC_REVIEW") if note else MISSING))
            if note is None or refnote is None:continue
            comparisons.append(dict(case=label,arm=arm,gain=sorted(set(note["mentions"])-set(refnote["mentions"])),
                                    loss=sorted(set(refnote["mentions"])-set(note["mentions"])),
                                    oracle_copy_separate=note.get("prompt_supplied_claims",[])))
    factorial=[];static=[]
    contrasts=[("B5","B0"),("B5","B1"),("B5","B3"),("B5","B6"),("B5","B7"),("B5","B4"),("B4","B2"),("B3","B2"),("B5","S4"),("B4","S4")]
    for c in plan["cases"]:
        label=c["case"]
        def compare(a,b):
            aa=results.get((label,a),{});bb=results.get((label,b),{})
            def delta(k):
                val1,val2=aa.get(k),bb.get(k)
                return val1-val2 if isinstance(val1,(int,float)) and isinstance(val2,(int,float)) else MISSING
            return dict(case=label,contrast=a+" vs "+b,arms_measured=bool(aa and bb),facts_delta=delta("correct_distinct"),
                        semantic_ratio_delta=delta("semantic_ratio"),lexical_union_delta=delta("union_coverage"))
        for a,b in contrasts:
            dst=static if "S" in a+b else factorial
            dst.append(compare(a,b))
        effects=[compare("B5","B4"),compare("B3","B2")]
        d=dict(case=label,contrast="(B5-B4)-(B3-B2)",arms_measured=all(e["arms_measured"] for e in effects))
        for k in ("facts_delta","semantic_ratio_delta","lexical_union_delta"):
            d[k]=effects[0][k]-effects[1][k] if all(isinstance(e[k],(int,float)) for e in effects) else MISSING
        factorial.append(d)
    for fname,recs in (("prediction_distribution",pred),("prompt_echo_analysis",echoes),("generation_results",generation),
                       ("target_commitment",target),("fact_gain_loss",comparisons),("repetition_migration",migrate),
                       ("factorial_ablation",factorial),("static_dynamic_comparison",static),("cost_report",cost),("fixed_metrics",fixed)):
        write_csv("pr9m_"+fname+".csv",recs or [dict(status="NO_MEASURED_OR_REVIEWED_ROWS")])
    write_json("pr9m_prompt_geometry.json",geo)
    stream("pr9m_commitment_trace.jsonl",traces or [dict(status="NO_GENERATION_YET")])
    stream("pr9m_semantic_propositions.jsonl",sem or [dict(status="NO_GENERATION_YET")])
    random.Random(919).shuffle(quality)
    cards=[]
    for j,(label,arm,i,img,text,note) in enumerate(quality):
        h=html.escape
        cards.append(f'<article><h2>Q{j+1:02d} · COCO {i}</h2><img src="../PR6/images/{img}" alt="参考原图"><p>{h(text)}</p>'
                     f'<details><summary>运行来源与质量记录</summary>{label} {arm}<p>{h(json.dumps(note,ensure_ascii=False))}</p></details></article>')
    (HERE/"pr9m_quality_review.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PR9-M 图文核查</title>'
       '<style>body{max-width:68rem;margin:2rem auto;font:16px/1.6 system-ui}p{white-space:pre-wrap}img{max-width:min(100%,30rem)}article{border-top:1px solid #bbb}</style>'
       '<h1>PR9-M 完整输出图文核查</h1><p>默认显示原图及全文。方法与已审阅记录放在折叠区。审阅属助手图像配对，缺失不计为无错误。</p>'+''.join(cards)+'</html>')
    write_json("summary.json",dict(fixed_arms=len(fixed),completed_generation=sum(x.get("status")=="COMPLETE" for x in generation),
              reviewed_generation=sum(x.get("quality_review")=="IMAGE_PAIRED_ASSISTANT" for x in generation),
              measured_forwards=sum(r.get("physical_nfe") or 0 for r in cost)))


if __name__=="__main__":
    main()
