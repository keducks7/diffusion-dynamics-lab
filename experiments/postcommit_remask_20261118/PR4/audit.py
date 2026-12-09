"""Audit unmodified candidate probabilities and slot substitutions offline."""
import csv
import json
from pathlib import Path
import re
import sys

from prepare import HERE, load, write, digest

sys.path.insert(0,str(HERE.parent/"PR2"))
from virtual import Detector, EOT
from e1 import WORD

MAIN=("R1","R2","R3","PARTIAL_PHRASE")


def csvout(name,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(list,dict,tuple)) else
                        "MISSING" if v is None else v for k,v in r.items()})


def local(tokenizer, seq, position, width=13):
    start=max(0,position-width)
    stop=min(len(seq),position+width+1)
    decode=lambda part:tokenizer.decode(part,skip_special_tokens=False)
    return decode(seq[start:stop])


def verify_boundary(detector,seq,pos):
    tok=detector.tokenizer
    if seq[pos] in detector.special:
        return "ILLEGAL_SPECIAL"
    for radius in (13,8,4,3):
        lo=max(0,pos-radius)
        hi=min(len(seq),pos+radius+1)
        for j in range(pos-1,lo-1,-1):
            if seq[j] in detector.special:
                lo=j+1
                break
        for j in range(pos+1,hi):
            if seq[j] in detector.special:
                hi=j
                break
        ids=seq[lo:hi]
        text=tok.decode(ids,skip_special_tokens=False)
        enc=tok.encode(text,add_special_tokens=False)
        if enc.ids!=ids or "\ufffd" in text:
            continue
        a,b=enc.offsets[pos-lo]
        if a>=b:
            continue
        for word in re.finditer(WORD,text):
            start,end=word.span()
            if start>=b or end<=a:
                continue
            left=(start>0 and not text[start-1].isalnum() and text[start-1] not in "'’-") or lo==0
            right=(end<len(text) and not text[end].isalnum() and text[end] not in "'’-") or (
                hi==len(seq) or (hi<len(seq) and seq[hi]==EOT))
            if left and right:
                return "VERIFIED_WHOLE_WORD" if start>=a and end<=b else "VERIFIED_WORDPIECE_IN_WORD"
        if not any(c.isalnum() for c in text[a:b]) and a>0 and b<len(text):
            return "VERIFIED_PUNCT_OR_SPACE"
    return "MISSING_LOCAL_ALIGNMENT"


def summary():
    plan_path=HERE/"probe_plan.json"
    assert digest(plan_path)==(HERE/"probe_plan.sha256").read_text().strip()
    plan=load(plan_path)
    detector=Detector(HERE.parents[2]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
    review={}
    review_path=HERE/"candidate_notes.tsv"
    if review_path.is_file():
        with review_path.open(newline="") as f:
            notes=list(csv.DictReader(f,delimiter="|"))
        review={(r["case_id"],r["arm"],int(r["rank"])):r for r in notes}
        assert len(review)==len(notes)
    audit=[]
    first=[]
    for c in plan["probes"]:
        tag=c["case_id"]+"_"+c["arm"]
        f=HERE/"gpu_evidence/probe_results"/(tag+".json")
        if not f.is_file():
            o=c["archived_top5"]
            first.append(dict(case_id=c["case_id"],arm=c["arm"],image_id=c["image_id"],first_reforecast=c["forward"],
                 positive_at_native_endpoint=c["original_positive"],old_id=o["old_id"],p_old=o["old_p"],
                 best_nonold_id=o["top5_ids"][1],best_nonold_original_p=o["top5_p"][1],
                 old_nonold_logit_gap=o["margin"],total_nonold_original_p=1-o["old_p"],top10_status="MISSING",
                 virtual_status="MISSING_NOT_SAVED",archived_top5_ids=o["top5_ids"],archived_top5_p=o["top5_p"]))
            continue
        r=load(f)
        assert r["valid"] and r["state_sha256"]==c["first_state_sha256"]
        tok=detector.tokenizer
        ids,probs,logp=r["top10_ids"],r["top10_p"],r["top10_logp"]
        assert ids[:5]==c["archived_top5"]["top5_ids"] and ids[0]==r["old_id"]
        assert len(ids)==len(probs)==len(logp)==10 and abs(r["total_nonold_p"]-(1-r["old_p"]))<1e-11
        seq=r["current_virtual"]
        j=r["position"]
        baseline,base_bad,_,_=detector.run(tuple(seq))
        key=(c["target_kind"],tuple(c["target_words"]),tuple(c["left"]),tuple(c["right"]))
        relevant=set(c["left"]+c["right"])
        in_base_affected=any(lo<=j<hi for lo,hi in base_bad)
        touched=None
        for k in range(1,11):
            x=ids[k-1]
            altered=seq.copy()
            altered[j]=x
            boundary=verify_boundary(detector,altered,j)
            added,bad,_,_=detector.run(tuple(altered))
            affected=any(lo<=j<hi for lo,hi in bad)
            target_unknown=any(any(lo<=i<hi for i in relevant) for lo,hi in bad)
            repetition_class="PRESENT_EXACT" if key in added else "MISSING_MAPPING" if target_unknown else "ABSENT_AT_THIS_VIRTUAL_STATE"
            novel=[e for e in added.keys()-baseline.keys() if e[0] in MAIN and (j in e[2] or j in e[3])]
            row=dict(case_id=c["case_id"],arm=c["arm"],image_id=c["image_id"],positive_at_native_endpoint=c["original_positive"],
                forward=c["forward"],position=j,rank=k,candidate_id=x,candidate_str=tok.decode([x],skip_special_tokens=False),
                original_p=probs[k-1],original_logp=logp[k-1],old_id=r["old_id"],old_p=r["old_p"],
                old_candidate_logit_gap=logp[0]-logp[k-1],total_nonold_original_p=r["total_nonold_p"],
                legal_vocab=x not in detector.special,lexical_boundary=boundary,context_current=local(tok,seq,j),
                context_substituted=local(tok,altered,j),strict_virtual_mapping_at_token="MISSING" if affected else "MAPPED_RUN",
                baseline_target_presence="PRESENT_EXACT" if key in baseline else "MISSING_MAPPING" if in_base_affected else "ABSENT",
                substitution_target_state=repetition_class,new_local_exact_events=None if affected or in_base_affected else len(novel),
                new_local_kinds=sorted({i[0] for i in novel}),scope="FIRST_REFORECAST_MARGINAL_TOP1_SUBSTITUTION_ONLY")
            note=review.get((c["case_id"],c["arm"],k),{})
            row.update(local_plausibility=note.get("local_plausibility","OLD" if k==1 else "UNREVIEWED"),
                syntax=note.get("syntax"),visual_facts=note.get("visual_facts"),reference_resolution=note.get("reference_resolution"),
                semantic_note=note.get("semantic_note"))
            if row["local_plausibility"]=="PLAUSIBLE":
                assert row["legal_vocab"] and row["lexical_boundary"]!="MISSING_LOCAL_ALIGNMENT",row
            audit.append(row)
            if k==2:
                touched=row
        assert touched
        best_legal=next((x for x in audit[-10:] if x["rank"]>1 and x["legal_vocab"]),None)
        first.append(dict(case_id=c["case_id"],arm=c["arm"],image_id=c["image_id"],position=j,first_reforecast=c["forward"],
                 positive_at_native_endpoint=c["original_positive"],old_id=r["old_id"],p_old=r["old_p"],
                 historical_first_commit_p=c["historical"]["p"],historical_first_commit_entropy=c["historical"]["entropy"],
                 best_nonold_id=ids[1],best_nonold_original_p=probs[1],best_nonold_token=touched["candidate_str"],
                 best_legal_nonold_id=None if best_legal is None else best_legal["candidate_id"],
                 best_legal_nonold_original_p=None if best_legal is None else best_legal["original_p"],
                 best_nonold_plausibility=touched["local_plausibility"],old_nonold_logit_gap=logp[0]-logp[1],
                 total_nonold_original_p=r["total_nonold_p"],top10_status="REPLAY_VERIFIED",
                 virtual_status="REPLAY_VERIFIED",archived_top5_ids=ids[:5],archived_top5_p=probs[:5],top10_ids=ids,top10_p=probs))
    csvout("pr4_recovery_probability.csv",first)
    if audit:
        csvout("pr4_alternative_candidate_audit.csv",audit)
    if review:
        assert len(audit)==120 and sum(r["local_plausibility"] not in ("UNREVIEWED","OLD") for r in audit)==108
        plausible=[r for r in audit if r["local_plausibility"]=="PLAUSIBLE"]
        images=sorted({r["image_id"] for r in plausible})
        positive=sorted({r["image_id"] for r in plausible if r["positive_at_native_endpoint"]})
        action_images=sorted({r["image_id"] for r in plausible if r["arm"]=="B3" and r["rank"]==2})
        write(HERE/"gate.json",dict(status="PASS" if len(images)>=2 else "NOT_SUPPORTED",
             review_complete=True,criteria="At least two independent images with verified legal locally plausible non-old candidates. Scope distinguishes positives from natural controls and full-distribution policy top candidate from other ranks.",
             distinct_plausible_images=images,positive_native_images=positive,actionable_rank2_B3_images=action_images,
             plausible_rows=len(plausible),review_path_sha256=digest(review_path)))
    return audit,first


if __name__=="__main__":
    a,b=summary()
    print(len(a),len(b))
