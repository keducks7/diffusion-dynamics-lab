"""Audit archived capacity arms and reconstruct time-bounded semantic coverage."""
import json
import sys
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from time import perf_counter

from common import ROOT,HERE,readdata,rows,jsonlines,digest,write_csv,write_json,safe_mean
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,MASK,EOT

MISSING="MISSING"
KINDS=("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")
COST=[]
COMMIT=[]
EOTS=[]
EQ=[]
PROPS=[]
TIMELINE=[]
SAT=[]


def observed_repetition(det, ids):
    events, invalid, _, _ = det.run(tuple(ids))
    sets={k:{j for e in events if e[0]==k for j in e[2]+e[3]} for k in KINDS}
    union=set().union(*sets.values())
    return dict(**{k+"_count":sum(e[0]==k for e in events) for k in KINDS},
                **{k+"_token_coverage":len(pos)/len(ids) for k,pos in sets.items()},
                token_union_coverage=len(union)/len(ids), lexical_complete=not invalid,
                invalid_ranges=invalid)


def summarize_trace(d, saved, trace, phase):
    assert len(trace)==saved["nfe"] and trace[0]["before"]==[MASK]*d["L"]
    assert all(l["after"]==r["before"] for l,r in zip(trace,trace[1:]))
    raw=trace[-1]["after"]
    assert saved["ids"]==(raw[:raw.index(EOT)] if EOT in raw else raw)
    assert MASK not in saved["ids"]
    actual=Counter()
    writes=0
    first_eot=None
    for frame in trace:
        before,after=frame["before"],frame["after"]
        j=[i for i,(a,b) in enumerate(zip(before,after)) if a==MASK and b!=MASK]
        assert all(a==b or a==MASK for a,b in zip(before,after))
        if "actual_writes" in frame:
            assert j==sorted(frame["actual_writes"])
        writes+=len(j)
        actual[len(j)]+=1
        if first_eot is None and EOT in after:
            first_eot=[frame["forward"],after.index(EOT)]
        eot=before.index(EOT) if EOT in before else len(before)
        COMMIT.append(dict(path=d["path"],image_id=d["image_id"],phase=phase,L=d["L"],S=d["S"],
            forward=frame["forward"],actual_writes=len(j),cumulative_writes=writes,
            pre_mask_fraction=Fraction(before[:eot].count(MASK),max(eot,1)).__float__(),
            after_body_masks=after[:after.index(EOT) if EOT in after else len(after)].count(MASK)))
    if phase=="Top1":
        assert set(actual)=={1}
    full=trace[0]
    EOTS.append(dict(path=d["path"],image_id=d["image_id"],phase=phase,L=d["L"],S=d["S"],
           first_eot=first_eot,actual_nfe=saved["nfe"],effective_length=len(saved["ids"]),
           F1_eot_positions=full.get("predicted_eos_top1", MISSING),
           F1_eot_distribution=full.get("eot_probability", full.get("eos_stats", MISSING)),
           F1_eot_rank=full.get("eot_rank",MISSING)))
    d.update(actual_write_distribution=dict(actual),mean_actual_writes=writes/saved["nfe"],
             first_eot=first_eot,effective_length=len(saved["ids"]),actual_nfe=saved["nfe"])


def quality_fields(detail, frozen, source):
    found=set(detail["frozen"])
    extras=set(detail.get("other",[]))
    assert found <= frozen
    detail.update(independent_correct_facts=len(found|extras), correct_frozen=len(found), frozen_den=len(frozen),
        frozen_coverage=len(found)/len(frozen), quality_source=source)
    return detail


def propositions_l0(d, row, trace, facts):
    evidence=json.loads(row["proposition_evidence"])
    has_coverage=int(row["undecidable_or_broken_blocks"])==0
    first_bounds={}
    milestones=defaultdict(Counter)
    seen=Counter()
    exact={(r["narrative_sentence"],r["code"]):r for r in json.loads(row["exact_evidence_phrase_completion"]) if "evidence_token_complete_forward" in r}
    for sentence in evidence:
        upper=sentence["supporting_sentence_complete_by_forward"]
        for claim in sentence["claim_occurrences"]:
            code=claim["label"]
            state=claim.get("factual_status",claim.get("status",MISSING))
            is_correct=state in ("frozen_supported","other_supported") or code.startswith("V")
            repeated=seen[code]>0
            seen[code]+=1
            kind=("AB_SUBTYPE_MISSING" if repeated and is_correct else "F" if repeated and code.startswith("E") else "FIRST_OR_NONREDUNDANT")
            exact_record=exact.get((sentence["sentence"],code),{})
            token_positions=exact_record.get("evidence_tokens",sentence.get("token_indices",MISSING))
            PROPS.append(dict(path=d["path"],image_id=d["image_id"],scope="Fixed4",claim_id=code,
                frozen_proposition=facts.get(code,MISSING),factual_status=state,semantic_class=kind,
                sentence=sentence["text"],chars=[sentence["char_start"],sentence["char_end"]],token_positions=token_positions,
                exact_phrase_time=exact_record.get("evidence_token_complete_forward",MISSING),sentence_time_upper_bound=upper,
                narrative_repeat=repeated, alphabet_subtype_status="ARCHIVE_ONLY_A_B_NOT_DISTINGUISHED"))
            if upper != MISSING and upper is not None:
                time=int(upper)
                if is_correct:
                    first_bounds[code]=min(first_bounds.get(code,time),time)
                if kind=="AB_SUBTYPE_MISSING":
                    milestones[time]["repeat"]+=1
                if code.startswith("E"):
                    milestones[time]["error"]+=1
                if code.startswith("U"):
                    milestones[time]["unverifiable"]+=1
            TIMELINE.append(dict(path=d["path"],image_id=d["image_id"],scope="Fixed4",claim_id=code,
                 factual_status=state,forward=upper,timing="SUPPORTING_SENTENCE_UPPER_BOUND" if upper!=MISSING else MISSING,
                 narrative_repeat=repeated,token_positions=token_positions))
    for s in trace:
        t=s["forward"]
        stop=s["after"].index(EOT) if EOT in s["after"] else len(s["after"])
        real=s["after"][:stop]
        count=len({code for code,f in first_bounds.items() if f<=t})
        frozen_count=len({code for code,f in first_bounds.items() if f<=t and code in facts})
        elapsed=[c for f,c in milestones.items() if f<=t]
        SAT.append(dict(path=d["path"],image_id=d["image_id"],scope="Fixed4",forward=t,
            facts_confirmed_by_sentence_upper_bound=count,frozen_facts_confirmed_lower_bound=frozen_count,
            frozen_den=len(facts),remaining_frozen_not_yet_confirmed=len(facts)-frozen_count,
            correct_fact_times_missing=len(set(d["frozen"]+d["other"])-first_bounds.keys()),
            repeat_confirmed_by_time_lower_bound=sum(r["repeat"] for r in elapsed),
            error_confirmed_by_time_lower_bound=sum(r["error"] for r in elapsed),
            unverifiable_confirmed_by_time_lower_bound=sum(r["unverifiable"] for r in elapsed),
            effective_mask_count=real.count(MASK),mask_fraction=real.count(MASK)/max(stop,1),
            visible_lexical_union_count=s["visible_lexical_union_count"],cumulative_actual_writes=s["cumulative_actual_writes"],
            timing="OFFLINE_LOWER_BOUND_FROM_SENTENCE_COMPLETE_TIME_NOT_CAUSAL"))
    return has_coverage


def main():
    started=perf_counter()
    panel=readdata("PR7-M/pr7m_frozen_image_panel.json")
    old=readdata("PR6/run_plan.json")
    cells={(c["image"]["image_id"],c["L"],c["S"]): c for c in old["cells"]}
    e8_plan=readdata("E8/panel.json")
    assert all(e8_plan[k]==old[k] for k in ("environment","source_lock","seed","tokenizer_sha256"))
    det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",old["tokenizer_sha256"])
    ids={r["image_id"] for r in panel["fixed_granularity"]}
    facts={r["image_id"]:{v["fact_id"]:v["proposition"] for v in r["frozen_reference"]} for r in jsonlines("PR7-M/pr7m_visual_fact_annotations.jsonl")}
    l0={(int(r["image_id"]),int(r["L"]),int(r["S"])):r for r in rows("L0/l0_semantic_capacity.csv")}
    fixed={}
    baselines={(r["path"],r["arm"]):r for r in rows("PR6-R/pr6r_completed_paths.csv")}
    for r in jsonlines("E8/e8_length_generation.jsonl"):
        k=(int(r["image_id"]),r["L"],r["S"])
        i,L,S=k
        if i not in ids or (L,S) not in ((64,16),(128,32),(256,64)):
            continue
        assert k not in fixed
        assert r["geometry"]["image_sha256"]==next(v["image_sha256"] for v in panel["fixed_granularity"] if v["image_id"]==i)
        assert r["B"]==L and r["trace"]
        cell=cells.get(k)
        if cell:
            name=cell["path"]+"_B0.json.gz"
            src="PR6/gpu_evidence/worker_results/"+name if (ROOT/"PR6/gpu_evidence/worker_results"/name).is_file() else "PR6-R/gpu_evidence/worker_results/"+name
            n=readdata(src)
            assert digest(src)==baselines[cell["path"],"B0"]["reference_sha"]
            final_equal=r["ids"]==cell["ids"]==n["ids"] and r["nfe"]==n["nfe"]
            prefill=r["geometry"].get("prompt_embedding_sha256")
            if prefill:
                assert prefill==cell["prefill_sha"]
            traces_equal=len(r["trace"])==len(n["trace"]) and all(a["before"]==b["real"] and a["after"]==b["after"] for a,b in zip(r["trace"],n["trace"]))
            EQ.append(dict(path=cell["path"],condition="E8_FIXED4_VS_PR6_B0",passed=final_equal and traces_equal, final_equal=final_equal, traces_equal=traces_equal,
                           evidence="ids, full per-forward real/after, image SHA, NFE", prefill_hash_available=bool(prefill)))
        q=l0[k]
        p=f"Fixed4_{i}_L{L}"
        d=dict(path=p,scope="Fixed4",image_id=i,L=L,B=L,S=S,source="E8+L0",status="COMPLETE",
               exact_pr6_trajectory=(final_equal and traces_equal) if cell else "NOT_APPLICABLE",
               **observed_repetition(det,r["ids"]))
        d.update(quality_fields(dict(frozen=json.loads(q["supported_frozen_ids"]),other=json.loads(q["other_supported_labels"]),
             incorrect=int(q["erroneous_mentions"]),unverifiable=int(q["unsupported_mentions"]),
             repeated_correct=int(q["repeated_confirmed_mentions"]),semantic_supported_mentions=int(q["confirmed_claim_mentions"]),
             semantic_status="ARCHIVED_PROPOSITION_LABELS",undecidable_blocks=int(q["undecidable_or_broken_blocks"]),
             language_quality="SEE_L0_QUALITY_REVIEW"),
             set(facts[i]),"L0 sentence/proposition review"))
        summarize_trace(d,r,r["trace"],"Fixed4")
        count=0
        for frame in r["trace"]:
            prev=frame["before"]
            cur=frame["after"]
            stop=cur.index(EOT) if EOT in cur else len(cur)
            ev,invalid,_,_=det.run(tuple(cur[:stop]))
            count+=sum(a==MASK and b!=MASK for a,b in zip(prev,cur))
            frame["visible_lexical_union_count"]=len({j for e in ev for j in e[2]+e[3]})
            frame["cumulative_actual_writes"]=count
        propositions_l0(d,q,r["trace"],facts[i])
        COST.append(cost(d,r,"REUSED_E8"))
        fixed[k]=d
    assert len(fixed)==24
    top=load_top1(panel,det,facts)
    levels=defaultdict(list)
    for d in list(fixed.values())+top:
        if d.get("independent_correct_facts") is not None:
            d["fact_density"]=100*d["independent_correct_facts"]/d["effective_length"]
        if d.get("semantic_supported_mentions"):
            d["semantic_redundancy_ratio"]=d["repeated_correct"]/d["semantic_supported_mentions"]
        levels[d["scope"],d["L"]].append(d)
    fixed_rows=list(fixed.values())
    pairs=make_pairs(fixed_rows,top)
    write_csv("pr7m_fixed_granularity_results.csv",fixed_rows)
    write_csv("pr7m_top1_capacity_results.csv",top)
    write_csv("pr7m_length_matched_comparison.csv",pairs)
    write_csv("pr7m_fact_gain_loss.csv",pairs)
    for name, records in (("pr7m_information_density.csv",fixed_rows+top),("pr7m_fact_coverage.csv",fixed_rows+top),
          ("pr7m_fact_formation_timeline.csv",TIMELINE),("pr7m_information_saturation.csv",SAT),
          ("pr7m_eot_analysis.csv",EOTS),("pr7m_commitment_distribution.csv",COMMIT),("pr7m_cost_report.csv",COST)):
        write_csv(name,records)
    with (HERE/"pr7m_semantic_propositions.jsonl").open("w") as f:
        for row in PROPS:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    write_json("pr7m_model_equivalence.json",dict(environment=old["environment"],source_lock=old["source_lock"],
           tokenizer_sha256=old["tokenizer_sha256"],native_and_pr3_as_archived=EQ,
           pr6r_exact_frame="PR6-R/gpu_evidence/worker_results/observer_failure_replay.json",
           current_top1="original native generator, observe-only, no extra forward"))
    write_json("capacity_summary.json",dict(groups=[group_summary(k,v) for k,v in levels.items()],
        elapsed_cpu_seconds=perf_counter()-started))


def cost(d,r,source):
    return dict(path=d["path"],scope=d["scope"],image_id=d["image_id"],source=source,
        reused_forward=r["nfe"] if source.startswith("REUSED") else 0,
        new_forward=0 if source.startswith("REUSED") else r["nfe"],
        seconds=r.get("seconds"),vision_seconds=r.get("vision_seconds",r.get("vision_seconds_once_for_pair")),
        observer_seconds=r.get("observer_seconds",r.get("trace_seconds")),
        peak_reserved_mib=r.get("peak_reserved_mib"))


def load_top1(panel,det,facts):
    records=[]
    prior={(int(r["image_id"]),int(r["L"])):r for r in rows("PR3/pr3_nfe_matched_comparison.csv") if r["arm"]=="A1"}
    new_dir=HERE/"gpu_evidence/worker_results"
    reviewed=readdata("PR7-M/top1_l64_quality.json") if (HERE/"top1_l64_quality.json").is_file() else {}
    witnesses=readdata("PR7-M/top1_archived_proposition_witnesses.json")
    st0_add()
    for image in panel["top1"]:
        i=image["image_id"]
        for L in (64,128,256):
            p=f"Top1_{i}_L{L}"
            d=dict(path=p, scope="Top1",image_id=i,L=L,B=L,S=L)
            if L==64:
                name=new_dir/f"{i}_L64_Top1.json.gz"
                if not name.is_file():
                    records.append(dict(**d,status="PENDING_GPU"))
                    continue
                r=readdata(name)
                assert r["geometry"]["image_sha256"]==image["image_sha256"]
                q=reviewed.get(str(i),{})
                if q:
                    d.update(quality_fields(q,set(facts[i]),"PR7-M image-paired assistant review"))
                    add_top1_propositions(d,r,facts[i],det)
            else:
                r=readdata(f"PR3/gpu_evidence/L{L}/{i}_A1.json.gz")
                q=prior[i,L]
                assert r["f1"]["pass"] and q["same_returned_ids_as_threshold"]=="True"
                assert [r[k] for k in ("L","B","S")]==[L,L,L] and r["nfe"]==int(q["nfe"])
                EQ.append(dict(path=p,condition="PR3_A1_PR2_F1",passed=True,evidence=r["f1"]))
                d.update(quality_fields(dict(frozen=json.loads(q["supported_frozen_ids"]),
                    other=json.loads(q["additional_verified_correct"]),language_quality=q["language_quality"],
                    semantic_grade=q["semantic_redundancy"],incorrect=int(q["false_unique_facts"]),
                    unverifiable=int(q["unverifiable_unique_facts"]),semantic_status="ARCHIVED_ORDINAL_NOT_RATIO",
                    ambiguous_reused_claim_locations=MISSING),set(facts[i]),"PR3 exact thresholds matched"))
            if L!=64:
                d["claims"]=witnesses[f"{i}_{L}"]
                add_top1_propositions(d,r,facts[i],det)
            d.update(status="COMPLETE",source="NEW_NATIVE" if L==64 else "PR3_A1",
                     **observed_repetition(det,r["ids"]))
            summarize_trace(d,r,r["trace"],"Top1")
            COST.append(cost(d,r,"NEW_TOP1" if L==64 else "REUSED_PR3"))
            records.append(d)
    return records


def add_top1_propositions(d,r,facts,det):
    # Audit quote offsets and verify that whole decoded tokens map back to this exact path.
    enc=det.tokenizer.encode(r["text"],add_special_tokens=False)
    mapping=enc.ids==r["ids"]
    writes={j:s["forward"] for s in r["trace"] for j in s["actual_writes"]}
    moments=[]
    for claim in d.pop("claims",[]):
        quote=claim["quote"]
        start=r["text"].find(quote)
        assert start>=0,(d["path"],quote)
        end=start+len(quote)
        positions=[i for i,(a,b) in enumerate(enc.offsets) if a<end and b>start] if mapping else []
        upper=max((writes[i] for i in positions),default=MISSING)
        row=dict(path=d["path"],image_id=d["image_id"],scope="Top1",review_scope="EXHAUSTIVE_L64" if d["L"]==64 else "WITNESS_ONLY_DO_NOT_USE_AS_COMPLETE_COUNTS",
                 factual_status=claim["status"],
                 semantic_class=claim.get("semantic_class","FIRST_OR_NONREDUNDANT"),claim_id=claim["id"],
                 frozen_proposition=facts.get(claim["id"],MISSING),sentence=quote,chars=[start,end],
                 token_positions=positions if mapping else MISSING,sentence_time_upper_bound=upper)
        PROPS.append(row)
        TIMELINE.append(dict(**row,forward=upper,timing="ATTESTED_EVIDENCE_TOKENS" if positions else MISSING))
        if upper!=MISSING:
            moments.append((upper,claim))
    for frame in r["trace"]:
        t=frame["forward"]
        stop=frame["after"].index(EOT) if EOT in frame["after"] else d["L"]
        examined=[c for f,c in moments if f<=t]
        fact_ids={c["id"] for c in examined if c["status"]=="correct"}
        SAT.append(dict(path=d["path"],image_id=d["image_id"],scope="Top1",forward=t,
                        timing="ATTESTED_CONSERVATIVE_CUMULATIVE_WITNESSES",
                        facts_confirmed_by_sentence_upper_bound=len(fact_ids),
                        frozen_facts_confirmed_lower_bound=len(fact_ids & facts.keys()),
                        frozen_den=len(facts),remaining_frozen_not_yet_confirmed=len(facts)-len(fact_ids & facts.keys()),
                        effective_mask_count=frame["after"][:stop].count(MASK),
                        mask_fraction=frame["after"][:stop].count(MASK)/max(1,stop),cumulative_actual_writes=t,
                        repeat_confirmed_by_time_lower_bound=sum(c.get("semantic_class") in ("A","B") for c in examined),
                        error_confirmed_by_time_lower_bound=sum(c["status"]=="error" for c in examined),
                        unverifiable_confirmed_by_time_lower_bound=sum(c["status"]=="unverifiable" for c in examined)))


def st0_add():
    verified={r["path"] for r in rows("ST0/st0_generation_results.csv") if r["status"]=="MEASURED_NATIVE"}
    for r in rows("ST0/st0_fact_completion_timeline.csv"):
        if r["path"] not in verified:
            continue
        row=dict(r,scope="ST0_DIFFERENT_PROMPT_SEPARATE")
        if r["record"]=="coverage":
            SAT.append(row)
        elif r["record"]!="":
            TIMELINE.append(row)


def make_pairs(fixed,top):
    index={(r["scope"],r["image_id"],r["L"]):r for r in fixed+top}
    pairs=[]
    for scope in ("Fixed4","Top1"):
        ids=sorted({r["image_id"] for r in fixed+top if r["scope"]==scope})
        for i in ids:
            for a,b in ((64,128),(128,256),(64,256)):
                pairs.append(pair(index[scope,i,a],index[scope,i,b],"LENGTH_WITHIN_"+scope))
    for d in top:
        pairs.append(pair(index["Fixed4",d["image_id"],d["L"]],d,"SAME_L_FIXED4_VS_TOP1"))
    return pairs


def pair(a,b,mode):
    def both(k):
        return a.get(k) is not None and b.get(k) is not None
    comparable="frozen" in a and "frozen" in b
    first=set(a.get("frozen",[]))
    second=set(b.get("frozen",[]))
    return dict(comparison=mode,image_id=a["image_id"],path_a=a["path"],path_b=b["path"],
        capacity_a=a["L"],capacity_b=b["L"],status_a=a["status"],status_b=b["status"],
        frozen_fact_gain=sorted(second-first) if comparable else MISSING,
        frozen_fact_loss=sorted(first-second) if comparable else MISSING,
        # Extra facts have free-text labels in different archives and are not canonical across all arms.
        all_independent_fact_gain_loss="MISSING_UNRECONCILED_EXTRA_FACT_IDS",
        independent_fact_count_delta=b["independent_correct_facts"]-a["independent_correct_facts"] if both("independent_correct_facts") else MISSING,
        density_delta=b["fact_density"]-a["fact_density"] if both("fact_density") else MISSING,
        NFE_delta=b["actual_nfe"]-a["actual_nfe"] if both("actual_nfe") else MISSING)


def group_summary(k,records):
    complete=[r for r in records if r["status"]=="COMPLETE"]
    d=dict(scope=k[0],L=k[1],complete=len(complete),planned=len(records))
    for field in ("actual_nfe","effective_length","independent_correct_facts","fact_density",
                  "semantic_redundancy_ratio","token_union_coverage"):
        d[field]=safe_mean(r.get(field) for r in complete)
        d[field+"_n"]=sum(r.get(field) is not None for r in complete)
    for kind in KINDS:
        d[kind+"_positive"]=sum(r[kind+"_count"]>0 for r in complete)
        d[kind+"_eval"]=sum(r[kind+"_count"]>0 or r["lexical_complete"] for r in complete)
    d["historical_material"]=sum(r.get("semantic_grade")=="MATERIAL" for r in complete)
    return d


if __name__=="__main__":
    main()
