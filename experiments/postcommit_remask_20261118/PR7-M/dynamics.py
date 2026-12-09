"""PR7-M1: reconstruct archived visible states, keeping outcome labels offline."""
import json
import sys
from collections import defaultdict,Counter
from itertools import takewhile
from time import perf_counter

from common import HERE,ROOT,readdata,jsonlines,rows,write_csv,write_json,safe_mean
sys.path.insert(0,str(ROOT/"PR2"))
from virtual import Detector,MASK,EOT

KINDS = ("R1","R1_FUNCTION","R2","R3","PARTIAL_PHRASE")


def integer(x):
    return int(x) if x and x != "MISSING" else None


def probability(metric,token):
    if metric and token in metric["ids"]:
        return metric["pp"][metric["ids"].index(token)]
    return None


def frame_stats(groups):
    summary=[]
    for (kind,outcome), records in sorted(groups.items()):
        per_image=defaultdict(list)
        for r in records:
            per_image[r["image_id"]].append(r)
        rec=dict(kind=kind,outcome=outcome,events=len(records),images=len(per_image))
        for field in ("f0_entropy","f0_probability","fraction_same_prev1","probability_gain_to_last_mask",
                      "entropy_delta_to_last_mask","f0_virtual_streak","lead_to_planned","lead_to_written",
                      "lead_to_real","f0_last2","f0_last3_structural"):
            means=[safe_mean(r[field] for r in image) for image in per_image.values()]
            rec[field+"_image_mean"]=safe_mean(means)
            rec[field+"_images"]=sum(x is not None for x in means)
        summary.append(rec)
    return summary


def main():
    clock=perf_counter()
    plan=readdata("PR6/run_plan.json")
    cells={r["path"]:r for r in plan["cells"]}
    det=Detector(ROOT.parents[1]/"server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json",plan["tokenizer_sha256"])
    frames=defaultdict(dict)
    for f in jsonlines("PR2/pr2_virtual_sequence_timeline.jsonl"):
        if f["path"] in cells and f["policy"]=="fixed":
            expected=cells[f["path"]]["trace"][f["forward"]-1]
            assert all(f[k]==expected[k] for k in ("real","virtual","actual_after","actual_writes","planned_positions"))
            frames[f["path"]][f["forward"]]=f
    assert len(frames)==24 and sum(map(len,frames.values()))==1017
    metrics=defaultdict(dict)
    for r in rows("PR0/pr0_prediction_entropy.csv"):
        if r["path"] not in frames or r["before"] != str(MASK):
            continue
        path,t,j=r["path"],int(r["forward"]),int(r["pos"])
        current=frames[path][t]
        assert current["real"][j]==MASK and current["virtual"][j]==int(r["native_top1"])
        metrics[path,t][j]=dict(ids=json.loads(r["top_ids"]),pp=json.loads(r["top_probs"]),
                            entropy=float(r["entropy"]),margin=float(r["margin_logit"]),
                            js=float(r["temporal_js"]) if r["temporal_js"] else None)
    outcome_rows=[]
    matched=[]
    groups=defaultdict(list)
    coverage=[]
    frame_rows=[]
    for path,ff in frames.items():
        base=cells[path]["image"]
        final_tokens=tuple(cells[path]["ids"])
        final_events=det.run(final_tokens)[0]
        final_risk={j for key in final_events for j in key[2]+key[3]}
        expected_mask=0
        n_with=0
        for t,f in ff.items():
            v,real,a=f["virtual"],f["real"],f["actual_after"]
            stop=real.index(EOT) if EOT in real else len(real)
            valid_masks=[j for j,x in enumerate(real[:stop]) if x==MASK]
            expected_mask+=len(valid_masks)
            n_with+=sum(j in metrics[path,t] for j in valid_masks)
            frame_rows.append(dict(path=path,image_id=base["image_id"],L=f["L"],S=f["S"],forward=t,
                visible_text=det.tokenizer.decode(real[:stop],skip_special_tokens=False),eot=stop if EOT in real else None,
                valid_mask_count=len(valid_masks),valid_mask_fraction=len(valid_masks)/max(1,stop),
                actual_write_count=len(f["actual_writes"]),native_plan_count=len(f["planned_positions"]),
                virtual_event_count=len(f["virtual_event_ids"]),real_event_count=len(f["real_event_ids"]),
                invalid_virtual_ranges=f["invalid_virtual_runs"]))
        coverage.append(dict(path=path,image_id=base["image_id"],L=cells[path]["L"],S=cells[path]["S"],frames=len(ff),
            full_mask_top1=True,top5_positions=n_with,expected_active_mask_positions=expected_mask,
            full_entropy_positions=n_with,arbitrary_candidate_probability="MISSING_OUTSIDE_SAVED_TOP5",top10="MISSING",
            full_distribution_snapshots="MISSING",adjacent_full_distribution_js="PR0_SAVED_IF_AVAILABLE",
            full_virtual=True,actual_commits=True,strict_roundtrip="PER_FRAME_VALID_AND_INVALID_RUNS",
            target_final_alignment="AVAILABLE_WITH_CENSORING"))
    known_rows=[r for r in rows("PR2/pr2_virtual_repetition_events.csv") if r["path"] in frames and r["policy"]=="fixed"]
    exclusions=Counter()
    with (HERE/"pr7m_prediction_dynamics.jsonl").open("w") as stream:
        for r in known_rows:
            path=r["path"]
            ff=frames[path]
            pos1,pos2=json.loads(r["first"]),json.loads(r["second"])
            positions=pos1+pos2
            f0=integer(r["first_active"])
            real_at=integer(r["T_real"])
            planned=integer(r["T_planned"])
            finalized=r["T_final"]=="True"
            outcome = ("A" if f0 and real_at and real_at>=f0 and finalized else
                       "B" if f0 and real_at and real_at>=f0 else
                       "C" if f0 and r["category"]=="DISAPPEARED" and not finalized else "D")
            summary=dict(path=path,image_id=int(r["image_id"]),kind=r["kind"],event_id=r["event_id"],
              coordinates=[pos1,pos2],terms=json.loads(r["words"]),outcome=outcome,archive_category=r["category"],
              F0=f0,first_planned=planned,first_real=real_at,final_repeat=finalized,
              future_labels_offline=True,reason=r["first_reason"])
            if not f0 or not positions:
                exclusions[r["category"]]+=1
                outcome_rows.append(summary)
                continue
            cur=ff[f0]
            targets=[j for j in positions if cur["real"][j]==MASK]
            if not targets:
                summary.update(outcome="D", reason="ARCHIVED_VIRTUAL_WITH_NO_CURRENT_MASK_COMPONENT")
                exclusions["ARCHIVED_VIRTUAL_WITH_NO_CURRENT_MASK_COMPONENT"]+=1
                outcome_rows.append(summary)
                continue
            f0_ids={j:cur["virtual"][j] for j in targets}
            first_write=min((t for t,x in ff.items() if t>=f0 and any(j in x["actual_writes"] for j in targets)),default=None)
            last=defaultdict(dict)
            next_ids=[]
            stable_after=0
            for t in range(f0,len(ff)+1):
                if r["event_id"] not in ff[t]["virtual_event_ids"]: break
                stable_after+=1
            prior_structural=0
            for t in range(f0,0,-1):
                if r["event_id"] not in ff[t]["virtual_event_ids"]: break
                prior_structural+=1
            for t,f in ff.items():
                pending=[j for j in targets if f["real"][j]==MASK]
                if not pending:
                    continue
                stop=f["real"].index(EOT) if EOT in f["real"] else len(f["real"])
                a=[]
                for j in pending:
                    m=metrics[path,t].get(j)
                    prev=ff.get(t-1)
                    previous=prev["virtual"][j] if prev and prev["real"][j]==MASK else None
                    item=dict(position=j,mask=True,top1=f["virtual"][j],candidate=f0_ids[j],
                       candidate_probability=probability(m,f0_ids[j]),top1_confidence=probability(m,f["virtual"][j]),
                       entropy=m["entropy"] if m else None,margin=m["margin"] if m else None,
                       archived_full_distribution_adjacent_js=m["js"] if m else None,
                       changed_from_previous=f["virtual"][j]!=previous if previous is not None else None,
                       actual_commit=j in f["actual_writes"],before_visible_eot=j<stop)
                    if j < stop and t>=f0:
                        last[j]=item
                    if t==f0+1 and j<stop:
                        next_ids.append(f["virtual"][j]==f0_ids[j])
                    a.append(item)
                stream.write(json.dumps(dict(path=path,event_id=r["event_id"],forward=t,rel_f0=t-f0,
                    rel_first_write=t-first_write if first_write else None,rel_real=t-real_at if real_at else None,
                    masked_fraction=f["real"][:stop].count(MASK)/max(1,stop),
                    strict_signature_visible=r["event_id"] in f["virtual_event_ids"],
                    visible_committed_reference=all(f["real"][j]!=MASK and j<stop for j in pos1) or
                        all(f["real"][j]!=MASK and j<stop for j in pos2),
                    committed_second_copy_positions=sum(f["real"][j]!=MASK and j<stop for j in pos2),
                    planned_count=len(f["planned_positions"]),eot=stop if EOT in f["real"] else None,
                    frame_text_reference=f"{path}:{t}",positions=a),ensure_ascii=False,separators=(",",":"))+"\n")
            initial=[metrics[path,f0].get(j) for j in targets]
            changed=0
            ncomp=0
            for j in targets:
                history=[x["virtual"][j] for t,x in ff.items() if t>=f0 and x["real"][j]==MASK]
                changed+=sum(a!=b for a,b in zip(history,history[1:]))
                ncomp+=max(0,len(history)-1)
            run_lengths=[len(list(takewhile(lambda f:f["real"][j]==MASK and f["virtual"][j]==f0_ids[j],
                                           list(ff.values())[f0-1:]))) for j in targets]
            prev=ff.get(f0-1)
            prev_same=[prev["virtual"][j]==f0_ids[j] for j in targets if prev and prev["real"][j]==MASK]
            summary.update(f0_entropy=safe_mean(m["entropy"] if m else None for m in initial),
              f0_probability=safe_mean(probability(m,f0_ids[j]) for j,m in zip(targets,initial)),
              fraction_same_prev1=safe_mean(prev_same),next_same_fraction=safe_mean(next_ids),
              adjacent_top1_same_after_f0=(ncomp-changed)/ncomp if ncomp else None, switches=changed,
              f0_last2=safe_mean(prev_same),f0_last3_structural=prior_structural>=3,
              top1_run_after_f0_mean=safe_mean(run_lengths),f0_virtual_streak=stable_after,f0_masked_positions=targets,
              probability_gain_to_last_mask=safe_mean(last[j]["candidate_probability"]-probability(m,f0_ids[j])
                    for j,m in zip(targets,initial) if j in last and last[j]["candidate_probability"] is not None and probability(m,f0_ids[j]) is not None),
              entropy_delta_to_last_mask=safe_mean(last[j]["entropy"]-m["entropy"] for j,m in zip(targets,initial)
                    if m and j in last and last[j]["entropy"] is not None),
              first_target_write=first_write,lead_to_planned=planned-f0 if planned is not None else None,
              lead_to_written=first_write-f0 if first_write is not None else None,lead_to_real=real_at-f0 if real_at else None)
            outcome_rows.append(summary)
            groups[r["kind"],outcome].append(summary)
            match_control(frames,metrics,det,cells,r,summary,targets,final_risk,matched)
    for r in rows("PR6-R/pr6r_deferred_candidate_dynamics.csv"):
        matched.append(dict(record="DEFERRED_OUTCOME_DESCRIPTIVE",path=r["path"],image_id=r["image_id"],
             class_label="D_WRITTEN_BACK" if r["original_written"]=="True" else "E_DIFFERENT_ID",
             arm=r["arm"],position=r["position"],F0=r["forward"],kinds=json.loads(r["kinds"]),
             next_top1_changed=r["next_top1_changed"],old_p_next=r["old_p_next"],entropy_next=r["next_entropy"],
             target_exists_final=r["target_exists_final"],status="SELECTED_BY_PR6_POLICY_NOT_CAUSALLY_MATCHED"))
    write_csv("pr7m_archive_coverage.csv",coverage)
    write_csv("pr7m_virtual_candidate_outcomes.csv",outcome_rows)
    write_csv("pr7m_prediction_persistence.csv",frame_stats(groups))
    write_csv("pr7m_matched_candidate_controls.csv",matched)
    write_csv("pr7m_precommitment_timeline.csv",frame_rows)
    write_json("dynamics_summary.json",dict(outcomes=dict(Counter(r["outcome"] for r in outcome_rows)),excluded=exclusions,
          matched=dict(Counter(r["status"] for r in matched)),elapsed_cpu_seconds=perf_counter()-clock))


def match_control(frames,metrics,det,cells,r,event,targets,final_risk,matched):
    if event["outcome"] not in ("A","C"):
        return
    path,t=r["path"],event["F0"]
    f=frames[path][t]
    if t<2:
        return
    previous=frames[path][t-1]
    for pos in targets:
        pm=metrics[path,t].get(pos)
        if not pm or previous["real"][pos]!=MASK:
            continue
        # Same native path and round. Planned ordinary writes form a conservative normal control pool.
        candidates=[]
        for j in f["actual_writes"]:
            cm=metrics[path,t].get(j)
            if j in final_risk or j in targets or j<2 or cm is None or previous["real"][j]!=MASK or abs(j-pos)>48:
                continue
            p=probability(pm,f["virtual"][pos])
            q=probability(cm,f["virtual"][j])
            if p is None or q is None or abs(p-q)>.15:
                continue
            local = lambda j: f["real"][max(0,j-2):j+3].count(MASK)
            candidates.append((abs(p-q),abs(j-pos),j,abs(local(pos)-local(j)),p,q))
        first=min(candidates,default=None)
        if not first:
            continue
        gap,distance,j,local_gap,p,q=first
        matched.append(dict(record="ORDINARY_MATCH",path=path,image_id=r["image_id"],kind=r["kind"],
          outcome=event["outcome"],event_id=r["event_id"],F0=t,risk_position=pos,ordinary_position=j,
          status="WEAK_SAME_FRAME_POS_CONFIDENCE",p_risk=p,p_ordinary=q,p_gap=gap,distance=distance,
          local_mask_count_gap=local_gap,word_class_and_width="MISSING_NOT_STRICT_MATCH",
          risk_stable_prev=previous["virtual"][pos]==f["virtual"][pos],
          ordinary_stable_prev=previous["virtual"][j]==f["virtual"][j],
          risk_entropy=pm["entropy"],ordinary_entropy=metrics[path,t][j]["entropy"]))


if __name__=="__main__":
    main()
