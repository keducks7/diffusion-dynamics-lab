"""Reanalyze PR0 entropy and prospective opportunities without model calls."""
from collections import defaultdict, Counter
import json
from math import ceil, log
from functools import lru_cache
import importlib.util

from common import HERE, PR0, KINDS, MASK, MISSING, avg, digest, get_events, load_predictions, read, rows, save, table

METRICS=("entropy","normalized_entropy","confidence","margin_logit","margin_probability","delta_entropy_pr0",
         "entropy_decrease","confidence_change","temporal_js","changed","candidate_persistence")
AB=(1,2,4,8,16,32,64)
MASK_EDGES=(0,.1,.25,.5,.75,.9,1)
PROGRESS_EDGES=(0,.125,.25,.5,.75,1)


def bands(x,edges):
    return next(f"{a:.3f}–{b:.3f}" for a,b in zip(edges,edges[1:]) if a<=x<b or (b==1 and x==1))


def setup():
    states=read(HERE/"states.json.gz")
    predictions=load_predictions()
    gate=read(PR0/"pr0_manifest.json")
    assert gate["paths_qualified"]==len(states)==len(predictions)==40 and set(states)==set(predictions)
    for p,r in states.items():
        assert r["nfe"]==len(r["trace"])==len(predictions[p])
        assert r["trace"][-1]["after"]==r["raw_ids"]
        for f in r["trace"]:
            d=predictions[p][f["forward"]]
            assert {q:d[q]["prediction"] for q in d}==dict(f["native_candidates"])
            for q in d:
                d[q]["normalized_entropy"]=d[q]["entropy"]/log(126349)
    return states,predictions


def entropy(states, pred, events,bad):
    groups=defaultdict(list)
    commits=[]
    fixed=[]
    matched=defaultdict(set)
    for a in rows(PR0/"pr0_matched_controls.csv"):
        if a["status"]=="MATCHED_HEURISTIC" and a["feature"]=="prediction_entropy":
            matched[a["path"],int(a["forward"]),a["kind"]].add(int(a["normal"]))
    known=defaultdict(set)
    from r2_regions import expanded
    for path,e in events.items():
        periodic=expanded(states[path]["ids"]) if path not in bad else {}
        for z in e:
            q1,q2=z["first"],z["second"]
            if z["kind"]=="R2" and path not in bad:
                q1,q2=periodic[tuple(q1),tuple(q2),tuple(z["words"])]
            known[path,z["kind"]].update((q,z["form"]) for q in list(q1)+list(q2))
    for path, frames in pred.items():
        r=states[path]
        for f,all_rows in frames.items():
            values=[x for x in all_rows.values() if x["active"]]
            if not values:
                continue
            sets={k:[] for k in ("all_mask","planned","not_planned","actual_exit_mask",*KINDS)}
            for x in values:
                sets["all_mask"].append(x)
                sets["planned" if x["planned"] else "not_planned"].append(x)
                if x["commit"]==f:
                    sets["actual_exit_mask"].append(x)
                    commits.append(dict(path=path,image_id=r["image_id"],L=r["L"],S=r["S"],forward=f,pos=x["pos"],
                           token=x["prediction"],mask_fraction=x["mask_fraction"],planned=x["planned"],
                           repetition_labels=[k for k in KINDS if any(q==x["pos"] and f<=end for q,end in known[path,k])],
                           full_lexical_coverage=path not in bad,**{k:x[k] for k in METRICS},native_conf=x["native_conf"]))
                if path not in bad:
                    for k in KINDS:
                        if any(q==x["pos"] and f<=end for q,end in known[path,k]):
                            sets[k].append(x)
            for k in KINDS:
                sets[f"matched_normal_{k}"]=[all_rows[p] for p in sorted(matched[path,f,k])
                                              if p in all_rows and all_rows[p]["active"]]
            times=[("progress",bands(f/r["S"],PROGRESS_EDGES)),("mask_fraction",bands(values[0]["mask_fraction"],MASK_EDGES))]
            if f in AB:
                times.append(("absolute_forward",f))
            for axis,tick in times:
                for label,indices in sets.items():
                    if indices:
                        groups[axis,tick,r["L"],r["S"],label].append((r["image_id"],f,indices))
    # Common mask positions, pairing the same image and L between schedules.
    families=defaultdict(dict)
    for path,r in states.items():
        families[r["image_id"],r["L"]][r["S"]]=path
    for (image,length), family in families.items():
        if len(family)<2:
            continue
        for time_axis,ticks in (("absolute_forward",AB),("progress",(.125,.25,.5,.75)),("mask_fraction",(.95,.825,.625,.375,.175,.05))):
            for tick in ticks:
                selected={}
                for s,path in family.items():
                    by=pred[path]
                    if time_axis=="absolute_forward":
                        if tick not in by:
                            break
                        f=tick
                    else:
                        value=lambda n: n/s if time_axis=="progress" else len(by[n])/length
                        f=min(by,key=lambda n:(abs(value(n)-tick),n))
                        gap=abs(value(f)-tick)
                        if gap>(.5/s if time_axis=="progress" else .05):
                            break
                    selected[s]=(path,f,{q for q,x in by[f].items() if x["active"]})
                if len(selected)!=len(family):
                    continue
                shared=set.intersection(*(z[2] for z in selected.values()))
                for s,(path,f,_) in selected.items():
                    current=[pred[path][f][q] for q in sorted(shared)]
                    if current:
                        groups[time_axis,tick,length,s,"common_mask_positions"].append((image,f,current))
                for q in sorted(shared):
                    for s,(path,f,_) in selected.items():
                        x=pred[path][f][q]
                        fixed.append(dict(axis=time_axis,tick=tick,image_id=image,L=length,S=s,forward=f,path=path,pos=q,
                              top1=x["prediction"],confidence=x["confidence"],entropy=x["entropy"],mask_fraction=x["mask_fraction"]))
    summary=[]
    for (axis,tick,l,s,label),group in sorted(groups.items(),key=lambda a:tuple(map(str,a[0]))):
        data=defaultdict(list)
        for image,f,ds in group:
            data[image].extend(ds)
        summary.append(dict(axis=axis,tick=tick,L=l,S=s,population=label,images=len(data),image_steps=len(group),
                     position_observations=sum(len(x) for x in data.values()),
                     **{m:avg(avg(x[m] for x in ds) for ds in data.values()) for m in METRICS}))
    table("pr1_entropy_step_comparison.csv",[r for r in summary if r["axis"]!="mask_fraction"])
    table("pr1_entropy_mask_ratio_comparison.csv",[r for r in summary if r["axis"]=="mask_fraction"])
    table("pr1_entropy_commitment_analysis.csv",commits)
    table("pr1_fixed_positions.csv",fixed)
    return summary


def f1(states,pred):
    by=defaultdict(list)
    vis=defaultdict(dict)
    for z in rows(PR0/"pr0_visual_attention_metrics.csv"):
        if z["forward"]=="1":
            vis[z["path"]][int(z["pos"]),int(z["layer"])]=(z["visual_mass"],z["visual_entropy"],z["top8_mass"])
    for p,r in states.items():
        by[r["image_id"],r["L"]].append(p)
    comparisons=[]
    from itertools import combinations
    for (image,l),paths in sorted(by.items()):
        for a,b in combinations(sorted(paths),2):
            x,y=states[a],states[b]
            u,v=pred[a][1],pred[b][1]
            assert set(u)==set(v)
            comparisons.append(dict(image_id=image,L=l,left=a,right=b,same_input=x["trace"][0]["before"]==y["trace"][0]["before"]
                  and x["geometry"]["prompt_embedding_sha256"]==y["geometry"]["prompt_embedding_sha256"],
                  native_top1_equal=all(u[q]["prediction"]==v[q]["prediction"] for q in u),
                  top5_ids_equal=all(u[q]["top_ids"]==v[q]["top_ids"] for q in u),
                  max_abs_entropy_delta=max(abs(u[q]["entropy"]-v[q]["entropy"]) for q in u),
                  visual_readouts_exact=vis[a]==vis[b],planned_equal=x["trace"][0]["positions"]==y["trace"][0]["positions"],
                  kernel_uuid_equal=x["versions"]["gpu_uuid"]==y["versions"]["gpu_uuid"],
                  full_logit_comparison="MISSING_PR0_NOT_ARCHIVED_EXCEPT_PROBE"))
    table("pr1_f1_archive_equivalence.csv",comparisons)


def opportunity(states):
    trace=[]
    seen=set()
    spec=importlib.util.spec_from_file_location("pr0_observable_detector",PR0/"analyze.py")
    detector=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector)

    @lru_cache(maxsize=80)
    def current_candidates(path,forward):
        frame=states[path]["trace"][forward-1]
        before=frame["before"]
        forecast=before.copy()
        for q,token in frame["native_candidates"]:
            if token not in detector.SPECIAL:
                forecast[q]=token
        past,_,words=detector.detect(before)
        planned,_,_=detector.detect(frame["after"])
        predicted,_,_=detector.detect(forecast)
        candidates=detector.opportunities(frame,past,planned,predicted,words)
        return {(view,e["event"]["kind"],tuple(e["event"]["first"]),tuple(e["event"]["second"])):e
                for (view,key),e in candidates.items()}
    for a in rows(PR0/"pr0_lead_time_analysis.csv"):
        if a["record"]=="retrospective_event_first_hit" and a["lead"].lstrip("-").isdigit():
            lead=int(a["lead"])
            trace.append(dict(path=a["path"],image_id=a["image_id"],kind=a["kind"],signal=a["signal"],
               first_detected=int(a["forward"]),first_structure=MISSING,formation=int(a["onset"]),lead=lead,
               scope="retrospective_earlier_than_horizon" if lead>4 else "retrospective_0–4",
               category="D",independent_localization=False,status="LABEL_USED_ONLY_OFFLINE"))
        if a["record"]!="online_candidate":
            continue
        key=(a["path"],a["forward"],a["view"],a["kind"], a["first"],a["second"])
        if key in seen:
            continue
        seen.add(key)
        r=states[a["path"]]
        f=int(a["forward"])
        g=r["trace"][f-1]; state=g["before"]
        formation=int(a["onset"]) if a["onset"].isdigit() else None
        lead=int(a["lead"]) if a["lead"].lstrip("-").isdigit() else None
        first,second=json.loads(a["first"]),json.loads(a["second"])
        k=int(a["K"])
        upcoming=[q for q in first+second if state[q]==MASK]
        record=current_candidates(a["path"],f)[a["view"],a["kind"],tuple(first),tuple(second)]
        assert (record["k"],record["committed"],record["pending"])==(k,int(a["risk_tokens_committed"]),upcoming)
        qualifies=formation is not None and lead is not None and 0<=lead<=4
        native_quota=sum(state[q]==MASK and token!=MASK for q,token in zip(g["positions"],g["proposed"],strict=True))
        stop=state.index(126348) if 126348 in state else r["L"]
        live=sum(x==MASK for x in state[:stop])
        remainder=r["nfe"]-f
        later_native=sum(sum(t["before"][q]==MASK and q<stop and y!=MASK
            for q,y in zip(t["positions"],t["proposed"],strict=True)) for t in r["trace"][f:])
        needed=max(0,live-native_quota)+k
        gap=max(0,needed-later_native)
        reserve=int(ceil(needed/remainder)) if remainder else None
        valid=bool(k and remainder and record["selectable"] and qualifies)
        trace.append(dict(path=a["path"],image_id=a["image_id"],kind=a["kind"],signal=a["view"],
                  first_detected=f,first_structure=f,formation=formation,lead=lead,
                  scope="online_event_with_0–4_target" if qualifies else "online_without_a_verified_0–4_target",
                  category="B" if k>0 and upcoming else "A" if a["risk_tokens_committed"]=="0" else "D",
                  number_committed_components=k,place_to_remask="FORMING_COPY" if k else MISSING,
                  actual_legal_positions=record["edit"],selected_risk_this_forward=record["selectable"],
                  strict_prospective_B=valid,existing_same_kind_elsewhere=a["existing_same_kind_elsewhere"]=="True",
                  first=first,second=second,pending=upcoming,native_quota=native_quota,
                  active_mask=live,native_remaining_forward=remainder,needed_extra_writes_under_native_capacity=gap,
                  min_mean_quota_if_reallocated=reserve,
                  independent_localization=True,status="NO_FUTURE_FORWARD" if not remainder else
                                      "NEEDS_EXTRA_WRITES" if valid and gap else "GEOMETRY_ONLY_UNVERIFIED"))
    table("pr1_actionable_remask_opportunities.csv",trace)
    return trace


def main():
    states,pred=setup()
    events,bad=get_events()
    h=entropy(states,pred,events,bad)
    f1(states,pred)
    a=opportunity(states)
    src=read(PR0/"pr0_manifest.json")["frozen"]
    save("cpu_summary.json",dict(native_paths=len(states),native_nfe=sum(x["nfe"] for x in states.values()),
        fully_localizable_paths=len(states)-len(bad),source_frozen=src,archived_state_sha=digest(HERE/"states.json.gz"),
        phase1_model_forward=0,horizon_audit=dict(retrospective_lead_gt4=sum(x["scope"]=="retrospective_earlier_than_horizon" for x in a),
        exact_online_B_images=sorted({x["image_id"] for x in a if x["category"]=="B" and x["scope"]=="online_event_with_0–4_target" and x.get("lead",0)>0}),
        strict_early_B_images=sorted({x["image_id"] for x in a if x.get("strict_prospective_B") and x["lead"]>0})),
        entropy_groups=len(h)))
if __name__=="__main__":
    main()
