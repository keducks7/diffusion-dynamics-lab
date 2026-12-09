"""Produce PR2 metrics, costs, and reproducible verification inputs."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import mean, median

from analyze import HERE, KINDS, MAIN, SOURCE, read, setup_paths, table
from quality import rows


def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def nmean(xs):
    xs = [x for x in xs if x is not None and x != "MISSING"]
    return mean([float(x) for x in xs]) if xs else None


def verified_conditions(data):
    conditions = defaultdict(list)
    for row in data:
        conditions[row["policy"],int(row["L"]),row["S"]].append(row)
    return conditions


def confidence_distribution():
    groups=defaultdict(dict)
    with (HERE/"pr2_high_confidence_repetition.csv").open(newline="") as stream:
        import csv
        for row in csv.DictReader(stream):
            group=(row["policy"],row["L"],row["S"],row["kind"],row["component_level"],row["present_final"],row["p_bin"])
            component=(row["path"],row["position"])
            groups[group][component]=row["image_id"]
    table("pr2_confidence_bins.csv",[
        dict(policy=p,L=l,S=s,kind=k,component_level=level,present_final=final,confidence_bin=b,
             unique_components=len(components),independent_images=len(set(components.values())))
        for (p,l,s,k,level,final,b),components in sorted(groups.items())])


def metrics():
    frozen, paths, failures=setup_paths()
    report=read(HERE/"analysis_summary.json")
    paths_table={r["path"]:r for r in rows(HERE/"pr2_fixed_threshold_comparison.csv")}
    assert len(paths_table)==len(paths) and set(paths_table)==set(paths)
    event=rows(HERE/"pr2_virtual_repetition_events.csv")
    summary=rows(HERE/"pr2_final_event_summary.csv")
    opportunity=rows(HERE/"pr2_actionable_remask_opportunities.csv")
    annotations=rows(HERE/"pr2_quality_review.csv")
    quality={r["path"]:r for r in annotations}
    historic_cost={r["path"]:r for r in rows(SOURCE/"PR0/pr0_cost_report.csv")}
    cost, f1=[],[]
    groups=verified_conditions(paths_table.values())
    condition_metrics=[]
    for (policy,L,S), entries in sorted(groups.items(),key=str):
        pkeys={z["path"] for z in entries}
        thresholds=[paths[p] for p in pkeys if paths[p]["policy"]=="threshold"]
        er=[r for r in summary if r["path"] in pkeys and r["retained_final"]=="True"]
        g=dict(policy=policy,L=L,S=S,paths=len(entries),image_count=len({z["image_id"] for z in entries}),
            mean_nfe=nmean([z["nfe"] for z in entries]),mean_length=nmean([z["length"] for z in entries]),
            p_below_total=sum(int(z["actual_p_below_0_90"]) for z in entries),
            effective_token_writes_total=sum(int(z["length"]) for z in entries),
            mean_frozen_correct=nmean([z["frozen_correct_facts"] for z in entries]),
            mean_correct_facts=nmean([z["independent_correct_facts"] for z in entries]),
            mean_fact_coverage=nmean([z["coverage"] for z in entries]),
            mean_error_facts=nmean([z["false_unique_facts"] for z in entries]),
            mean_unverifiable=nmean([z["unverifiable_unique_facts"] for z in entries]),
            language_quality=Counter(z["language_quality"] for z in entries),redundancy=Counter(z["semantic_redundancy"] for z in entries))
        if thresholds:
            fb=sum(sum(f["fallback"] for f in p["trace"]) for p in thresholds)
            g.update(fallback=fb,fallback_fraction=fb/sum(p["nfe"] for p in thresholds),
                threshold_paths_nfe_span=[min(p["nfe"] for p in thresholds),max(p["nfe"] for p in thresholds)],
                true_model_forwards=sum(p["nfe"] for p in thresholds),
                new_eot_first_steps=Counter(str(p["eot_first_commit"]) for p in thresholds))
        for k in KINDS:
            r=[z for z in er if z["kind"]==k]
            evaluable=sum(z[k+"_positive"]!="MISSING" for z in entries)
            g[k]=dict(positive=sum(z[k+"_positive"]=="True" for z in entries),
                evaluable=evaluable, events=len(r),mean_covered_words=nmean([z[k+"_word_coverage"] for z in entries if z[k+"_positive"]!="MISSING"]),
                events_ge_tau=sum(z["all_components_high"]=="True" for z in r),
                independent_images_ge_tau=len({z["image_id"] for z in r if z["all_components_high"]=="True"}),
                ge_tau_same_step=sum(z["all_components_high"]=="True" and z["same_forward"]=="True" for z in r),
                independent_images_ge_tau_same_step=len({z["image_id"] for z in r if z["all_components_high"]=="True" and z["same_forward"]=="True"}),
                events_with_any_fallback=sum(z["any_fallback"]=="True" for z in r) if thresholds else None)
        condition_metrics.append(g)
    for key,item in paths.items():
        e=dict(path=key,image_id=item["image_id"],policy=item["policy"],L=item["L"],S=item["S"],observed_nfe=item["nfe"])
        if item["policy"]=="threshold":
            cost.append(dict(**e,phase="PR2_THRESHOLD_FORMAL",new_forwards=item["nfe"],
                 host="server22938",gpu=item["gpu"],wall_seconds=item["total_path_seconds"],
                 load_once_per_shard_seconds=item["load_seconds"],prefill_seconds=item["prefill_seconds"],
                 trace_operating_seconds=item["observer_seconds"],peak_allocated_mib=item["peak_allocated_mib"],
                 peak_reserved_mib=item["peak_reserved_mib"],includes_prior_vision_or_instrumentation="PR2_NATIVE_VISION_AND_READOUT"))
            f1.append(dict(**e,**item["f1"]))
        else:
            z=historic_cost[key]
            cost.append(dict(**e,phase="REUSED_PR0_FIXED",new_forwards=0,
                 host="server22986 (archive)",gpu=item["versions"]["gpu_uuid"],wall_seconds=z["wall_seconds"],
                 prefill_seconds=z["vision_prefill_seconds_once_per_image"],trace_operating_seconds=z["observe_host_seconds"],
                 peak_reserved_mib=z["reserved_mib"],includes_prior_vision_or_instrumentation="PR0_OBSERVED_LOGIT_ATTENTION_HIDDEN_VISION_PREFILL_SEPARATE"))
    for failed in failures:
        cost.append(dict(path=None, phase="PR2_THRESHOLD_FAILED", observed_nfe=failed.get("nfe"), new_forwards=failed.get("nfe"), **{k:v for k,v in failed.items() if k not in ("path", "nfe")}))
    cost.append(dict(path=None,phase="PR2_CPU_ARCHIVE_CONVERSION_AND_REVIEW",observed_nfe=0,new_forwards=0))
    table("pr2_cost_report.csv",cost)
    table("pr2_f1_equivalence.csv",f1)
    stat=defaultdict(list)
    for r in event:
        if r["first_active"]!="MISSING" and r["first_active"]!="":
            stat[r["policy"],r["kind"]].append(r)
    event_metrics=[]
    for (policy,kind),rs in sorted(stat.items()):
        known=[r for r in rs if r["known_outcome"]=="True"]
        confirmed=[r for r in known if r["category"] in ("SAME_ROUND","NEXT_1_4")]
        early=[r for r in confirmed if r["category"]=="NEXT_1_4"]
        image_rates=[]
        for image in sorted({r["image_id"] for r in known}):
            ra=[r for r in known if r["image_id"]==image]
            image_rates.append(sum(r["category"] in ("SAME_ROUND","NEXT_1_4") for r in ra)/len(ra))
        event_metrics.append(dict(policy=policy,kind=kind,n=len(rs),known=len(known),categories=Counter(r["category"] for r in rs),
           images=len({r["image_id"] for r in rs}),verified_images=len(image_rates),early_images=len({r["image_id"] for r in early}),
           n_0_4=len(confirmed),n_1_4=len(early),median_early=median(int(r["lead"]) for r in early) if early else None,
           mean_image_0_4=nmean(image_rates),retained=sum(r["T_final"]=="True" for r in known)))
    b=[]
    for (policy,L,S),entries in sorted(groups.items(),key=str):
        pkeys={e["path"] for e in entries}
        for kind in KINDS:
            legally_localized=[r for r in opportunity if r["path"] in pkeys and r["kind"]==kind]
            early=[r for r in legally_localized if r["B_in_1_to_4"]=="True"]
            planned_now=[r for r in early if r["pending_selected_now"]!="[]" and int(r["B_remaining_observed_forwards"])>0]
            known_budget=[r for r in planned_now if r["fixed_quota_deficit_when_eot_already_known"].isdigit()]
            oldp=[x for r in planned_now for x in json.loads(r["historical_p"])]
            b.append(dict(policy=policy,L=L,S=S,kind=kind,legal_rows=len(legally_localized),
               legal_images=len({r["image_id"] for r in legally_localized}),early_rows=len(early),
               early_images=len({r["image_id"] for r in early}),with_planned_now=len(planned_now),
               with_planned_now_images=len({r["image_id"] for r in planned_now}), image_list=sorted({r["image_id"] for r in planned_now}),
               deficit_observable=len(known_budget),min_deficit=min((int(r["fixed_quota_deficit_when_eot_already_known"]) for r in known_budget),default=None),
               rows_with_all_prior_p_high_at_tau=sum(all(p>=.9 for p in json.loads(r["historical_p"])) for r in planned_now),
               mean_p_pooled_components=nmean(oldp)))
    table("pr2_opportunity_summary.csv",b)
    table("pr2_condition_summary.csv",condition_metrics)
    confidence_distribution()
    aggregate=dict(condition_metrics=condition_metrics,event_metrics=event_metrics,opportunity_summary=b,
        fixed_forward=sum(x["nfe"] for x in paths.values() if x["policy"]=="fixed"),
        threshold_forward=sum(x["nfe"] for x in paths.values() if x["policy"]=="threshold"),
        threshold_f1=len(f1),threshold_f1_exact_witness=sum(r["exact_fixed_logit_witness"] is True for r in f1),
        fact_reviews_total=len(quality),fact_review_complete=sum(r["quality_status"]!="PENDING_OR_MISSING" for r in quality.values()),
        provisional_gpu_status=report["failures"],
        threshold_wall_seconds=nmean([r["wall_seconds"] for r in cost if r["phase"]=="PR2_THRESHOLD_FORMAL"]),
        threshold_peak_mib=max((float(r["peak_reserved_mib"]) for r in cost if r["phase"]=="PR2_THRESHOLD_FORMAL"),default=None))
    write("pr2_summary.json",aggregate)
    print(json.dumps({k:v for k,v in aggregate.items() if k not in ("condition_metrics","event_metrics","opportunity_summary")},ensure_ascii=False))


if __name__=="__main__":
    metrics()
