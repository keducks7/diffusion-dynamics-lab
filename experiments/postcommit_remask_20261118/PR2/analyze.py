"""Analyze fixed and pure-threshold paths without model calls or future-derived candidates."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
from functools import lru_cache
import json
import os
from pathlib import Path
from statistics import mean, median

from virtual import Detector, EOT, HERE, KINDS, MASK, SOURCE, flat, assessment

MISSING = "MISSING"
TAU = 0.90
MAIN = ("R1", "R2", "R3")


def read(file):
    if file.suffix == ".gz":
        with gzip.open(file, "rt") as handle:
            return json.load(handle)
    return json.loads(file.read_text())


@lru_cache(maxsize=50000)
def key_id(key):
    return sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:24]


def table(filename, records, header=()):
    dest = HERE / filename
    tmp = dest.with_suffix(".tmp")
    fields = list(dict.fromkeys(k for r in records for k in r)) or header
    with tmp.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                           if isinstance(v, (dict,list,tuple)) else MISSING if v is None else v for k,v in r.items()})
    tmp.replace(dest)


def prob_bin(p):
    if p is None:
        return MISSING
    return next((name for bound,name in ((.50,"<0.50"),(.80,"[0.50,0.80)"),(.90,"[0.80,0.90)"),
                                         (.95,"[0.90,0.95)")) if p < bound), ">=0.95")


def native_predictions():
    results = defaultdict(lambda: defaultdict(dict))
    with (SOURCE / "PR0/pr0_prediction_entropy.csv").open() as fh:
        for r in csv.DictReader(fh):
            p, f, j = r["path"], int(r["forward"]), int(r["pos"])
            results[p][f][j] = dict(top_ids=json.loads(r["top_ids"]), top_probs=json.loads(r["top_probs"]),
                entropy=float(r["entropy"]), margin_probability=float(r["margin_probability"]),
                margin_logit=float(r["margin_logit"]))
    return results


def setup_paths():
    fixed = read(SOURCE / "PR1/states.json.gz")
    frozen = read(HERE / "threshold_plan.json")
    source_ids = {x["image_id"] for x in frozen["panel"]}
    assert len(fixed) == 40 and len(source_ids) == 8
    result = {key: {**value, "policy": "fixed"} for key,value in fixed.items()}
    failures = []
    for file in sorted((HERE / "gpu_evidence").rglob("*.json.gz")):
        threshold = read(file)
        p = threshold["path"]
        assert p not in result and threshold["status"] == "COMPLETE"
        assert threshold["f1"]["pass"] and threshold["image_id"] in source_ids
        assert threshold["tau"] == TAU and threshold["L"] == threshold["B"]
        assert threshold["nfe"] == len(threshold["trace"]) <= threshold["L"]
        result[p] = {**threshold, "policy": "threshold"}
    for file in sorted((HERE / "gpu_evidence").rglob("*.failed.json")):
        failures.append({k:v for k,v in read(file).items() if k != "trace"})
    return frozen,result,failures


def update_history(step_candidates, history, before, after, positions, obs, f, frame_meta, detector):
    for idx in positions:
        if before[idx] != MASK or after[idx] == MASK:
            continue
        assert idx not in history
        pred = obs[idx]
        history[idx] = dict(forward=f, token=after[idx], p=frame_meta["committed_conf"][idx],
             entropy=pred["entropy"], margin_logit=pred["margin_logit"], margin_probability=pred["margin_probability"],
             mask_fraction=frame_meta["mask_fraction"], fallback=frame_meta["fallback"],
             actual_write_count=frame_meta["actual_write_count"], historical_virtual_events=sorted(step_candidates.get(idx, [])),
             eligible_content=after[idx] not in detector.special)


def has_overlap(key, coords, repeats_by_position, first_real, start):
    visited = set()
    for j in coords:
        available = {k for k in repeats_by_position[key[0], j] if k != key and first_real[k] >= start}
        if visited & available:
            return True
        visited.update(available)
    return False


def analyze_path(path, item, detector, old_pred, writers, matrices):
    length, nfe = item["L"], item["nfe"]
    meta = dict(path=path, image_id=item["image_id"], L=length, S=item["S"], policy=item["policy"], tau=item.get("tau"), nfe=nfe)
    is_threshold = item["policy"] == "threshold"
    events, hist, snapshots = {}, {}, {}
    final_ids = tuple(item["ids"])
    final_end = len(final_ids)
    out_final, final_invalid, _, final_words = detector.run(final_ids)
    all_candidate_frames = Counter()
    status_counts = Counter()
    legal_inputs = Counter()
    eot_first = None
    changes_per_forward = []
    actual_events = {}
    last_ids = tuple([MASK] * length)
    total_before_eot = 0

    for f,frame in enumerate(item["trace"],1):
        before = tuple(frame["before"])
        assert frame["forward"] == f and before == last_ids and len(before) == length
        masked = {i for i,x in enumerate(before) if x == MASK}
        predictions = dict(frame["native_candidates"])
        assert set(predictions) == masked
        virtual = tuple(predictions.get(j,x) for j,x in enumerate(before))
        positions = frame["positions"]
        planned = list(before)
        for j,z in zip(positions,frame["proposed"]):
            planned[j] = z
        planned = tuple(planned)
        after = tuple(frame["after"])
        assert after == planned
        last_ids = after
        decisions = {j:p for j,p in zip(positions,frame["native_committed_confidence"])}
        writes = [j for j in positions if j in masked and after[j] != MASK]
        end = before.index(EOT) if EOT in before else length
        after_end = after.index(EOT) if EOT in after else length
        if after_end != length and eot_first is None:
            eot_first = (f,after_end)
        committed = [j for j in writes if j < end or (after[j] == EOT and j == end)]
        total_before_eot += len(committed)
        changes_per_forward.append(len(writes))
        if is_threshold:
            assert virtual == tuple(frame["virtual"]) and planned == tuple(frame["planned"])
            obs = {v["pos"]:v for v in frame["predictions"]}
            eligible = [i for i in masked if i < end]
            enough = sorted(i for i in eligible if obs[i]["p_max"] >= TAU)
            assert len(enough) == frame["threshold_qualified"] and len(eligible) == frame["eligible_mask_count"]
            if enough:
                assert not frame["fallback"] and positions == enough
            else:
                assert frame["fallback"] and len(positions) == 1 and positions[0] in eligible
                assert abs(obs[positions[0]]["p_max"] - max(obs[i]["p_max"] for i in eligible)) < 1e-10
            assert all(abs(obs[i]["p_max"]-decisions[i]) < 1e-10 for i in positions)
        else:
            obs = old_pred[f]
        real_events, bad_real, trusted, _ = detector.run(before[:end])
        virtual_events, bad_virtual, _, virtual_words = detector.run(virtual)
        planned_events, bad_planned, _, _ = detector.run(planned[:after_end])
        legal_inputs["all_frames"] += 1
        legal_inputs["any_aligned_virtual_words"] += virtual_words > 0
        legal_inputs["fully_aligned_virtual"] += virtual_words > 0 and not bad_virtual
        snapshots[f] = (planned_events.keys(), bad_planned)
        actual_events.update(planned_events)
        risks = defaultdict(list)
        frame_meta = dict(mask_fraction=len(masked)/length, fallback=frame.get("fallback"),
                          actual_write_count=len(writes), committed_conf=decisions)
        for key,units in virtual_events.items():
            kind, _, left, right = key
            signature = key_id(key)
            category, selected, ref, why = assessment(key, units, before, real_events, trusted)
            all_candidate_frames[kind] += 1
            status_counts[category] += 1
            e = events.setdefault(key, dict(**meta, kind=kind, words=list(key[1]), first=list(left), second=list(right),
                    event_id=signature, T_virtual=f, T_partial=None, first_category=category, first_reason=why,
                    virtual_occurrences=0, active_virtual_occurrences=0, unresolved_mask_predictions=0))
            e["virtual_occurrences"] += 1
            if category != "C" and why != "OUTSIDE_COMMITTED_EOT":
                e["active_virtual_occurrences"] += 1
                if "first_active" not in e:
                    e["first_active"] = f
                coords = left + right
                observed = [i for i in coords if i in masked]
                e["unresolved_mask_predictions"] += len(observed)
                for j in observed:
                    if j in positions:
                        risks[j].append(signature)
                if observed and len(observed) != len(coords) and e["T_partial"] is None:
                    e["T_partial"] = f
                if category == "B" and "first_B" not in e:
                    # First legal observations, without any future evidence.
                    assert all(j in hist for j in selected)
                    e.update(first_B=f, reference_positions=list(ref), K=len(selected), remask_positions=list(selected),
                         age=[f-hist[j]["forward"] for j in selected], historical_p=[hist[j]["p"] for j in selected],
                         historical_entropy=[hist[j]["entropy"] for j in selected],
                         was_virtual_risk_when_written=[bool(hist[j]["historical_virtual_events"]) for j in selected],
                         historical_same_signature=[signature in hist[j]["historical_virtual_events"] for j in selected],
                         pending=observed, pending_selected_now=sorted(set(observed)&set(writes)),
                         visible_eot=None if end == length else end,
                         missing_before_current_eot=sum(i < end for i in masked), remaining_precommitted_tokens=len(selected))
        update_history(risks,hist,before,after,writes,obs,f,frame_meta,detector)
        writers["timeline"].write(json.dumps(dict(**meta, forward=f, real=before, virtual=virtual,
             planned=planned, actual_after=after, planned_positions=positions, actual_writes=writes,
             real_event_ids=sorted(key_id(k) for k in real_events), virtual_event_ids=sorted(key_id(k) for k in virtual_events),
             planned_event_ids=sorted(key_id(k) for k in planned_events), invalid_real_runs=bad_real,
             invalid_virtual_runs=bad_virtual, invalid_planned_runs=bad_planned,
             virtual_lexically_covered_words=virtual_words, preexisting_eot=None if end == length else end),
             ensure_ascii=False,separators=(",",":"))+"\n")
        if is_threshold:
            for j,p in obs.items():
                matrices["trace"].append(dict(**meta, forward=f, position=j, top1=p["native_top1"],
                    top5_ids=p["top_ids"], top5_probs=p["top_probs"], entropy=p["entropy"],
                    margin_logit=p["margin_logit"], p_max=p["p_max"], eligible=j<end,
                    actual_commit=j in writes, actual_writes=len(writes), eligible_mask_count=frame["eligible_mask_count"],
                    qualified=frame["threshold_qualified"], fallback_round=frame["fallback"], mask_fraction=frame["mask_fraction"]))

    assert len(item["trace"]) == nfe and tuple(item["raw_ids"]) == last_ids
    assert last_ids[:final_end] == final_ids and MASK not in final_ids
    first_real = {}
    last_bad = [-1] * length
    for f,(step,bad) in snapshots.items():
        for key in step:
            first_real.setdefault(key, f)
        for lo,hi in bad:
            last_bad[lo:hi] = [f] * (hi-lo)
    for j,h in hist.items():
        matrices["historical"].append(dict(**meta, position=j, within_final_output=j<final_end,
            confidence_bin=prob_bin(h["p"]), **h))
    repeats_by_position = defaultdict(set)
    for key, t in first_real.items():
        for j in key[2]+key[3]:
            repeats_by_position[key[0], j].add(key)
    for key, virtual_entry in events.items():
        start = virtual_entry.get("first_active")
        f = first_real.get(key)
        real_after_warning = start is not None and f is not None and f >= start
        formed = f is not None
        lead = f-start if real_after_warning else None
        exposed_coords = set(key[2] + key[3])
        obscured = any(any(lo <= j < hi for j in exposed_coords) for lo,hi in final_invalid)
        if start is not None and not formed:
            obscured |= max(last_bad[j] for j in exposed_coords) >= start
        if start is None:
            category = "ALREADY_FORMED_OR_OUTSIDE_COMMITTED_EOT"
        elif lead is not None:
            category = "SAME_ROUND" if lead == 0 else "NEXT_1_4" if lead <= 4 else "LATER_THAN_4"
        elif formed:
            category = "ALREADY_FORMED"
        elif obscured:
            category = "UNVERIFIED_TOKEN_ALIGNMENT"
        elif max(exposed_coords) >= final_end:
            category = "OUTSIDE_FINAL_EOT"
        elif has_overlap(key, exposed_coords, repeats_by_position, first_real, start):
            category = "OTHER_OVERLAPPING_REPEAT"
        else:
            category = "DISAPPEARED"
        # Native commits are monotone, but parser boundaries can expose or obscure an event over time.
        rec = dict(virtual_entry, T_planned=f, T_real=f, T_final=key in out_final, category=category, lead=lead,
                   final_eot=final_end if final_end < length else None, ambiguous_observation=obscured,
                   known_outcome=category not in ("UNVERIFIED_TOKEN_ALIGNMENT","ALREADY_FORMED_OR_OUTSIDE_COMMITTED_EOT","ALREADY_FORMED"))
        matrices["events"].append(rec)
        if "first_B" in rec:
            fb = rec["first_B"]
            b_lead = f-fb if f is not None and f >= fb else None
            later_capacity = None
            quota_deficit = None
            if not is_threshold:
                later_capacity = (nfe-fb+1)*(length//item["S"])
                # Retrospective physical write budget, bounded by the last
                # observed native Forward. Potential EOT does not increase it.
                active = rec["missing_before_current_eot"]
                if rec["visible_eot"] is not None:
                    quota_deficit = max(0, active+rec["K"]-later_capacity)
            matrices["opportunities"].append(dict(**rec, B_lead=b_lead,
               B_in_1_to_4=b_lead is not None and 1<=b_lead<=4, B_remaining_observed_forwards=nfe-fb,
               upper_bound_fixed_writes_using_observed_nfe=later_capacity,
               post_b_extra_write_lower_bound=rec["K"],
               fixed_quota_deficit_when_eot_already_known=quota_deficit,
               threshold_fixed_nfe_feasibility="UNVERIFIED_DYNAMIC_NFE" if is_threshold else "ARITHMETIC_ONLY",
               actionable="UNVERIFIED_NO_INTERVENTION"))
    for key,units in (actual_events | out_final).items():
        kind, term, left, right = key
        if kind not in KINDS:
            continue
        both = left+right
        common = [hist[j] for j in both]
        related = events.get(key)
        for side,words in zip(("first","second"),units):
            for word_id,(word,coords) in enumerate(words):
                group = [hist[j] for j in coords]
                for j,h in zip(coords,group):
                    matrices["confidence"].append(dict(**meta, kind=kind, key=key_id(key), signature=term,
                        present_final=key in out_final, component_level="TOKEN", side=side, word=word, word_index=word_id, position=j,
                        commit_forward=h["forward"], p=h["p"], min_component_p=h["p"], entropy=h["entropy"],
                        margin=h["margin_logit"], mask_fraction=h["mask_fraction"], actual_writes=h["actual_write_count"],
                        p_bin=prob_bin(h["p"]), is_ge_tau=h["p"]>=TAU, fallback=h["fallback"],
                        same_repeat_component_round=sum(z["forward"]==h["forward"] for z in common) > 1,
                        current_same_virtual_at_commit=key_id(key) in h["historical_virtual_events"],
                        first_virtual=related["T_virtual"] if related else None))
                prob = min(h["p"] for h in group)
                matrices["confidence"].append(dict(**meta, kind=kind, key=key_id(key), signature=term,
                    present_final=key in out_final, component_level="COMPLETE_WORD", side=side, word=word, word_index=word_id, position=coords,
                    commit_forward=max(h["forward"] for h in group), p=mean(h["p"] for h in group),
                    min_component_p=prob, entropy=mean(h["entropy"] for h in group), margin=mean(h["margin_logit"] for h in group),
                    p_bin=prob_bin(prob), is_ge_tau=prob>=TAU,
                    fallback=any(h["fallback"] for h in group) if is_threshold else None,
                    same_repeat_component_round=len({h["forward"] for h in group})==1 and
                       sum(h["forward"]==group[0]["forward"] for h in common)>len(group),
                    current_same_virtual_at_commit=any(key_id(key) in h["historical_virtual_events"] for h in group),
                    first_virtual=related["T_virtual"] if related else None))
        for side,coords,words in zip(("first","second"),(left,right),units):
            nonwords = sorted(set(coords) - set(flat(words)))
            for j in nonwords:
                h=hist[j]
                matrices["confidence"].append(dict(**meta, kind=kind, key=key_id(key), signature=term,
                    present_final=key in out_final, component_level="TOKEN", side=side, word=None, word_index=None, position=j,
                    commit_forward=h["forward"], p=h["p"], min_component_p=h["p"], entropy=h["entropy"],
                    margin=h["margin_logit"], mask_fraction=h["mask_fraction"], actual_writes=h["actual_write_count"],
                    p_bin=prob_bin(h["p"]), is_ge_tau=h["p"]>=TAU, fallback=h["fallback"],
                    same_repeat_component_round=sum(z["forward"]==h["forward"] for z in common)>1,
                    current_same_virtual_at_commit=key_id(key) in h["historical_virtual_events"],
                    first_virtual=related["T_virtual"] if related else None))
        matrices["event_summary"].append(dict(**meta, kind=kind, key=key_id(key), all_components_high=all(h["p"]>=TAU for h in common),
            any_fallback=any(h["fallback"] for h in common) if is_threshold else None,
            same_forward=len({h["forward"] for h in common})==1,
            formation=first_real.get(key), retained_final=key in out_final, coordinates=both))
    row = {**meta, "visual_coverage_frames":legal_inputs, "final_invalid_runs":len(final_invalid),
           "final_word_count":final_words, "length":final_end, "eot_first_commit":eot_first,
           "routines_missing_final_label":bool(final_invalid), "first_actual_repeat": {
               kind:min((t for k,t in first_real.items() if k[0]==kind),default=None) for kind in KINDS},
           "submit_mean":mean(changes_per_forward), "submit_median":median(changes_per_forward),
           "submit_max":max(changes_per_forward),"submit_distribution":Counter(changes_per_forward),
           "all_raw_writes":sum(changes_per_forward),"positions_written_before_seen_eot":total_before_eot,
           "fallback_rounds":sum(f.get("fallback",False) for f in item["trace"]) if is_threshold else None,
           "actual_p_below_0_90":sum(h["p"]<TAU and j<final_end for j,h in hist.items()),
           "text":item["text"], "timing_seconds":item.get("total_path_seconds"),
           "peak_reserved_mib":item.get("peak_reserved_mib"), "threshold_f1_pass":item.get("f1",{}).get("pass")}
    for kind in KINDS:
        kk = [k for k in out_final if k[0]==kind]
        repeated_units = {unit for k in kk for side in out_final[k] for unit in side}
        row[kind+"_positive"] = True if kk else MISSING if final_invalid else False
        row[kind+"_events"] = len(kk)
        row[kind+"_word_coverage"] = len(repeated_units)/final_words if final_words else None
    matrices["paths"].append(row)
    if is_threshold:
        matrices["gen"].append(dict(**row, ids=item["ids"], raw_ids=item["raw_ids"],
            host=item["host"], gpu=item["gpu"], model_runtime=item["model_runtime"],
            outside_eot_masks=item["outside_effective_end_masks"], f1=item["f1"]))


def conversion(records, paths):
    by = defaultdict(list)
    for r in records:
        if r.get("first_active") is not None:
            by[(r["policy"],r["L"],r["S"],r["kind"])].append(r)
    groups=[]
    for (policy,l,s,kind), a in sorted(by.items(),key=str):
        conditions=[r for r in paths if (r["policy"],r["L"],r["S"])==(policy,l,s)]
        categories=Counter(r["category"] for r in a)
        known=sum(r["known_outcome"] for r in a)
        confirms={r["image_id"] for r in a if r["known_outcome"]}
        hits=[r for r in a if r["category"] in ("SAME_ROUND","NEXT_1_4")]
        early=[r for r in hits if r["category"]=="NEXT_1_4"]
        groups.append(dict(policy=policy,L=l,S=s,kind=kind,images=len(conditions),
            candidates=len(a), confirmed_outcome_events=known, confirmed_outcome_images=len(confirms),
            confirmed_negative_events=categories["DISAPPEARED"]+categories["OTHER_OVERLAPPING_REPEAT"]+categories["OUTSIDE_FINAL_EOT"],
            candidates_images=len({r["image_id"] for r in a}), confirmed_same_round=categories["SAME_ROUND"],
            confirmed_next_1_4=categories["NEXT_1_4"], confirmed_later=categories["LATER_THAN_4"],
            natural_disappearance=categories["DISAPPEARED"], other_repeat=categories["OTHER_OVERLAPPING_REPEAT"],
            outside_final_eot=categories["OUTSIDE_FINAL_EOT"], unverified=categories["UNVERIFIED_TOKEN_ALIGNMENT"],
            retention_events=sum(r["T_final"] for r in a),early_image_count=len({r["image_id"] for r in early}),
            conversion_0_4=len(hits)/known if known else None, natural_disappearance_fraction=categories["DISAPPEARED"]/known if known else None,
            retention_fraction_known=sum(r["T_final"] for r in a if r["known_outcome"])/known if known else None,
            positive_lead_median=median(r["lead"] for r in early) if early else None,
            B_candidate_images=len({r["image_id"] for r in a if r.get("first_B") is not None}),
            virtual_frames=sum(r["visual_coverage_frames"]["all_frames"] for r in conditions),
            virtual_full_aligned_frames=sum(r["visual_coverage_frames"].get("fully_aligned_virtual",0) for r in conditions)))
    return groups


def main():
    frozen, paths, failures = setup_paths()
    model = Path(os.environ.get("PR2_TOKENIZER", SOURCE.parents[1] / "server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json"))
    detector=Detector(model, frozen["tokenizer_sha256"])
    old_pred=native_predictions()
    matrices=defaultdict(list)
    tmp = HERE / "timeline.tmp"
    with tmp.open("w") as timeline:
        for path,item in paths.items():
            analyze_path(path,item,detector,old_pred.get(path),{"timeline":timeline},matrices)
    tmp.replace(HERE / "pr2_virtual_sequence_timeline.jsonl")
    outputs = {"events":"pr2_virtual_repetition_events.csv","gen":"pr2_threshold_generation_results.csv",
        "trace":"pr2_threshold_commitment_trace.csv","paths":"pr2_fixed_threshold_comparison.csv",
        "confidence":"pr2_high_confidence_repetition.csv","historical":"pr2_historical_commitment_risk.csv",
        "opportunities":"pr2_actionable_remask_opportunities.csv","event_summary":"pr2_final_event_summary.csv"}
    for key,name in outputs.items():
        table(name, matrices[key])
    table("pr2_repetition_conversion.csv", conversion(matrices["events"],matrices["paths"]))
    summary=dict(paths=len(paths), fixed=sum(r["policy"]=="fixed" for r in paths.values()),
        threshold=sum(r["policy"]=="threshold" for r in paths.values()), failures=failures,
        count_by_kind=Counter(r["kind"] for r in matrices["events"]),
        cpu_model_forwards=0)
    (HERE / "analysis_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    print(summary)


if __name__=="__main__":
    main()
