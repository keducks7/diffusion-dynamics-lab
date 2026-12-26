"""Aggregate verified native read-outs. Image-level support is tracked per metric."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
from freeze import native, table, read_archive

CORE = ("visual_mass","text_mass","reference_mass","reference_mass_per_key","visual_cond_entropy",
        "local_mass","local_overlap_ref","local_js_previous","hidden_cos_ref","hidden_cos_previous")
PHASES = ("reference_write","first_writable_physical","virtual_first","online_first",
          "online_second_consecutive","first_writable_online","first_write","complete",
          "last_lexical_hit","first_absent_after_last")
EXAMPLES = {1779,65982,261757,374505,283168,240481}


def nanmean(a,axis):
    valid=np.isfinite(a)
    count=valid.sum(axis=axis)
    return np.divide(np.where(valid,a,0).sum(axis=axis),count,
                     out=np.full(count.shape,np.nan,np.float32),where=count>0)


def csv_write(name, rows):
    if not rows:
        return
    path=HERE/name
    op=gzip.open if path.suffix==".gz" else open
    tmp=path.with_name("."+path.name)
    with op(tmp,"wt",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k:("MISSING" if (v is None or isinstance(v,(float,np.floating)) and not np.isfinite(v))
                            else v) for k,v in r.items()})
    tmp.replace(path)


def image_mean(group):
    """One mean per image after one average per event."""
    return {image:nanmean(np.stack([nanmean(np.stack(xs),0) for xs in events.values()]),0)
            for image,events in group.items()}


def packaged(x,hidden):
    hidden=np.broadcast_to(hidden[:,None,:],(*x.shape[:2],hidden.shape[-1]))
    return np.concatenate((x,hidden),axis=-1)


def layer_records(groups,names,key_fields):
    for key, group in sorted(groups.items()):
        imgs=image_mean(group)
        image_values=np.stack(list(imgs.values()))
        amounts=np.isfinite(image_values).sum(axis=0)
        macro=nanmean(image_values,0)
        for l in range(macro.shape[0]):
            for h in range(macro.shape[1]):
                for k,signal in enumerate(names):
                    yield dict(zip(key_fields,key,strict=True),layer=l,head=h,signal=signal,
                               mean=macro[l,h,k],images=int(amounts[l,h,k]),total_images=len(imgs))

def paired_images(contrasts,names):
    rows, aggregate=[],[]
    rng=np.random.default_rng(3402)
    for comparison, group in sorted(contrasts.items()):
        per_image=[]
        for image,val in image_mean(group).items():
            delta=nanmean(nanmean(val,0),0)
            per_image.append(delta)
            rows.append(dict(comparison=comparison,image=image,events=len(group[image]),
                             **dict(zip(names,delta,strict=True))))
        matrix=np.stack(per_image)
        for k,signal in enumerate(names):
            x=matrix[:,k]
            x=x[np.isfinite(x)]
            if not len(x):
                continue
            interval=(None,None)
            if len(x)>=2:
                resampled=x[rng.integers(0,len(x),size=(2000,len(x)))].mean(axis=1)
                interval=np.quantile(resampled,[.025,.975])
            aggregate.append(dict(comparison=comparison,metric=signal,images=len(x),
                                  positive=int((x>0).sum()),negative=int((x<0).sum()),mean=float(x.mean()),
                                  lo=interval[0],hi=interval[1]))
    return rows,aggregate


def main():
    evidence=HERE/"evidence/observed"
    files=sorted(evidence.glob("*.npz"))
    archives={r["image_id"]:r for r in table(REPORTS/"EXP34-A/archive_validation.csv") if r["panel"]=="COCO500"}
    panel={r["image_id"]:r for r in json.loads((HERE/"panel.json").read_text())}
    event={r["event"]:r for r in table(HERE/"event_stage_audit.csv")}
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(r["image_id"]):r for r in json.load(f)}
    stages=defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    contrasts=defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    within=defaultdict(lambda: defaultdict(list))
    history, cost, case_maps, controls, paired_diagnostics=[],[],[],[],[]
    names=None
    accepted=set()
    failed=[]
    for file in files:
        image=int(file.stem)
        rec=file.with_suffix(".json")
        if not rec.exists():
            continue
        raw=json.loads(rec.read_text())
        frozen=panel[image]
        assert raw["source_sha"]==frozen["archive_sha"]
        assert raw["physical_nfe"]==len(frozen["states"])
        assert [(c["step"],c["physical_forward"]) for c in raw["checks"]]==[(r["step"],1) for r in frozen["states"]]
        assert max(c["error"] for c in raw["checks"])<=1e-5
        accepted.add(image)
        cost.append(dict(image=image,physical_nfe=raw["physical_nfe"],readout_seconds=raw["gpu_seconds"],
                         peak_reserved_mib=raw["peak_reserved_mib"],vision_keys=raw["vision_keys"],
                         max_probability_error=max(c["error"] for c in raw["checks"])))
        traj=read_archive(archives[str(image)],legacy)
        frames=list(native.read_frames(traj))
        with np.load(file) as a:
            meta=json.loads(str(a["meta"]))
            x,h=a["metrics"],a["hidden"]
            names=list(a["names"])+list(a["hidden_names"])+["visual_text_ratio"]
            all_tasks=defaultdict(dict)
            for n,(m,data,hidden) in enumerate(zip(meta,x,h,strict=True)):
                val=packaged(data,hidden)
                ratio=np.divide(data[...,0],data[...,1],out=np.full(data.shape[:2],np.nan,dtype=np.float32),
                                where=data[...,1]>1e-8)
                val=np.concatenate((val,ratio[...,None]),axis=-1)
                name,role,t=m["id"],m["role"],m["step"]
                q=m["q"]
                frame=frames[t-1]
                probs=[frame.probability[j] for j in q if j in frame.probability]
                p=float(np.mean(probs)) if probs else None
                all_tasks[name,role][t]=(m,val,p)
                for phase in m["stages"]:
                    stages[role,phase][image][name].append(val)
                flat=nanmean(nanmean(val,0),0)
                history.append(dict(image=image,event=name,role=role,step=t,offset=m.get("offset"),
                    stages="|".join(m["stages"]),ops=n,writable=sum(j in frame.eligible for j in q),
                    p_top1=p,positions=len(q),online=m.get("online"),**dict(zip(names,flat,strict=True))))
            for (name,role), ts in all_tasks.items():
                if role!="target":
                    continue
                e=event[name]
                onset,first=int(e["online_first"]),int(e["first_write"])
                if onset>=first or onset not in ts or first not in ts:
                    continue
                m1,val1,p1=ts[onset]
                m2,val2,p2=ts[first]
                assert m1["q"]==m2["q"]  # State before first write uses the same target MASK set.
                contrasts["early_virtual_to_first_write"][image][name].append(val2-val1)
                edge=int(e["first_writable_online"]) if e["first_writable_online"] else None
                if edge is not None and onset<=edge<first and edge in ts:
                    mw,vw,pw=ts[edge]
                    assert mw["q"]==m2["q"]
                    contrasts["writable_virtual_to_first_write"][image][name].append(val2-vw)
                paired_diagnostics.append(dict(image=image,event=name,onset=onset,first_write=first,
                                               p_delta=p2-p1,query_count=len(m1["q"])))
                for t,(meta2,vec2,p_now) in sorted(ts.items()):
                    prev=ts.get(t-1)
                    if t>=first or not prev or not meta2.get("online") or not prev[0].get("online"):
                        continue
                    assert meta2["q"]==prev[0]["q"]
                    within[image]["changes"].append((p_now-prev[2],vec2-prev[1]))
                ts_control=all_tasks.get((name,"matched_control"),{})
                for t in (onset,first):
                    if t not in ts_control:
                        continue
                    ctl,ctl_value,_=ts_control[t]
                    own,own_value,_=ts[t]
                    coverage=len(ctl["matches"])/len(own["q"])
                    confidence_gap=float(np.mean([item[2] for item in ctl["matches"]]))
                    controls.append(dict(image=image,event=name,step=t,coverage=coverage,
                        mean_p_gap=confidence_gap,reviewed=sum(m[3]=="AUDITED_SUPPORTED" for m in ctl["matches"])))
                    if coverage==1:
                        key="same_frame_repeat_minus_control_at_"+("virtual" if t==onset else "first_write")
                        contrasts[key][image][name].append(own_value-ctl_value)
            if image in EXAMPLES:
                for row, mat in zip(json.loads(str(a["map_meta"])),a["maps"],strict=True):
                    case_maps.append(dict(image=image,**row,maps={str(l):mat[l].tolist() for l in (8,16,24,31)}))
    for p in evidence.glob("*.blocked.json"):
        failed.append(json.loads(p.read_text()))
    if names:
        csv_write("observed_trajectory.csv",history)
        csv_write("observed_cost.csv",cost)
        csv_write("matched_control_support.csv",controls)
        csv_write("paired_support.csv",paired_diagnostics)
        csv_write("attention_stage_heads.csv",list(layer_records(stages,names,("role","stage"))))
        csv_write("paired_stage_heads.csv",list(layer_records({(k,):v for k,v in contrasts.items()},names,("comparison",))))
        image_rows, intervals=paired_images(contrasts,names)
        csv_write("paired_image_effects.csv",image_rows)
        csv_write("paired_stage_intervals.csv",intervals)
        corr, head_corr=[],[]
        for image,d in within.items():
            vals=d["changes"]
            dp=np.array([v[0] for v in vals])
            other=np.stack([v[1] for v in vals])
            for l in range(other.shape[1]):
                for j,metric in enumerate(names):
                    series=nanmean(other[:,l,:,j],1)
                    keep=np.isfinite(series)
                    x,y=dp[keep],series[keep]
                    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
                        continue
                    corr.append(dict(image=image,layer=l,metric=metric,steps=len(x),corr=np.corrcoef(x,y)[0,1]))
            for metric in ("visual_mass","text_mass","reference_mass"):
                y=other[...,names.index(metric)]
                keep=np.isfinite(y)
                ns=keep.sum(axis=0)
                x=np.broadcast_to(dp[:,None,None],y.shape)
                x=np.where(keep,x,np.nan)
                xc=x-nanmean(x,0)
                yc=y-nanmean(y,0)
                denom=np.sqrt(np.nansum(xc*xc,axis=0)*np.nansum(yc*yc,axis=0))
                r=np.divide(np.nansum(xc*yc,axis=0),denom,out=np.full(denom.shape,np.nan),where=(ns>=3)&(denom>0))
                for layer,head in np.argwhere(np.isfinite(r)):
                    head_corr.append(dict(image=image,layer=layer,head=head,metric=metric,steps=ns[layer,head],corr=r[layer,head]))
        csv_write("within_image_confidence_association.csv",corr)
        csv_write("within_image_head_association.csv.gz",head_corr)
        (HERE/"visual_case_maps.json").write_text(json.dumps(case_maps,separators=(",",":"))+"\n")
    counts=dict(planned_images=len(panel),planned_states=sum(len(r["states"]) for r in panel.values()),
        accepted_images=len(accepted),accepted_states=sum(c["physical_nfe"] for c in cost),
        accepted_r3_images=len({int(e["image"]) for e in event.values()}&accepted),
        accepted_r3_events=sum(int(e["image"]) in accepted for e in event.values()),
        accepted_prewritable_events=sum(e["writable_first_before_first"]=="True" and int(e["image"]) in accepted for e in event.values()),
        accepted_previsible_events=sum(e["online_before_first"]=="True" and int(e["image"]) in accepted for e in event.values()),
        cumulative_measured_readout_s=sum(c["readout_seconds"] for c in cost),
        peak_reserved_mib=max((c["peak_reserved_mib"] for c in cost),default=None),blocked=failed)
    (HERE/"observed_coverage.json").write_text(json.dumps(counts,indent=2)+"\n")
    observed=HERE/"evidence/probe_results/probes.jsonl"
    if observed.exists():
        rows=[]
        for l in observed.read_text().splitlines():
            r=json.loads(l)
            if r["kind"]!="probe":
                continue
            z=r["positions"]
            rows.append(dict(image=r["image_id"],event=r["event"],step=r["step"],arm=r["arm"],n=len(z),
                             p_old=np.mean([a["p_old"] for a in z]),rank=np.mean([a["rank"] for a in z]),
                             js=np.mean([a["js"] for a in z]),entropy=np.mean([a["entropy"] for a in z]),
                             nfe=r["forward"],seconds=r["seconds"],peak_reserved_mib=r["peak_reserved_mib"]))
        csv_write("counterfactual_summary.csv", rows)
    print(counts)

if __name__=="__main__":
    main()
