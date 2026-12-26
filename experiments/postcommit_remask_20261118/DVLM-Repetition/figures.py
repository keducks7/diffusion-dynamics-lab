"""Generate figures from measured tables only; export a missing-data ledger."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from records import read, rows, table


def csv_rows(path):
    if path.is_file():
        with path.open(newline="",encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    return []


def render(group,out,detection=None):
    summary=read(group/"group_summary.json")
    gen=list(rows(group/"generation_results.jsonl"))
    uncertainty=csv_rows(group/"exp3_group_summary.csv")
    visual=csv_rows(group/"exp2_group_summary.csv")
    bins=csv_rows(group/"exp3_confidence_bins.csv")
    status=[]

    def plot(number,title,fn):
        f,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
        made=fn(ax)
        if made:
            ax.set_title(title)
            f.savefig(out/f"{number:02d}.png",dpi=175)
        status.append(dict(figure=number,title=title,status="MEASURED" if made else "MISSING"))
        plt.close(f)

    def rates(ax):
        keys=[]; values=[]
        for k,r in summary["metrics"].items():
            if r["denominator"]:
                keys.append(f"{k}\n{r['positive']}/{r['denominator']}")
                values.append(r["positive"]/r["denominator"])
        if keys:
            ax.bar(keys,values)
            ax.set_ylim(0,1)
            ax.set_ylabel("Observed image rate")
        return keys
    plot(1,"Repetition rates within this configuration",rates)

    def scatter(ax,k,y,x_label,y_label):
        points=[(r[k],r[y]) for r in gen if r.get(k) is not None and r.get(y) is not None]
        if points:
            ax.scatter(*zip(*points),alpha=.6)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
        return points
    plot(2,"Observed repetition by actual NFE",
         lambda ax:scatter(ax,"actual_nfe","content_r1r2_coverage","Actual NFE","R1/R2 word coverage"))

    def facts(ax):
        vals=[r["unique_supported"] for r in gen if r.get("unique_supported") is not None]
        if vals:
            ax.hist(vals,bins=min(15,len(set(vals))),color="#286184")
            ax.set_xlabel("Unique supported facts")
            ax.set_ylabel("Reviewed images")
        return vals
    plot(3,"Unique visual facts in this configuration",facts)

    def threshold_fallback(ax):
        modes={}
        for row in bins:
            mode=row["commit_mode"]
            if mode not in {"FALLBACK","PASSED"}:continue
            state=modes.setdefault(mode,[0,0,0,0,0])
            for i,k in enumerate(("tokens","R1","R2","R3","SEMANTIC")):state[i]+=int(row[k])
        if modes:
            for i,(mode,vals) in enumerate(sorted(modes.items())):
                ax.bar([x+i*.37 for x in range(4)],[v/vals[0] for v in vals[1:]],label=f"{mode} n={vals[0]}",width=.36)
            ax.set_xticks(range(4),["R1","R2","R3","Semantic"])
            ax.legend()
        return modes
    plot(4,"Threshold passed and fallback commits",threshold_fallback)

    def temporal(ax,name,items):
        grouped=defaultdict(lambda:defaultdict(list))
        for row in items:
            if row[name] and row["state"] in ("PRE_MASK","COMMIT") and row["anchor"]=="EARLIEST_ALIGNED_REAL":
                grouped[row["group"]][int(row["delta"])].append(float(row[name]))
        for grp,m in sorted(grouped.items()):
            x=sorted(m)
            ax.plot(x,[sum(m[p])/len(m[p]) for p in x],marker="o",label=grp)
        if grouped:
            ax.set_xlabel("Forward relative to real formation")
            ax.legend()
        return grouped
    plot(5,"Visual entropy around repeat formation",lambda a:temporal(a,"visual_entropy",visual))
    plot(6,"Visual mass around repeat formation",lambda a:temporal(a,"mass",visual))

    def heatmap(ax):
        lookup=defaultdict(list)
        for row in visual:
            if row["visual_entropy"] and row["anchor"]=="EARLIEST_ALIGNED_REAL" and row["state"]=="PRE_MASK":
                lookup[int(row["layer"]),int(row["delta"])].append(float(row["visual_entropy"]))
        if lookup:
            layers=sorted({l for l,_ in lookup});steps=sorted({d for _,d in lookup})
            z=[[sum(lookup[l,d])/len(lookup[l,d]) if lookup[l,d] else math.nan for d in steps] for l in layers]
            h=ax.imshow(z,aspect="auto",vmin=0,vmax=1)
            ax.set_yticks(range(len(layers)),layers)
            ax.set_xticks(range(len(steps)),steps)
            ax.set_xlabel("Forward relative to target formation")
            ax.set_ylabel("Layer (zero-based)")
            ax.figure.colorbar(h,ax=ax)
        return lookup
    plot(7,"Layer × relative step visual entropy (pre-commit)",heatmap)

    def entropy_distribution(ax):
        hist=defaultdict(list)
        seen=set()
        for row in rows(group/"uncertainty_rows.jsonl"):
            identity=(row["path"],row["group"],row["forward"],row["query"])
            if identity not in seen and row["query_state"]=="COMMIT" and row["entropy"] is not None:
                hist[row["group"]].append(row["entropy"])
                seen.add(identity)
        for name,vals in sorted(hist.items()):
            ax.hist(vals,bins=15,density=True,alpha=.3,label=name)
        if hist:ax.legend()
        return hist
    plot(8,"Commit-time full-vocabulary entropy",entropy_distribution)

    def span(ax):
        vals=[r["min_confidence"] for r in rows(group/"event_details.jsonl") if r["min_confidence"] is not None
              and r["expected_target_positions"]==r["observed_target_confidence"] and r["group"] not in ("G1","G6")]
        if vals:
            ax.hist(vals,bins=20)
            ax.set_xlabel("Minimum confidence across aligned target span")
        return vals
    plot(9,"Repeat span confidence distribution",span)

    def joint(ax):
        paired=[]
        for row in rows(group/"detection_input.jsonl"):
            if row["task"]!="B":continue
            a=row["features"].get("entropy");b=row["features"].get("visual_entropy")
            if a is not None and b is not None:paired.append((a,b))
        if paired:
            ax.hexbin(*zip(*paired),gridsize=30,mincnt=1)
            ax.set_xlabel("Token entropy")
            ax.set_ylabel("Visual entropy")
        return paired
    plot(10,"Token × visual entropy for observed risks",joint)

    def stability(ax):
        v=[r for r in uncertainty if r["group"] in ("G6","G7") and r["anchor"]=="FIRST_CANDIDATE"]
        return temporal_candidate(ax,v)
    plot(11,"Prediction stability for disappearing vs persistent risks",stability)

    def pr(ax):
        if detection is None:return False
        p=defaultdict(list)
        for r in csv_rows(detection/"pr_curves.csv"):
            if r["task"]=="B" and int(r["horizon"])==4 and r["metric"] in ("lexical","matched_base","matched_visual"):
                p[r["metric"]].append((float(r["recall"]),float(r["precision"])))
        for n,val in sorted(p.items()):
            ax.plot(*zip(*val),label=n)
        if p:
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()
        return p
    plot(12,"Image-held-out PR curves",pr)
    table(out/"figure_status.csv",status)


def temporal_candidate(ax,items):
    by=defaultdict(lambda:defaultdict(list))
    for r in items:
        if r["state"] in ("PRE_MASK","COMMIT") and r["stable_4"]:
            by[r["group"]][int(r["delta"])].append(float(r["stable_4"]))
    for k,vals in sorted(by.items()):
        x=sorted(vals)
        ax.plot(x,[sum(vals[t])/len(vals[t]) for t in x],marker="o",label=k)
    if by:
        ax.set_xlabel("Forward relative to first candidate")
        ax.legend()
    return by


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("group","out","detection"):p.add_argument("--"+key,type=Path,required=key!="detection")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    render(a.group,a.out,a.detection)
