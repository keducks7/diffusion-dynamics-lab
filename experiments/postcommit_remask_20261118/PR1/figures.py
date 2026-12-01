"""Draw PR1 scientific figures from recorded bins and measured forwards only."""
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE, PR0, KINDS, LAYERS, MISSING, avg, read, rows

OUT=HERE/"pr1_figures"
COLORS=("#2768a4","#ad573e","#518069","#7c5888")


def nr(r,k):
    v=r[k]
    return None if v in ("",MISSING) else float(v)


def save(fig,name):
    fig.savefig(OUT/(name+".svg"),bbox_inches="tight")
    fig.savefig(OUT/(name+".png"),dpi=135,bbox_inches="tight")
    plt.close(fig)


def configure():
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.23,"figure.facecolor":"white","axes.labelsize":10})


def entropy():
    step=list(rows(HERE/"pr1_entropy_step_comparison.csv"))
    mask=list(rows(HERE/"pr1_entropy_mask_ratio_comparison.csv"))
    names={"absolute_forward":"Native forward","progress":"Normalized forward bin","mask_fraction":"Active MASK fraction bin"}
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for i,l in enumerate(("128","256")):
        for j,axis in enumerate(names):
            ax=axes[i,j]
            source=step if axis!="mask_fraction" else mask
            data=[r for r in source if r["axis"]==axis and r["L"]==l and r["population"]=="all_mask"]
            ticks=sorted({r["tick"] for r in data},key=lambda s:float(s.split("–")[0]))
            xs=[int(t) for t in ticks] if axis=="absolute_forward" else list(range(len(ticks)))
            for c,s in enumerate(sorted({r["S"] for r in data},key=int)):
                zs=[r for r in data if r["S"]==s]
                order={r["tick"]:nr(r,"entropy") for r in zs}
                # Dots are observed bins. Mask or progress bins do not represent exact common states.
                ax.plot(xs,[order.get(t,float("nan")) for t in ticks],"o-",label=f"S{s}",color=COLORS[c],lw=1.2)
            ax.set_xticks(xs,ticks,rotation=30 if axis!="absolute_forward" else 0,ha="right")
            ax.set(xlabel=names[axis],ylabel="Predictive entropy (nat)",title=f"L={l}")
            ax.legend()
    save(fig,"entropy_alignments")
    commit=list(rows(HERE/"pr1_entropy_commitment_analysis.csv"))
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout="constrained")
    for i,L in enumerate(("128","256")):
        sets=[r for r in commit if r["L"]==L]
        steps=sorted({r["S"] for r in sets},key=int)
        axes[i,0].boxplot([[float(r["entropy"]) for r in sets if r["S"]==s] for s in steps],tick_labels=[f"S{s}" for s in steps],
                          showfliers=False,patch_artist=True,boxprops={"facecolor":"#c7deec"})
        axes[i,0].set(title=f"L={L} · all actual writes",ylabel="Predictive entropy (nat)")
        data=[r for r in sets if r["full_lexical_coverage"]=="True" and float(r["mask_fraction"])>=.75]
        if data:
            z=[r for r in steps if any(g["S"]==r for g in data)]
            axes[i,1].boxplot([[float(r["entropy"]) for r in data if r["S"]==s] for s in z],tick_labels=[f"S{s}" for s in z],
                          showfliers=False,patch_artist=True,boxprops={"facecolor":"#e8cfbf"})
        axes[i,1].set(title=f"L={L} · MASK ≥75%, mapped outputs",ylabel="Predictive entropy (nat)")
    save(fig,"commit_entropy_distribution")
    bins=(0,.1,.25,.50,.75,.90,1)
    observed=defaultdict(list)
    for r in rows(PR0/"pr0_prediction_entropy.csv"):
        if r["active_before_eot"]!="True":
            continue
        f=float(r["mask_fraction"])
        bucket=next(i for i,(a,b) in enumerate(zip(bins,bins[1:])) if a<=f<b or b==1 and f==1)
        observed[r["L"],r["S"],bucket].append(float(r["entropy"]))
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    for (l,s),ax in zip((("128","16"),("128","64"),("256","32"),("256","64")),axes.flat,strict=True):
        available=[i for i in range(6) if observed[l,s,i]]
        ax.boxplot([observed[l,s,i] for i in available],tick_labels=[f"{bins[i]:.0%}–{bins[i+1]:.0%}" for i in available],
                   showfliers=False,patch_artist=True,boxprops={"facecolor":"#c7deec"})
        ax.tick_params(axis="x",labelrotation=24)
        ax.set(title=f"L={l}, S={s}",ylabel="Predictive entropy (nat)",xlabel="Active MASK fraction")
    save(fig,"mask_entropy_distributions")


def matched():
    p=list(rows(HERE.parent/"PR0"/"pr0_matched_effects.csv"))
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout="constrained",sharey=True)
    for kind,ax in zip(KINDS,axes):
        data=[x for x in p if x["kind"]==kind and x["feature"]=="prediction_entropy"
              and x["time_axis"]=="forwards_to_completion" and x["matching_quality"]=="MATCHED_HEURISTIC"]
        chosen=sorted(data,key=lambda r:-int(r["time_bin"]))
        xs=[-int(r["time_bin"]) for r in chosen]
        ys=[float(r["image_mean_delta"]) for r in chosen]
        ax.plot(xs,ys,"o-",color=COLORS[0])
        for a,b,r in zip(xs,ys,chosen):
            ax.annotate(f"n={r['images']}",(a,b),textcoords="offset points",xytext=(1,6),fontsize=8)
        ax.axhline(0,linestyle=":",color="#3c4858")
        ax.set(title=kind,xlabel="Forward relative to first complete repeat",ylabel="Repeat − matched entropy (nat)")
    save(fig,"matched_entropy_by_type")


def timeline():
    cases=[]
    for line in (HERE/"pr1_event_timelines.jsonl").read_text().splitlines():
        x=json.loads(line)
        cases.append(x)
    panel=read(HERE/"frozen_panel.json")
    pair_lookup={x["case_id"]:{r["side"]:r for r in cases if r["case_id"]==x["case_id"]} for x in panel["cases"]}
    fig,axes=plt.subplots(len(panel["cases"]),2,figsize=(11,2.0*len(panel["cases"])),layout="constrained",squeeze=False)
    for a,axs in zip(panel["cases"],axes):
        for col,side in enumerate(("repeat","normal")):
            ax=axs[col]
            rec=pair_lookup[a["case_id"]].get(side)
            if not rec:
                ax.text(.5,.5,"No legal normal span",ha="center",va="center",transform=ax.transAxes)
                ax.set_axis_off()
                continue
            branch=[u for u in rec["points"] if u["native_q_prediction"]!=MISSING]
            t=[u["forward"] for u in branch]
            h=[u["native_q_prediction"]["entropy"] for u in branch]
            prob=[u["native_q_prediction"]["confidence"] for u in branch]
            flips=[u for u in branch if u["native_q_prediction"]["changed"]]
            ax.plot(t,h,lw=1.2,color=COLORS[0],label="Entropy")
            ax.scatter([u["forward"] for u in flips],[u["native_q_prediction"]["entropy"] for u in flips],s=10,c=COLORS[1],label="Top-1 flip")
            if branch:
                ax.annotate(f"last MASK ID {branch[-1]['native_q_prediction']['prediction']}",(t[-1],h[-1]),
                            textcoords="offset points",xytext=(-7,7),ha="right",fontsize=7)
            ax.axvline(a["form"],linestyle=":",color="black")
            ax.set(title=f"{a['case_id']} · COCO {a['image_id']} · {side}",xlabel="Native forward",ylabel="Entropy (nat)")
            right=ax.twinx()
            right.plot(t,prob,lw=.85,color=COLORS[2],label="Confidence")
            right.set_ylim(0,1.02)
            right.set_ylabel("Top-1 probability")
            if col==0:ax.legend(loc="upper left",fontsize=7)
    save(fig,"fixed_query_prediction_timelines")
    att=list(rows(HERE/"pr1_joint_dynamics.csv"))
    points=[r for r in att if r["record"]=="STATE" and r["layer"]=="31"]
    if points:
        fig,axes=plt.subplots(len(panel["cases"]),2,figsize=(11,2.1*len(panel["cases"])),layout="constrained",squeeze=False)
        for a,axs in zip(panel["cases"],axes):
            cohort=[r for r in points if r["case_id"]==a["case_id"]]
            max_mass=max((float(r[k]) for r in cohort for k in ("visual","ref","local_c")),default=1)
            max_h=max((float(r["entropy"]) for r in cohort),default=1)
            for col,side in enumerate(("repeat","normal")):
                ax=axs[col]
                q=sorted([r for r in points if r["case_id"]==a["case_id"] and r["side"]==side],key=lambda x:int(x["forward"]))
                if not q:
                    ax.text(.5,.5,"No legal matched span",ha="center",transform=ax.transAxes)
                    ax.set_axis_off()
                    continue
                steps=[int(x["forward"]) for x in q]
                for i,region in enumerate(("visual","ref","local_c")):
                    ax.scatter(steps,[float(r[region]) for r in q],s=18,color=COLORS[i],label=region)
                ax.axvline(a["form"],linestyle=":",color="black")
                ax.set(title=f"{a['case_id']} · {side}",xlabel="Native forward (readout only)",
                       ylabel="Mean mass · layer 31",ylim=(0,1.12*max_mass),xticks=steps)
                ax.legend(fontsize=7)
                b=ax.twinx()
                b.scatter(steps,[float(r["entropy"]) for r in q],s=12,marker="x",color=COLORS[3])
                b.set_ylabel("Entropy · purple × (nat)")
                b.set_ylim(0,1.12*max_h)
        save(fig,"region_and_entropy_by_fixed_query")


def lens():
    a=list(rows(HERE/"pr1_layerwise_entropy.csv"))
    if not a or "entropy" not in a[0]:
        return
    subset=[x for x in a if x["view"]=="retrospective"]
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout="constrained")
    for kind,ax in zip(KINDS,axes):
        cases=sorted({r["case_id"] for r in subset if r["kind"]==kind})
        for n,c in enumerate(cases):
            y=[avg(float(x["entropy"]) for x in subset if x["case_id"]==c and int(x["layer"])==layer) for layer in LAYERS]
            ax.plot(LAYERS,y,marker="o",color=COLORS[n],label=c)
        ax.set(title=kind,xlabel="Zero-based decoder layer",ylabel="Logit Lens entropy (nat)",xticks=LAYERS)
        if cases:ax.legend()
    save(fig,"layerwise_logit_lens")


def main():
    OUT.mkdir(exist_ok=True)
    configure()
    entropy()
    matched()
    timeline()
    lens()
if __name__=="__main__":
    main()
