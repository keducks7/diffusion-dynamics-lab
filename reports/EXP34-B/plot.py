"""Render live coverage-aware stage, head and spatial figures."""
import csv
import gzip
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.image import imread
import numpy as np

HERE = Path(__file__).resolve().parent
IMG = HERE.parent/"EXP24/EXP-B-Frozen-COCO500/images"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
LAYERS=(8,16,24,31)


def read(name):
    with (HERE/name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(HERE/name,dpi=170,bbox_inches="tight")
    plt.close(fig)


def stages():
    rows=read("attention_stage_heads.csv")
    stages=("virtual_first","online_second_consecutive","first_writable_online","first_write","complete")
    labels=("First Virtual","2nd consecutive","First online writable","First write","Complete")
    columns=(("visual_mass","Visual mass"),("text_mass","Text mass"),
             ("reference_mass","Reference mass"),("visual_cond_entropy","Conditional visual entropy"))
    fig,axes=plt.subplots(2,2,figsize=(11,7.3),layout="constrained")
    colors=["#0072B2","#009E73","#E69F00","#CC79A7"]
    for (signal,title),ax in zip(columns,axes.flat,strict=True):
        for l,color in zip(LAYERS,colors,strict=True):
            y,ns=[],[]
            for s in stages:
                data=[r for r in rows if r["role"]=="target" and r["stage"]==s and r["layer"]==str(l)
                      and r["signal"]==signal and r["mean"]!="MISSING"]
                y.append(float(np.mean([float(r["mean"]) for r in data])) if data else np.nan)
                ns.append(min((int(r["images"]) for r in data),default=0))
            ax.plot(range(len(stages)),y,"o-",color=color,label=f"Layer {l}")
            for k,(val,n) in enumerate(zip(y,ns,strict=True)):
                if n:
                    ax.annotate(str(n),(k,val),xytext=(2,5),textcoords="offset points",color=color,fontsize=7)
        ax.set(xticks=range(len(stages)),xticklabels=labels,title=title)
        ax.tick_params(axis="x",labelrotation=16)
        ax.grid(axis="y",alpha=.22)
    axes[0,0].legend(ncols=2,fontsize=8)
    fig.suptitle("Native repeat formation stages  |  labels give contributing images")
    save(fig,"attention_stage_curves.png")


def head_heat():
    rows=read("paired_stage_heads.csv")
    available={r["comparison"] for r in rows}
    paired=[x for x in ("early_virtual_to_first_write","writable_virtual_to_first_write",
                        "same_frame_repeat_minus_control_at_virtual","same_frame_repeat_minus_control_at_first_write")
            if x in available]
    signals=("visual_mass","reference_mass","text_mass")
    fig,axes=plt.subplots(len(paired),len(signals),figsize=(10,3*len(paired)),squeeze=False,layout="constrained")
    for i,c in enumerate(paired):
        for j,s in enumerate(signals):
            ax=axes[i,j]
            z=np.full((32,32),np.nan)
            ns=set()
            for r in rows:
                if r["comparison"]==c and r["signal"]==s and r["mean"]!="MISSING":
                    z[int(r["layer"]),int(r["head"])]=float(r["mean"])
                    ns.add(int(r["images"]))
            lim=max(np.nanmax(np.abs(z)) if ns else 0.,.001)
            h=ax.imshow(z,cmap="RdBu_r",vmin=-lim,vmax=lim,origin="lower",aspect="auto",interpolation="nearest")
            n=f"{min(ns)}–{max(ns)} images" if ns else "no support"
            ax.set_title(f"{s.replace('_',' ')} · {n}",fontsize=8)
            ax.set(xlabel="Head",ylabel="Layer")
            fig.colorbar(h,ax=ax,shrink=.67)
        axes[i,0].set_ylabel(c.replace("_"," ")+"\nLayer",fontsize=8)
    fig.suptitle("Within-event changes and same-Forward comparisons")
    save(fig,"layer_head_deltas.png")

def head_association():
    p=HERE/"within_image_head_association.csv.gz"
    if not p.exists():
        return
    with gzip.open(p,"rt",newline="") as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(11,3.3),layout="constrained")
    for metric,ax in zip(("visual_mass","text_mass","reference_mass"),axes,strict=True):
        values={}
        for r in rows:
            if r["metric"]==metric:
                key=int(r["layer"]),int(r["head"])
                values.setdefault(key,[]).append(float(r["corr"]))
        mat=np.full((32,32),np.nan)
        for (l,h),measure in values.items():
            mat[l,h]=np.mean(measure)
        support=[len(v) for v in values.values()]
        image=ax.imshow(mat,aspect="auto",origin="lower",vmin=-1,vmax=1,cmap="RdBu_r")
        label=f"{min(support)}–{max(support)} images" if support else "no support"
        ax.set(xlabel="Head",ylabel="Layer",title=metric.replace("_"," ")+"  |  "+label)
        fig.colorbar(image,ax=ax,shrink=.75)
    fig.suptitle("Adjacent pre-write changes  |  confidence vs. attention, within image")
    save(fig,"head_confidence_association.png")


def maps():
    p=HERE/"visual_case_maps.json"
    if not p.exists():
        return
    all_rows=json.loads(p.read_text())
    assets=HERE/"maps"
    assets.mkdir(exist_ok=True)
    blocks=[]
    for image in sorted({r["image"] for r in all_rows}):
        pool=[r for r in all_rows if r["image"]==image and r["role"]=="target"]
        ids=sorted({r["id"] for r in pool})
        if not ids:
            continue
        photo=IMG/f"COCO_val2014_{image:012d}.jpg"
        if not photo.exists():
            continue
        identified=[r for r in pool if r["id"]==ids[0] and any(s in r["stages"]
                      for s in ("virtual_first","first_writable_online","first_write","complete"))]
        if not identified:
            continue
        pix=imread(photo)
        figure,axs=plt.subplots(len(identified),4,figsize=(9,2.1*len(identified)),squeeze=False,layout="constrained")
        for row,axs_row in zip(identified,axs,strict=True):
            for l,ax in zip(LAYERS,axs_row,strict=True):
                a=np.asarray(row["maps"][str(l)],dtype=float).reshape(8,8)
                ax.imshow(pix,extent=(0,8,8,0))
                ax.imshow(a,alpha=.55,cmap="magma",extent=(0,8,8,0),interpolation="nearest")
                ax.set_title(f"F{row['step']} | Layer {l}")
                ax.set_axis_off()
        name=f"maps/{image}.png"
        save(figure,name)
        blocks.append(f"<figure><img src='{name}' alt='COCO {image} attention map'><figcaption>{image} · {escape(ids[0])}</figcaption></figure>")
    (HERE/"visual_regions.html").write_text("<!doctype html><meta charset='utf-8'><title>EXP34-B spatial read-outs</title>"
        "<style>body{font:16px system-ui;margin:2rem}img{width:min(100%,900px)}figure{margin:2rem 0}</style>"
        "<h1>Visual attention regions</h1><p>Native local visual Key distributions over 8×8 image-coordinate bins. "
        "Each panel rescales its own values. The global-image Keys are tracked in visual mass separately.</p>"+"".join(blocks))


def historical():
    groups={}
    with gzip.open(HERE/"historical_per_head.jsonl.gz","rt") as f:
        for row in map(json.loads,f):
            if row["role"]!="target":
                continue
            for phase in row["stages"].split("|"):
                if phase not in ("virtual_first","first_writable_online","first_write","complete"):
                    continue
                key=(phase,row["layer"],row["head"])
                groups.setdefault(key,{}).setdefault(row["image"],[]).append(row["visual_mass"])
    fig,axes=plt.subplots(1,4,figsize=(11,3.0),layout="constrained")
    for phase,ax in zip(("virtual_first","first_writable_online","first_write","complete"),axes,strict=True):
        mat=np.full((4,32),np.nan)
        support=0
        for i,l in enumerate(LAYERS):
            for h in range(32):
                group=groups.get((phase,l,h),{})
                if group:
                    support=max(support,len(group))
                    mat[i,h]=np.mean([np.mean(v) for v in group.values()])
        image=ax.imshow(mat,aspect="auto",vmin=0,vmax=.8,cmap="viridis",interpolation="nearest")
        ax.set(yticks=range(4),yticklabels=LAYERS,xlabel="Head",title=f"{phase.replace('_',' ')}\n{support} images")
        fig.colorbar(image,ax=ax,shrink=.8)
    axes[0].set_ylabel("Observed layer")
    fig.suptitle("Sparse historical visual mass  |  support differs by stage")
    save(fig,"historical_head_coverage.png")


if __name__=="__main__":
    historical()
    if (HERE/"attention_stage_heads.csv").exists():
        stages()
    if (HERE/"paired_stage_heads.csv").exists():
        head_heat()
    head_association()
    maps()
