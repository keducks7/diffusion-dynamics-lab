"""Cross-image diagnostic models; no split mixes paths or events from one image."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from records import PROTOCOL, rows, table

BASE=("p_max","stable_4")
EXTRA=("p_max","stable_4","mass","visual_entropy")
FEATURES={"lexical":("lexical",),"confidence":("p_max",),"entropy":("entropy",),"stability":("stable_4",),
 "visual_mass":("mass",),"visual_entropy":("visual_entropy",),"visual_concentration":("top05",),
 "visual_drift":("drift",),"confidence_stability":BASE,"entropy_stability":("entropy","stable_4"),
 "entropy_visual_entropy":("entropy","visual_entropy"),"confidence_visual":("p_max","mass","visual_entropy"),
 "lexical_uncertainty_visual":("lexical","p_max","entropy","stable_4","mass","visual_entropy","top05","drift"),
 "matched_base":BASE,"matched_visual":EXTRA}
REFERENCE_RECALL=PROTOCOL["detection"]["fixed_recall"]
MAX_FOLDS=PROTOCOL["detection"]["max_folds"]


def folds(items):
    # Keep event rows clustered by image. The sort/hash assignment does not inspect labels.
    images=sorted({r["image_id"] for r in items})
    import random
    random.Random(20261209).shuffle(images)
    k=min(MAX_FOLDS,len(images))
    return {i:n%k for n,i in enumerate(images)}


def counts(y,p):
    tp=int(np.sum(y&p)); fp=int(np.sum(~y&p)); fn=int(np.sum(y&~p)); tn=int(np.sum(~y&~p))
    return tp,fp,fn,tn


def evaluate(items,cols,lookup):
    eligible=lambda r:all(r["features"].get(k) is not None for k in cols)
    data=[r for r in items if eligible(r)]
    if not data:return None,[],[]
    labels=np.array([r["target"] for r in data],dtype=bool)
    vec=np.array([[r["features"][k] for k in cols] for r in data],dtype=np.float64)
    partition=np.array([lookup[r["image_id"]] for r in data])
    scored=[]
    for f in sorted(set(partition)):
        train=partition!=f
        test=~train
        if len(set(labels[train]))<2:continue
        weights=defaultdict(int)
        for n,is_train in enumerate(train):
            if is_train:weights[data[n]["image_id"]]+=1
        sample_weight=np.array([1/weights[data[i]["image_id"]] for i in np.flatnonzero(train)])
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        model.fit(vec[train],labels[train],logisticregression__sample_weight=sample_weight)
        p=model.predict_proba(vec[test])[:,1]
        train_p=model.predict_proba(vec[train])[:,1]
        _,recall,trained_thresholds=precision_recall_curve(labels[train],train_p)
        possible=trained_thresholds[recall[:-1]>=REFERENCE_RECALL]
        operating=float(max(possible)) if len(possible) else float("-inf")
        for i,prob in zip(np.flatnonzero(test),p,strict=True):
            scored.append((i,float(prob),bool(prob>=operating),f))
    if not scored:return None,[],[]
    idx,prob,pred,f=zip(*scored)
    actual=labels[list(idx)]
    prob=np.array(prob)
    y_pred=np.array(pred)
    support={data[i]["image_id"] for i in idx}
    tp,fp,fn,tn=counts(actual,y_pred)
    out=dict(eval_rows=len(scored),feature_complete_rows=len(data),opportunity_coverage=len(scored)/len(items) if items else None,
         independent_images=len(support),positive_images=len({data[i]["image_id"] for i in idx if labels[i]}),
         positive_rate=actual.mean().item(),random_AUPRC=actual.mean().item(),random_AUROC=.5,
         AUROC=roc_auc_score(actual,prob) if len(set(actual))==2 else None,
         AUPRC=average_precision_score(actual,prob) if len(set(actual))==2 else None,
         precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
         f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,false_positive_rate=fp/(fp+tn) if fp+tn else None,
         operating_rule="training-fold recall >=0.80; assess threshold on held-out images",TP=tp,FP=fp,FN=fn,TN=tn)
    precision,recall,_=precision_recall_curve(actual,prob) if actual.any() else ([],[],[])
    hits=defaultdict(list)
    for i,_,detected,_ in scored:
        r=data[i]
        if detected and r["target"] and r["label_time"] is not None:
            hits[r["image_id"],r["path"],r["event_id"]].append(r["label_time"]-r["forward"])
    out["mean_earliest_true_positive_lead"]=float(np.mean([max(x) for x in hits.values()])) if hits else None
    out["detected_unique_path_events"]=len(hits)
    return out,[dict(precision=float(a),recall=float(b)) for a,b in zip(precision,recall,strict=True)],[
        dict(image_id=data[i]["image_id"],path=data[i]["path"],event_id=data[i]["event_id"],forward=data[i]["forward"],
             truth=bool(labels[i]),predicted=p,called=c,fold=f) for i,p,c,f in scored]


def detect(group,out):
    candidates=list(rows(group/"detection_input.jsonl"))
    results=[]; curves=[]; scored=[]
    fold=folds(candidates)
    table(out/"image_folds.csv",[dict(image_id=i,fold=f) for i,f in sorted(fold.items())])
    for task in ("A","B"):
        for horizon in PROTOCOL["detection"]["horizons"]:
            scope=[r for r in candidates if r["task"]==task]
            labeled=[dict(r,target=r["horizons"][str(horizon)]) for r in scope if r["horizons"][str(horizon)] is not None]
            common=[r for r in labeled if all(r["features"].get(k) is not None for k in EXTRA)]
            for label,cols in FEATURES.items():
                chosen=common if label.startswith("matched_") else labeled
                setting=dict(task=task,horizon=horizon,metric=label,pool_rows=len(scope),labeled_rows=len(chosen),
                             cohort="SAME_ROWS_BASE_VS_VISUAL" if label.startswith("matched_") else "METRIC_AVAILABLE",
                             labeled_coverage=len(labeled)/len(scope) if scope else None)
                stats,curve,predictions=evaluate(chosen,cols,fold)
                results.append(dict(**setting,status="MEASURED" if stats else "INSUFFICIENT",**(stats or {})))
                curves.extend(dict(**setting,**r) for r in curve)
                scored.extend(dict(**setting,**r) for r in predictions)
    table(out/"detection_results.csv",results)
    table(out/"pr_curves.csv",curves)
    table(out/"held_out_predictions.csv",scored)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    detect(a.group,a.out)
