"""Re-use PR0 full-vocabulary JS and clearly label Top-5 collision bounds."""
from collections import defaultdict
from itertools import groupby
import csv
from math import log
from pathlib import Path

from common import HERE, PR0, MASK, KINDS, get_events, load_predictions, read, rows, table, avg, MISSING

FIELDS=("source","path","image_id","L","S","forward","q","peer","distance","scope","labels","top1_equal",
       "forecast_q","forecast_peer","native_planned_n","commit_state","formed_at","was_complete_before",
       "full_js","normalized_similarity","complete_collision","truncated_collision_lower_bound",
       "top5_jaccard","q_top5_mass","peer_top5_mass","q_entropy","peer_entropy","q_confidence","peer_confidence",
       "hidden_8","hidden_16","hidden_24","hidden_31","visible_peer_before","layer","case_id","side","selection","state_id")


def finite(x):
    return None if x in ("",MISSING) else float(x)


def append_catalog(path,text):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        yield w


def compact(path,forward,series):
    value={}
    for x in series:
        q,p,layer=int(x["pos"]),int(x["peer"]),int(x["layer"])
        z=value.setdefault((q,p),dict(full_js=finite(x["distribution_js"])))
        z[f"hidden_{layer}"]=float(x["hidden_cosine"])
    return value


def aggregate(index):
    out=[]
    for (view,category,l,s),dates in sorted(index.items()):
        out.append(dict(scope=view,label=category,L=l,S=s,images=len(dates),
                   observations=sum(v["n"] for v in dates.values()),
                   **{key:avg([d[key]/d[key+"_n"] for d in dates.values() if d.get(key+"_n")])
                      for key in ("full_js","truncated_collision_lower_bound","top5_jaccard","deterministic_equal")}))
    return out


def native_collision():
    pred=load_predictions()
    states=read(HERE/"states.json.gz")
    events,bad=get_events()
    from r2_regions import expanded
    pairing=defaultdict(lambda:defaultdict(list))
    all_coords=defaultdict(set)
    for path,group in events.items():
        if path not in bad:
            spans=expanded(states[path]["ids"])
            for event in group:
                if event["kind"]=="R2":
                    key=(tuple(event["first"]),tuple(event["second"]),tuple(event["words"]))
                    a,b=spans[key]
                    event["first"],event["second"]=list(a),list(b)
        for e in group:
            all_coords[path].update(e["first"]+e["second"])
            if len(e["first"])==len(e["second"]):
                for a,b in zip(e["first"],e["second"],strict=True):
                    if a!=b:
                        pairing[path][tuple(sorted((a,b)))].append((e["kind"],e["form"]))
    result=HERE/"archive_prediction_collision.csv"
    matched=[]
    index=defaultdict(lambda:defaultdict(lambda:defaultdict(float)))
    with result.with_suffix(".tmp").open("w",newline="") as fo:
        writer=csv.DictWriter(fo,fieldnames=FIELDS)
        writer.writeheader()
        for (path,f),line in groupby(rows(PR0/"pr0_hidden_similarity.csv"),key=lambda x:(x["path"],int(x["forward"]))):
            p=states[path]
            frame=p["trace"][f-1]
            z=pred[path][f]
            same_step=compact(path,f,line)
            frame_rows={}
            for (q,peer),detail in same_step.items():
                d,other=z.get(q),z.get(peer)
                if not ((d and d["active"]) or (other and other["active"])):
                    continue
                ids=[x["prediction"] if x and x["active"] else frame["before"][j] for (j,x) in ((q,d),(peer,other))]
                equal=ids[0]==ids[1]
                tagged=pairing[path].get((q,peer),())
                future=[(kind,t) for kind,t in tagged if 0<=t-f<=4]
                pure=(path not in bad and not (all_coords[path]&{q,peer}))
                if future and path not in bad:
                    label="+".join(sorted({k for k,t in future}))
                    scope="retrospective_repeat_0–4"
                elif pure and abs(q-peer)==1:
                    label="normal_adjacent_same_top1" if equal else "normal_adjacent_different_top1"
                    scope="normal_adjacent"
                elif pure:
                    label="normal_other_distance"
                    scope="normal_other_distance"
                else:
                    label="mixed_or_unmapped"
                    scope="online_candidate_only"
                # Every row here was generated from current candidates and fixed offsets by PR0.
                # An extra row label can use the future solely for offline stratification.
                full=detail["full_js"]
                extras={}
                if d and other and d["active"] and other["active"]:
                    a=dict(zip(d["top_ids"],d["top_probs"],strict=True))
                    b=dict(zip(other["top_ids"],other["top_probs"],strict=True))
                    common=set(a)&set(b)
                    extras.update(truncated_collision_lower_bound=sum(a[j]*b[j] for j in common),
                                  top5_jaccard=len(common)/len(set(a)|set(b)),q_top5_mass=sum(a.values()),peer_top5_mass=sum(b.values()),
                                  q_entropy=d["entropy"],peer_entropy=other["entropy"],
                                  q_confidence=d["confidence"],peer_confidence=other["confidence"])
                record=dict(source="PR0_POST_FILTER_FULL_JS_TOP5_COLLISION_BOUND",path=path,image_id=p["image_id"],
                         L=p["L"],S=p["S"],forward=f,q=q,peer=peer,distance=peer-q,scope=scope,labels=label,
                         top1_equal=equal,forecast_q=ids[0],forecast_peer=ids[1],
                         native_planned_n=sum(j in frame["positions"] for j in (q,peer) if frame["before"][j]==MASK),
                         commit_state="both_mask" if d and other else "mixed_committed_mask",
                         formed_at=min((t for k,t in tagged),default=None),was_complete_before=any(t<f for k,t in tagged),
                         normalized_similarity=(1-full/log(2)) if full is not None else None,
                         visible_peer_before=frame["before"][peer],**detail,**extras)
                writer.writerow(record)
                cell=index[scope,label,p["L"],p["S"]][p["image_id"]]
                cell["n"]+=1
                for k,value in (("deterministic_equal",equal),("full_js",full),
                                ("truncated_collision_lower_bound",record.get("truncated_collision_lower_bound")),
                                ("top5_jaccard",record.get("top5_jaccard"))):
                    if value is not None:
                        cell[k]+=value
                        cell[k+"_n"]+=1
                if full is not None and "q_confidence" in record and scope in ("retrospective_repeat_0–4","normal_adjacent","normal_other_distance"):
                    frame_rows[q,peer]=record
            normals=[x for x in frame_rows.values() if x["scope"]!="retrospective_repeat_0–4"]
            for record in (x for x in frame_rows.values() if x["scope"]=="retrospective_repeat_0–4"):
                if not normals:
                    break
                def conf_gap(x):
                    return max(abs(x[k]-record[k]) for k in ("q_confidence","peer_confidence"))
                n=min(normals,key=lambda r:(r["top1_equal"]!=record["top1_equal"],abs(r["distance"]-record["distance"]),
                         r["native_planned_n"]!=record["native_planned_n"],conf_gap(r),
                         abs(r["q"]-record["q"]),r["q"],r["peer"]))
                status="STRICT" if (n["top1_equal"]==record["top1_equal"] and n["distance"]==record["distance"]
                          and n["native_planned_n"]==record["native_planned_n"] and conf_gap(n)<=.1 and abs(n["q"]-record["q"])<=16) else "WEAK"
                matched.append(dict(path=path,image_id=p["image_id"],L=p["L"],S=p["S"],forward=f,labels=record["labels"],
                    repeat_positions=[record["q"],record["peer"]],normal_positions=[n["q"],n["peer"]],
                    max_confidence_gap=conf_gap(n),distance_gap=n["distance"]-record["distance"],
                    matched_top1_equal=n["top1_equal"]==record["top1_equal"],matching_status=status,
                    repeat_js=record["full_js"],normal_js=n["full_js"],delta_js=record["full_js"]-n["full_js"],
                    repeat_collision5=record["truncated_collision_lower_bound"],normal_collision5=n["truncated_collision_lower_bound"]))
    result.with_suffix(".tmp").replace(result)
    table("pr1_collision_matched_pairs.csv",matched)
    table("pr1_collision_summary.csv",aggregate(index))

if __name__=="__main__":
    native_collision()
