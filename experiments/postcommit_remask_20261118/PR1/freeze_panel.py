"""Freeze representative native queries and text controls using archive legality alone."""
from collections import defaultdict
from hashlib import sha256
import json
import re
import sys

from common import HERE, PR0, KINDS, LAYERS, MASK, SPECIAL, digest, get_events, read, rows, save

BASE=HERE.parent
sys.path.insert(0,str(BASE))
from e1 import WORD, FUNCTION, HINT, TOKENIZER
from tokenizers import Tokenizer

TK=Tokenizer.from_file(str(TOKENIZER))


def coordinates(tokens):
    text=TK.decode(tokens,skip_special_tokens=True)
    enc=TK.encode(text,add_special_tokens=False)
    if enc.ids!=tokens or "\ufffd" in text:
        return {}
    out={}
    for m in re.finditer(WORD,text):
        indices=tuple(i for i,(a,b) in enumerate(enc.offsets) if b>a and a<m.end() and b>m.start())
        if indices:
            word=m.group().casefold()
            tag="function" if word in FUNCTION else HINT.get(word,"number" if word.isdigit() else "other_word")
            for q in indices:
                out[q]=(tag,len(indices),indices)
    return out


def legal_spans(words,width,forbidden):
    wins=[]
    for lo in words:
        hi=lo+width-1
        arr=list(range(lo,hi+1))
        if hi in words and words[lo][2][0]==lo and words[hi][2][-1]==hi and not forbidden.intersection(arr):
            wins.append(arr)
    return wins


def current_tags(f):
    result=f["before"].copy()
    for q,y in f["native_candidates"]:
        if y not in SPECIAL:
            result[q]=y
    stop=result.index(126348) if 126348 in result else len(result)
    return coordinates(result[:stop])


def dist(q,ref):
    return abs(q-ref[len(ref)//2])


def contingency(r,q,span,ref,f):
    z=r["trace"][f-1]
    x=z["before"]
    return (sum(x[j]!=MASK for j in span)/len(span),sum(x[j]!=MASK for j in ref)/len(ref),q in z["positions"])


def ordinary(r,event,normal_pool,chosen_steps,conf):
    q,local,ref=event["q"],event["local"],event["ref"]
    words=coordinates(r["ids"])
    all_targets=legal_spans(words,len(local),normal_pool)
    all_refs=legal_spans(words,len(ref),normal_pool)
    baseline={f:contingency(r,q,local,ref,f) for f in chosen_steps}
    current={f:current_tags(r["trace"][f-1]) for f in chosen_steps}
    candidates=[]
    for other in all_targets:
        ctl_q=other[local.index(q)]
        valid=[f for f in chosen_steps if (f,ctl_q) in conf and (f,q) in conf]
        if not valid:
            continue
        for ref2 in all_refs:
            if set(ref2)&set(other) or (ref[0]<local[0])!=(ref2[0]<other[0]):
                continue
            if not any(all(r["trace"][f-1]["before"][i]!=MASK for i in other if i!=ctl_q) or
                        any(r["trace"][f-1]["before"][i]!=MASK for i in ref2) for f in valid):
                continue
            values={}
            for f in valid:
                a,b,c=baseline[f]
                d,e,g=contingency(r,ctl_q,other,ref2,f)
                q_tag,c_tag=current[f].get(q),current[f].get(ctl_q)
                word_match=bool(q_tag and c_tag and q_tag[:2]==c_tag[:2])
                gap=abs(conf[f,q]-conf[f,ctl_q])
                pos=abs(q-ctl_q)
                dist_gap=abs(dist(q,ref)-dist(ctl_q,ref2))
                ref_match=(b==1)==(e==1) and abs(b-e)<=.125
                strict=(pos<=16 and dist_gap<=8 and gap<=.1 and word_match and ref_match and abs(a-d)<=.125 and c==g)
                values[f]=dict(strict=strict,pos_gap=pos,ref_distance_gap=dist_gap,confidence_gap=gap,
                     word_and_width_match=word_match,ref_completion_gap=abs(b-e),target_completion_gap=abs(a-d),same_planned=c==g,
                     control_ref_role="fully_committed" if e==1 else "ref_empty_until_complete")
            rank=(sum(v["strict"] for v in values.values()),len(valid),
                  -sum(v["ref_completion_gap"]+v["target_completion_gap"] for v in values.values()),
                  -abs(dist(q,ref)-dist(ctl_q,ref2)),-abs(q-ctl_q),-ctl_q,-ref2[0])
            candidates.append((rank,ctl_q,other,ref2,values))
    if not candidates:
        return None
    _,q,other,ref,values=max(candidates,key=lambda b:b[0])
    return dict(q=q,local=other,ref=ref,matches=values)


def online_candidates():
    by=defaultdict(list)
    for r in rows(PR0/"pr0_lead_time_analysis.csv"):
        if r["record"]=="online_candidate":
            by[r["path"],int(r["forward"])].append((r["view"],r["kind"],json.loads(r["first"]),json.loads(r["second"])))
    return by


def select(r,e,leads):
    if e["form"]<=1:
        return None
    written={q:f["forward"] for f in r["trace"] for q in f["positions"] if f["before"][q]==MASK and f["after"][q]!=MASK}
    copies=sorted((e["first"],e["second"]),key=lambda a:(max(written[q] for q in a),a))
    ref,local=copies
    q=max(local,key=lambda q:(written[q],-q))
    if len(ref)!=len(local):
        return None
    peer=ref[local.index(q)]
    steps=[e["form"]-d for d in leads if 0<e["form"]-d<=written[q]]
    if len(steps)<2:
        return None
    return dict(q=q,local=local,ref=ref,peer=peer,steps=steps,form=e["form"],token_completion=e["full_commit"],
            kind=e["kind"],words=e["words"],path=e["path"],image_id=e["image_id"],
            exact_legal_followup=written[q],expected_leads=list(leads),reference_completion=max(written[q] for q in ref))


def main():
    p=HERE/"frozen_panel.json"
    if p.exists():
        raise FileExistsError(p)
    states=read(HERE/"states.json.gz")
    events,bad=get_events()
    eligible=[(a,e) for a,g in events.items() if a not in bad for e in g]
    online=online_candidates()
    seen_images=set()
    result=[]
    for kind in ("R2","R3","R1"):
        for tier,leads in enumerate(((8,4,2,1,0),(4,1,0))):
            pool=[]
            for path,e in eligible:
                if e["kind"]!=kind or e["image_id"] in seen_images:
                    continue
                r=states[path]
                a=select(r,e,leads)
                if a:
                    ref_covered=sum(a["reference_completion"]<f for f in a["steps"])
                    hits=sum(any(mode=="D2" and k==kind and a["q"] in b+v
                        for mode,k,b,v in online[path,f]) for f in a["steps"])
                    # Geometry/source availability only. Attention and entropy are not used to choose an event.
                    pool.append(((-len(a["steps"]),-ref_covered,-hits,a["image_id"],a["form"],a["path"],a["q"]),a))
            if not pool:
                continue
            a=min(pool,key=lambda p:p[0])[1]
            a["case_id"]=f'{kind}_{tier+1}'
            result.append(a)
            seen_images.add(a["image_id"])
    needed={a["path"] for a in result}
    conf=defaultdict(dict)
    for d in rows(PR0/"pr0_prediction_entropy.csv"):
        if d["path"] in needed and d["active_before_eot"]=="True":
            conf[d["path"]][int(d["forward"]),int(d["pos"])]=json.loads(d["top_probs"])[0]
    runs={}
    for a in result:
        r=states[a["path"]]
        known_repeat={q for z in events[a["path"]] for q in z["first"]+z["second"]}
        a["control"]=ordinary(r,a,known_repeat,a["steps"],conf[a["path"]])
        a["time_coverage"]={str(lead):"AVAILABLE" if a["form"]-lead in a["steps"] else "MISSING" for lead in (8,4,2,1,0)}
        for f in a["steps"]:
            state=r["trace"][f-1]
            saved={q:v for q,v in state["native_candidates"]}
            assert a["q"] in saved
            views=[dict(side="repeat",view="retrospective",q=a["q"],local=a["local"],ref=a["ref"],peer=a["peer"])]
            control=a["control"]
            if control and f in control["matches"]:
                v=control["matches"][f]
                peer=control["ref"][control["local"].index(control["q"])] if len(control["ref"])==len(control["local"]) else None
                views.append(dict(side="normal",view="matched_control",q=control["q"],ref=control["ref"],local=control["local"],
                                  peer=peer,matching=v))
            legal=[]
            for mode,kind,b,c in online[a["path"],f]:
                for ref,local in ((b,c),(c,b)):
                    if a["q"] in local and all(state["before"][j] not in SPECIAL for j in ref):
                        legal.append((0 if mode=="D2" else 1,len(local),tuple(local),tuple(ref),kind,mode))
            if legal:
                _,_,local,ref,kind,mode=min(legal)
                views.append(dict(side="repeat",view="online_current_regions",q=a["q"],ref=ref,local=local,source_type=kind,detector=mode))
            cid=f'{a["path"]}_F{f:02}'
            item=runs.setdefault(cid,dict(state_id=cid,path=a["path"],forward=f,frame=state,entries=[]))
            for view in views:
                q=view["q"]
                assert state["before"][q]==MASK and q in saved
                view["prediction"]=saved[q]
                view["proxy_confidence"]=conf[a["path"]][f,q]
            item["entries"].append(dict(case_id=a["case_id"],kind=a["kind"],lead=a["form"]-f,views=views))
    assert len(result)<=6 and len(runs)<=24
    plan=read(PR0/"plan.json")
    requested={a["path"] for a in result}
    bundle={path:{k:r[k] for k in ("L","B","S","nfe","panel_index","image_id","text","geometry","hidden_sha256","ids","raw_ids")
            } for path,r in states.items() if path in requested}
    data=dict(cases=result,states=runs,paths=bundle,images=[a for a in plan["panel"] if a["image_id"] in seen_images],
             source_plan=plan["source_lock"],environment=plan["environment"],tokenizer_sha256=plan["tokenizer_sha256"],layers=LAYERS,
             budget=dict(frozen_native_states=len(runs),max_native_states=24,independent_images=len(seen_images),
                lenses_do_not_repeat_model=True,attention_expected_forwards_per_state=2),
             source_sha256=digest(HERE/"states.json.gz"),
             selection="R2 then R3 then R1. At most two different images per type, unique globally. Prefer more available leads, realized reference coverage and preexisting D2 coverage. Stable ID/step/position ties. Full-word controls avoid all final repetition coordinates.",
             rules=dict(visual_floor=1e-6,reference="REF valid only when the whole copy is already committed",
                        logit_atol=1e-5,wrong_kernel="preserve_and_exclude",actions="NO_INTERVENTIONS"))
    save("frozen_panel.json",data)
    save("frozen_panel_seal.json",dict(sha256=digest(p)))
    print(data["budget"])
    for a in result:
        print(a["case_id"],a["image_id"],a["path"],a["q"],a["form"],a["steps"],bool(a["control"]),
              [i for i,v in a["control"]["matches"].items() if v["strict"]] if a["control"] else [])
if __name__=="__main__":
    main()
