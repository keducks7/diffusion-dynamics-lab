"""Restore full R2 period bounds from project lexical spans, retaining anchors."""
from hashlib import sha256
import json
import sys

from common import HERE, PR0, MASK, SPECIAL, digest, get_events, load_predictions, read, rows, save
from freeze_panel import TK, ordinary
sys.path.insert(0,str(HERE.parents[1]/"p5l"))
from content_spans import lexical_spans


def expanded(ids):
    text=TK.decode(ids,skip_special_tokens=False)
    enc=TK.encode(text,add_special_tokens=False)
    if enc.ids!=ids or "\ufffd" in text:
        return {}
    def at(span):
        lo,hi=span
        return tuple(i for i,(s,t) in enumerate(enc.offsets) if t>s and t>lo and s<hi)
    out={}
    for e in lexical_spans(text):
        if e["kind"]!="R2":
            continue
        k=len(e["words"])
        chars=e["char_spans"]
        a,b=at((chars[0][0],chars[k-1][1])),at((chars[k][0],chars[-1][1]))
        key=(at(e["first_chars"]),at(e["later_chars"]),tuple(e["words"]))
        assert a and b and a[-1]<b[0]
        out[key]=(a,b)
    return out


def main():
    old=read(HERE/"frozen_panel.json")
    states=read(HERE/"states.json.gz")
    events,_=get_events()
    pred=load_predictions()
    r2_cases={x["case_id"]:x for x in old["cases"] if x["kind"]=="R2"}
    new_states={}
    for c,a in r2_cases.items():
        path=a["path"]
        r=states[path]
        lookup=expanded(r["ids"])
        k=(tuple(a["ref"]),tuple(a["local"]),tuple(a["words"]))
        if k in lookup:
            ref,local=lookup[k]
        else:
            local,ref=lookup[k[1],k[0],k[2]]
        assert a["q"] in local
        a["ref"],a["local"]=list(ref),list(local)
        a["peer"]=ref[local.index(a["q"])] if len(ref)==len(local) else None
        conf={(f,q):x["confidence"] for f,p in pred[path].items() for q,x in p.items() if x["active"]}
        repeat_coords={i for e in events[path] for i in e["first"]+e["second"]}
        for left,right in lookup.values():
            repeat_coords.update((*left,*right))
        a["control"]=ordinary(r,a,repeat_coords,a["steps"],conf)
        for ident,s in old["states"].items():
            if s["path"]!=path or s["forward"] not in a["steps"]:
                continue
            frame=s["frame"]
            old_record=next(z for z in s["entries"] if z["case_id"]==c)
            f=s["forward"]
            use=[]
            b=next(z for z in old_record["views"] if z["view"]=="retrospective").copy()
            b.update(ref=a["ref"],local=a["local"],peer=a["peer"])
            use.append(b)
            ctl=a["control"]
            if ctl and f in ctl["matches"]:
                q=ctl["q"]
                use.append(dict(view="matched_control",side="normal",q=q,ref=ctl["ref"],local=ctl["local"],
                      peer=ctl["ref"][ctl["local"].index(q)] if len(ctl["local"])==len(ctl["ref"]) else None,
                      prediction=dict(frame["native_candidates"])[q],proxy_confidence=conf[f,q],matching=ctl["matches"][f]))
            # Reconstruct full-period candidates only from current Top-1 view.
            now=frame["before"].copy()
            for q,token in frame["native_candidates"]:
                if token not in SPECIAL:
                    now[q]=token
            stop=now.index(126348) if 126348 in now else len(now)
            x=frame["before"]
            cand=[]
            for pairs in expanded(now[:stop]).values():
                for reference,forming in (pairs,pairs[::-1]):
                    if a["q"] in forming and all(x[j] not in SPECIAL for j in reference):
                        cand.append((len(forming),tuple(forming),tuple(reference)))
            if cand:
                _,gl,gr=min(cand)
                use.append(dict(view="online_current_regions",side="repeat",q=a["q"],local=gl,ref=gr,
                   source_type="R2",detector="D1_FULL_PERIOD_CURRENT",prediction=dict(frame["native_candidates"])[a["q"]],
                   proxy_confidence=conf[f,a["q"]]))
            new_states[ident]=s|dict(entries=[old_record|dict(views=use)])
    assert len(new_states)==8
    old.update(cases=list(r2_cases.values()),states=new_states,
               late_audit="Original R2 first/second referred to first-word anchors. Expand the full periods. Original states, images, Forward and repeated query unchanged; any normal spans use the original matching rule and new true distances and widths.")
    save("r2_full_panel.json",old)
    save("r2_full_panel_seal.json",dict(sha256=digest(HERE/"r2_full_panel.json"),previous=digest(HERE/"frozen_panel.json")))
    print([(c,a["image_id"],len(a["local"]),bool(a["control"])) for c,a in r2_cases.items()])
if __name__=="__main__":
    main()
