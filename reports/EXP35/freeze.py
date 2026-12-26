"""Freeze the image split, development-only heads, and causal opportunity bank."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
REPORTS=HERE.parent
sys.path.insert(0,str(REPORTS/"EXP34-B"))
from freeze import native,table,read_archive,sha_state

NAMED=[(25,13),(29,31),(26,28),(23,26),(28,14)]
SEED="EXP35-image-split-v1"
EOT=native.EOT
MASK=native.MASK


def out(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score_heads(dev,holdout):
    path=REPORTS/"EXP34-B/within_image_head_association.csv.gz"
    devmap,other=defaultdict(list),defaultdict(list)
    with gzip.open(path,"rt",newline="") as f:
        for r in csv.DictReader(f):
            image=int(r["image"])
            key=int(r["layer"]),int(r["head"]),r["metric"]
            if image in dev:
                devmap[key].append(float(r["corr"]))
            elif image in holdout:
                other[key].append(float(r["corr"]))
    result=[]
    for l in range(32):
        for h in range(32):
            v,r=(devmap[l,h,m] for m in ("visual_mass","reference_mass"))
            if not v or not r:
                continue
            result.append(dict(layer=l,head=h,dev_visual_n=len(v),dev_ref_n=len(r),
                               dev_visual=mean(v),dev_ref=mean(r),
                               dev_visual_negative=sum(p<0 for p in v),dev_ref_positive=sum(p>0 for p in r)))
    # Rank within the fixed development split only. Joint uses visual rank among
    # heads that independently show a positive association with the reference.
    enough=lambda r:min(r["dev_visual_n"],r["dev_ref_n"])>=5
    vr=sorted((r for r in result if enough(r) and r["dev_visual"]<0),
              key=lambda r:(r["dev_visual"],r["layer"],r["head"]))
    jr=[r for r in vr if r["dev_ref"]>0]
    pairs=lambda rs:[[a["layer"],a["head"]] for a in rs[:5]]
    assert len(jr)>=5
    specs={"V":pairs(vr),"J":pairs(jr)}
    rng=random.Random(350024)
    for kind in ("V","J"):
        banned={(l,h) for k in ("V","J") for l,h in specs[k]}
        specs[kind+"_random"]=[]
        for l,c in sorted(Counter(x[0] for x in specs[kind]).items()):
            options=[h for h in range(32) if (l,h) not in banned]
            specs[kind+"_random"] += [[l,h] for h in rng.sample(options,c)]
    seal=HERE/"heads_frozen.json"
    data=dict(index="zero-based",development=sorted(dev),held_out=sorted(holdout),
              n_heads_per_family=5,specs=specs,bias=1.0,
              selection="dev image-mean visual r ascending; joint also dev ref r>0; at least five images",
              random="frozen seed 350024; same layer and multiplicity, excludes both selected families",
              named_are_post_freeze_diagnostics=True)
    seal.write_text(json.dumps(data,indent=2)+"\n")
    out("development_head_rank.csv",[{**r,"visual_rank":j} for j,r in enumerate(vr,1)])
    check=[]
    for l,h in NAMED:
        d=next(a for a in result if (a["layer"],a["head"])==(l,h))
        hv,hr=(other[l,h,m] for m in ("visual_mass","reference_mass"))
        check.append({**d,"holdout_visual_r":mean(hv) if hv else None,
                      "holdout_ref_r":mean(hr) if hr else None,"holdout_visual_n":len(hv),
                      "holdout_ref_n":len(hr),"selected_V":[l,h] in specs["V"],"selected_J":[l,h] in specs["J"]})
    out("named_head_recheck.csv",check)


def opportunity(c, frames, partial):
    span=c["positions"]
    for observation in c["observations"]:
        t,block,ref,mask,writable,planned,*_=observation
        f=frames[t-1]
        if not writable or planned:
            continue
        committed=sorted(set(span)-set(mask))
        if not partial and committed:
            continue
        if partial and (not committed or any(j//32!=block for j in committed)):
            continue
        # The next schedule is a deterministic result of applying current
        # native writes. No next-frame predictions are consumed.
        current_after=f.before.copy()
        for j,v in f.written.items():
            current_after[j]=v
        stop=current_after.index(EOT) if EOT in current_after else 256
        eligible=[(j,j//32) for j in range(block*32,stop) if current_after[j]==MASK]
        if not eligible:
            continue
        next_block=eligible[0][1]
        consumed=sum(u.block==next_block for u in frames[:t])
        next_eligible={j for j,b in eligible if b==next_block}
        if consumed>=32 or not set(mask)&next_eligible:
            continue
        if partial and next_block!=block:
            continue
        nxt=frames[t]  # Archive assertion only, after accepting the causal condition.
        assert current_after==nxt.before and next_block==nxt.block and next_eligible==nxt.eligible
        assert set(mask)=={j for j in span if f.before[j]==MASK}
        assert all(f.before[j] not in (MASK,EOT) for j in ref)
        return dict(trigger=t,trigger_block=block,reference=ref,span=span,
                    predicted_ids=[f.virtual[j] for j in span],target_text=c["target_text"],
                    trigger_state_sha=sha_state(f.before),next_step=t+1,next_block=next_block,
                    next_sha=sha_state(current_after),mask_at_trigger=mask,rewind=committed,
                    already_used_next_block=consumed)


def main():
    native.initialize()
    focus=[r for r in table(REPORTS/"EXP34-B/event_stage_audit.csv") if r["writable_first_before_first"]=="True"]
    imgs={int(r["image"]) for r in focus}
    assert len(focus)==152 and len(imgs)==56
    order=sorted(imgs,key=lambda i:hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest())
    dev,hold=set(order[:20]),set(order[20:])
    score_heads(dev,hold)
    src=REPORTS/"EXP34-A"
    source={int(r["image_id"]):r for r in table(src/"archive_validation.csv") if r["panel"]=="COCO500"}
    cand=defaultdict(dict)
    for c in native.read_jsonl(native.HERE/"online_candidates.jsonl.gz"):
        if c["config"]=="C6" and c["image_id"] in imgs:
            cand[c["image_id"]][tuple(c["positions"]),tuple(c["signature"])]=c
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(r["image_id"]):r for r in json.load(f)}
    endpoints={(int(r["image"]),tuple(json.loads(r["target_pos"])),int(r["virtual_first"])):r["event"] for r in focus}
    work=[]
    audits,eligibility=[],[]
    for i in order:
        n=read_archive(source[i],legacy)
        frames=list(native.read_frames(n))
        fresh,_,_,_,_=native.online_replay(frames)
        assert set(fresh)==set(cand[i])
        entries=[]
        for j,(key,c) in enumerate(fresh.items(),1):
            old=cand[i][key]
            assert c["observations"]==old["observations"]
            event=endpoints.get((i,key[0],old["first"]))
            for partial in (False,True):
                rec=opportunity(c,frames,partial)
                base=dict(image_id=i,split="dev" if i in dev else "holdout",candidate=j,
                          group="partial" if partial else "precommit")
                cid=f"{i}:{j}:{base['group']}"
                audits.append(dict(**base,case_id=cid,outcome=old["status"],focus_event=event,
                                  eligible=bool(rec),trigger=rec["trigger"] if rec else None))
                if rec:
                    entries.append(dict(**base,**rec,case_id=cid))
        work.append(dict(image_id=i,archive_sha=source[i]["verified_sha"],historic=str(i) in legacy,
                         image_sha=n["image_sha256"],split="dev" if i in dev else "holdout",cases=entries,
                         native_nfe=len(frames)))
    # GPU smoke uses the shortest native suffix on two development images.
    # The criterion schedules only; every holdout-legal opportunity remains.
    pilot=sorted((w["native_nfe"]-c["trigger"],w["image_id"],c["case_id"])
                 for w in work if w["split"]=="dev" for c in w["cases"] if c["group"]=="precommit")
    pilot_ids=[]
    distinct=set()
    for remaining,img,case in pilot:
        if img not in distinct and len(distinct)<2:
            distinct.add(img)
            pilot_ids.append(case)
    out("eligibility_audit.csv",audits)
    out("image_split.csv",[dict(image_id=w["image_id"],split=w["split"],cases=len(w["cases"]),
                               focus_events=sum(int(r["image"])==w["image_id"] for r in focus)) for w in work])
    (HERE/"panel.json").write_text(json.dumps(dict(images=work,smoke=pilot_ids),separators=(",",":"))+"\n")
    print(dict(images=len(work),focus=len(focus),smoke=pilot_ids,
               legal=Counter((r["split"],r["group"],r["outcome"]) for r in audits if r["eligible"])))

if __name__=="__main__":
    main()
