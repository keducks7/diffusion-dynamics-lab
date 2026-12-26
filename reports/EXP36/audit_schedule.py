"""CPU check of all chosen boundaries using the actual unchanged native writes."""
import csv
import gzip
import json
from pathlib import Path
import sys
from statistics import median

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"EXP34-B"))
from freeze import native,read_archive,sha_state

def main():
    panel=json.loads((HERE/"panel.json").read_text())
    audits={r["image_id"]:r for r in csv.DictReader((HERE.parent/"EXP34-A/archive_validation.csv").open()) if r["panel"]=="COCO500"}
    with gzip.open(native.ARCHIVE/"C6_history.json.gz","rt") as f:
        legacy={str(r["image_id"]):r for r in json.load(f)}
    rows=[]
    for image in panel["images"]:
        i=image["image_id"]
        orig=read_archive(audits[str(i)],legacy)
        frames=list(native.read_frames(orig))
        for c in image["cases"]:
            t=c["trigger"]
            block=c["next_block"]*32
            x=frames[t-1].before.copy()
            assert sha_state(x)==c["trigger_state_sha"]
            for j,v in frames[t-1].written.items():
                x[j]=v
            assert sha_state(x)==c["next_sha"] and all(x[j]==native.MASK for j in c["span"])
            r=0
            guide=[]
            watched=set(c["span"])
            explored=0
            for lo in range(block,256,32):
                used=c["already_used_next_block"] if lo==block else 0
                while used<32 and t+r<orig["nfe"]:
                    stop=x.index(native.EOT) if native.EOT in x else 256
                    eligible=[j for j in range(lo,min(lo+32,stop)) if x[j]==native.MASK]
                    if not eligible:
                        break
                    f=frames[t+r]
                    assert f.before==x and f.eligible==set(eligible) and f.block==lo//32
                    watch=set(eligible)&watched if lo==block else set()
                    if watch:
                        guide.append(f.step)
                        explored+=len(watch)
                    for j,v in f.written.items():
                        assert x[j]==native.MASK
                        x[j]=v
                    used+=1
                    r+=1
                stop=x.index(native.EOT) if native.EOT in x else 256
                blocked=any(x[j]==native.MASK for j in range(lo,min(lo+32,stop)))
                if native.MASK not in x[:stop] or blocked or t+r==orig["nfe"]:
                    break
            assert x==orig["raw_ids"] and t+r==orig["nfe"]
            assert guide==list(range(t+1,t+1+len(guide))) and guide
            rows.append(dict(case=c["case_id"],image=i,trigger=t,first=t+1,block=block//32,native_nfe=orig["nfe"],
                             remaining_native_nfe=r,native_eligible_guided_forward_count=len(guide),
                             native_query_opportunities=explored,native_last_guidable_forward=guide[-1],restored=True))
    assert len(rows)==115
    with (HERE/"cpu_schedule_validation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n=[r["native_eligible_guided_forward_count"] for r in rows]
    print(dict(cases=len(n),native_guide_total=sum(n),median=median(n),max=max(n),more_than_one=sum(v>1 for v in n),
               nominal_actual_guide_only_3_total=3*sum(n)))

if __name__=="__main__":
    main()
