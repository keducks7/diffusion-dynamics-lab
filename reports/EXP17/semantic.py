"""Keep existing fact codes for unchanged clauses and annotate changed clauses explicitly."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
ARCH=H.parent/'EXP4_EXP6_COCO100'
TARGET={131019:'field.has.grass',181446:'fridge.state.open',394199:'motorcycle.has.mirror',504977:'woman.sits.bench'}
NEW={131019:'foreground.zebra.head.lowered',181446:'person.wears.glasses',
     394199:'woman.wears.glasses',504977:'bench.space.beside.woman.empty'}

def rows(path):
    with path.open() as stream:
        return [json.loads(x) for x in stream if x.strip()]

def clauses(text):
    return [s.strip() for s in re.findall(r'[^.!?\n\r]+(?:[.!?]+|(?=\r|\n|$))',text) if s.strip()]

def write(path,items,fields):
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        w.writerows(items)

def total(segments):
    tags=[x.split(':',1) for _,xx in segments for x in xx]
    supported=Counter(code for status,code in tags if status=='supported')
    deduct=Counter(code for status,code in tags if status=='contradicted')
    unresolved=Counter(code for status,code in tags if status=='unverifiable')
    denominator=sum(supported.values())+sum(deduct.values())
    repeated=sum(v-1 for v in supported.values())+sum(v-1 for v in deduct.values())
    return supported,deduct,unresolved,denominator,repeated

def main():
    native={r['image_id']:r for r in json.loads((ARCH/'review_text_index.json').read_text()) if r['image_id'] in TARGET}
    inv=defaultdict(dict)
    for r in rows(ARCH/'atomic_mentions.jsonl'):
        i=r['image_id']
        if i in TARGET:
            label=r['visual_status']+':'+r['fact']
            inv[i].setdefault(r['context'].strip(),[])
            if label not in inv[i][r['context'].strip()]:
                inv[i][r['context'].strip()].append(label)
    original={}
    for i,r in native.items():
        seq=clauses(r['text'])
        assert seq==[v.strip() for v in r['sent']],i
        original[i]=total([(v,inv[i][v]) for v in seq])
    extra=json.loads((H/'EXP-B/fact_overrides.json').read_text())
    for i,segments in extra.items():
        inv[int(i)].update(segments)
    summaries=[];queue=[];mentions=[]
    for r in rows(H/'EXP-B/full_outputs.jsonl'):
        i=r['image_id']; arm=r['arm']
        seq=clauses(r['text'])
        seen=[(s,inv[i][s]) for s in seq if s in inv[i]]
        holes=[(j,s) for j,s in enumerate(seq) if s not in inv[i]]
        for j,s in holes:
            queue.append(dict(image_id=i,arm=arm,sentence_index=j,sentence=s))
        if holes:
            summaries.append(dict(image_id=i,arm=arm,status='UNREVIEWED_NEW_CLAUSE',unreviewed_clauses=len(holes)))
            continue
        counts,errors,unverified,den,num=total(seen)
        o,oe,ou,od,on=original[i]
        summaries.append(dict(image_id=i,arm=arm,status='COMPLETE_CLAUSE_INVENTORY',unreviewed_clauses=0,
                              explicit_repeated_target_mentions=counts[TARGET[i]],old_target_mentions=o[TARGET[i]],
                              added_target_fact_mentions=counts[NEW[i]],determinate_mentions=den,redundant_mentions=num,
                              semantic_redundancy=num/den if den else None,
                              delta_determinate_redundancy=(num/den-on/od) if den and od else None,
                              supported_distinct=len(counts),retained_supported=len(counts.keys()&o.keys()),
                              native_supported=len(o),new_supported_codes=' | '.join(sorted(counts.keys()-o.keys())),
                              lost_supported_codes=' | '.join(sorted(o.keys()-counts.keys())),
                              new_errors_codes=' | '.join(sorted(errors.keys()-oe.keys())),
                              new_unverifiable_codes=' | '.join(sorted(unverified.keys()-ou.keys()))))
        for j,(s,atoms) in enumerate(seen):
            for atom in atoms:mentions.append(dict(image_id=i,arm=arm,sentence_index=j,sentence=s,atom=atom))
    write(H/'EXP-B/semantic_inventory_metrics.csv',summaries,list(dict.fromkeys(k for r in summaries for k in r)))
    write(H/'EXP-B/unreviewed_clauses.csv',queue,['image_id','arm','sentence_index','sentence'])
    (H/'EXP-B/atomic_mentions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in mentions))

if __name__=='__main__':
    main()
