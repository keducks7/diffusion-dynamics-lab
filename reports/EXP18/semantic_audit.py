"""Compare repeated factual mentions under the EXP4/EXP17 atomic inventory definition."""
from collections import Counter,defaultdict
import json

from archive import H,R,jl,panel,sentence_spans,write_csv

def counter(data,status):
    return Counter(x.split(':',1)[1] for v in data for x in v if x.startswith(status+':'))

def main():
    origins=panel()
    archive=defaultdict(dict)
    for r in jl(R/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):
        i=r['image_id']
        if i not in origins:
            continue
        arr=archive[i].setdefault(r['context'].strip(),[])
        tag=r['visual_status']+':'+r['fact']
        if tag not in arr:
            arr.append(tag)
    for path in (R/'EXP17/EXP-B/fact_overrides.json',H/'EXP-B/facts.json'):
        if path.exists():
            for i,atoms in json.loads(path.read_text()).items():
                archive[int(i)].update(atoms)
    queue=[]; all_counts=[]; atom_records=[]
    for r in jl(H/'EXP-B/full_outputs.jsonl'):
        i=r['image_id'];arm=r['arm']
        units=[v for _,v in sentence_spans(r['text'])]
        facts=archive[i]
        needed=list(dict.fromkeys(s for s in units if s not in facts))
        for s in needed:
            queue.append(dict(image_id=i,arm=arm,clause=s))
        if needed:
            all_counts.append(dict(image_id=i,arm=arm,status='UNREVIEWED',missing=len(needed)))
            continue
        now=[facts[v] for v in units]
        old=[facts[v] for _,v in sentence_spans(origins[i]['case']['native_text'])]
        supp=counter(now,'supported'); wrong=counter(now,'contradicted'); unk=counter(now,'unverifiable')
        old_s=counter(old,'supported'); old_w=counter(old,'contradicted');old_u=counter(old,'unverifiable')
        counts=supp+wrong
        old_c=old_s+old_w
        n=sum(counts.values())
        repeat=sum(v-1 for v in counts.values())
        native_repeat=sum(v-1 for v in old_c.values())
        all_counts.append(dict(image_id=i,arm=arm,status='REVIEWED',missing=0,determinate_mentions=n,
                               redundant_mentions=repeat,native_redundant_mentions=native_repeat,
                               delta_redundant_mentions=repeat-native_repeat,redundancy_rate=repeat/n if n else None,
                               unique_supported=len(supp),original_supported=len(old_s),retained_supported=len(supp.keys()&old_s.keys()),
                               new_supported=sorted(supp.keys()-old_s.keys()),lost_supported=sorted(old_s.keys()-supp.keys()),
                               new_errors=sorted(wrong.keys()-old_w.keys()),new_unverifiable=sorted(unk.keys()-old_u.keys())))
        for j,(s,a) in enumerate(zip(units,now,strict=True)):
            atom_records.append(dict(image_id=i,arm=arm,clause_index=j,clause=s,atoms=a))
    write_csv(H/'EXP-B/semantic_counts.csv',all_counts)
    if queue:
        write_csv(H/'EXP-B/review_new_clauses.csv',queue)
    else:
        (H/'EXP-B/review_new_clauses.csv').write_text('image_id,arm,clause\n')
    (H/'EXP-B/atomic_mentions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in atom_records))

if __name__=='__main__':
    main()
