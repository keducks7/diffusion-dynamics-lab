"""Read-only proposition rules on archived candidate text; no native logits are changed."""
from collections import Counter
import json
import re
from time import perf_counter

from archive import H,jl,write_csv

def main():
    t=perf_counter()
    slots=json.loads((H/'EXP-C/fact_slots.json').read_text())
    all_rows=jl(H/'EXP-C/virtual_candidates.jsonl')
    rows=[]
    for r in all_rows:
        slot=slots[str(r['image_id'])]
        text=' '.join(r['target_text'].casefold().split())
        p=re.search(slot['positive_pattern'],text)
        n=re.search(slot['negative_pattern'],text)
        c=re.search(slot['context_pattern'],text)
        # Score at proposition level. Shared entity/attribute mentions alone have no penalty.
        category='MIXED_PROPOSITIONS' if p and n else 'POSITIVE' if p else 'NEGATIVE' if n else 'ABSTAIN'
        rows.append(dict(r,positive_span=p.span() if p else None,negative_span=n.span() if n else None,
                         context_span=c.span() if c else None,category=category,M0=0,M1=int(bool(p)),
                         M2=-int(bool(n) and not p),M3=int(bool(p))-int(bool(n) and not p)))
    unique={}
    for r in rows:
        key=(r['image_id'],' '.join(r['target_text'].split()).casefold())
        if key not in unique:
            unique[key]=dict(r,observations=0,observed_arms=set())
        unique[key]['observations']+=1
        unique[key]['observed_arms'].add(r['arm'])
    u=list(unique.values())
    for j,r in enumerate(u,1):
        r['candidate_id']=f'V{j:03d}'
        r['observed_arms']=sorted(r['observed_arms'])
    write_csv(H/'EXP-C/proposition_candidates.csv',u)
    (H/'EXP-C/proposition_replay.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    counts=Counter(r['category'] for r in u)
    report=dict(frames=len(rows),unique_image_text_pairs=len(u),counts=counts,
                evaluated_only_legal_current_target_virtual=True,elapsed_seconds=perf_counter()-t,
                GPU_forward=0,online_intervention='NOT_RUN')
    (H/'EXP-C/runtime_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    main()
