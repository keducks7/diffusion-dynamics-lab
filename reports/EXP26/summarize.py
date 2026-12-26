"""Summarize per-head unchanged-SDPA probes, separately from interventions."""
import csv,json,sys
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'EXP25-B'))
from replay import tables
src=H/'evidence/attempt1_26/raw.jsonl'
with src.open() as f:rows=[json.loads(l) for l in f]
native=[r for r in rows if r.get('phase')=='attention_parity']
assert native and max(x['max_commit_error'] for x in native)<=1e-5
panel=json.loads((H/'evidence/panel26.json').read_text())
meta={r['image_id']:r for r in panel['panel']}
def avg(a):
    x=[v for v in a if v is not None]
    return mean(x) if x else None
head=[];by=defaultdict(list); cf=[];short=[];overlap=[]
for r in rows:
    phase=r.get('phase')
    if phase=='attention':
        case=meta[r['image_id']]
        role='reference' if r['query'] in case['reference'] else 'repeat'
        for h,mass in enumerate(r['mass']):
            a=dict(image_id=r['image_id'],step=r['forward'],query=r['query'],layer=r['layer'],head=h,role=role,
                state=r['state'],visual_mass=mass,entropy=r['visual_entropy'][h],concentration_top5pct=r['top05'][h],
                drift=r['drift'][h] if r['drift'] else None,
                issued_reference_mass=r['region_mass']['reference'][h],ordinary_committed_mass=r['region_mass']['ordinary'][h],
                committed_mass=r['region_mass']['committed'][h],mask_key_mass=r['region_mass']['mask'][h],
                user_prompt_mass=r['region_mass']['prompt'][h])
            text=a['committed_mass']+a['mask_key_mass']+a['user_prompt_mass']
            a['visual_to_listed_text_ratio']=mass/text if text>1e-8 else None
            head.append(a)
            by[a['image_id'],a['step'],role,a['layer']].append(a)
    if phase=='visual_key_identity_overlap':
        overlap.append(dict(image_id=r['image_id'],step=r['step'],reference_step=r['reference_step'],
                            layer=r['layer'],target=r['target'],reference=r['reference'],mean_key_js=avg(r['js'])))
    if phase=='counterfactual':
        scores=r['positions']; params=dict(image_id=r['image_id'],arm=r['arm'],step=r['step'])
        short.append(dict(**params,positions=len(scores),mean_old_p=avg([q['old_p'] for q in scores]),
                          mean_old_rank=avg([q['old_rank'] for q in scores]),mean_js=avg([q['js_vs_real'] for q in scores]),
                          mean_entropy=avg([q['entropy'] for q in scores]),mean_margin=avg([q['margin'] for q in scores]),
                          target_virtual=r['target_virtual'],nfe=r['physical_nfe'],
                          extra_visual_prefill=r['visual_extra_prefill'],latency=r['latency']))
        cf.extend(dict(**params,**q) for q in scores)
tables(H/'attention_head.csv',head)
tables(H/'attention_stage.csv',[dict(image_id=k[0],step=k[1],role=k[2],layer=k[3],head_queries=len(v),
          **{n:avg([a[n] for a in v]) for n in ('visual_mass','entropy','concentration_top5pct','drift',
                'issued_reference_mass','ordinary_committed_mass','visual_to_listed_text_ratio')}) for k,v in sorted(by.items())])
tables(H/'visual_key_overlap.csv',overlap)
tables(H/'counterfactual_positions.csv',cf)
tables(H/'counterfactual_summary.csv',short)
tables(H/'native_parity.csv',[{k:v for k,v in r.items() if k!='visual_keys'} for r in native])
print('parity',len(native),'per_head',len(head),'drift',sum(r['drift'] is not None for r in head),'overlap',len(overlap),'CF',len(short))
