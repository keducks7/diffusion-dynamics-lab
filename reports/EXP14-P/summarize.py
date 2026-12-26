"""Generate factual review queues and objective summaries without guessing labels."""
import argparse,csv,json,sys
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import content_metrics, signature
p=argparse.ArgumentParser()
p.add_argument('inputs',nargs='+',type=Path)
a=p.parse_args()
cases={r['image_id']:r for r in json.loads((HERE/'frozen_panel.json').read_text())['cases']}
rows=[]
for path in a.inputs:
    with path.open() as f:
        for l in f:
            rows.append(json.loads(l))
metrics=[]; review=[]; pools=defaultdict(list)
for r in rows:
    i=r['image_id']; case=cases[i]; text=r.get('text')
    row_id=f'{i}:{r["phase"]}:{r["arm"]}:{r.get("condition","")}:{r.get("seed","")}'
    usable=r['status'] in ('MEASURED','ARCHIVE_NATIVE','OFFLINE_REVIEW_CANDIDATE')
    cm=content_metrics(text) if text and usable else {}
    new=dict(row_id=row_id,image_id=i,split=case['split'],stratum=case['stratum'],phase=r['phase'],arm=r['arm'],
             status=r['status'],condition=r.get('condition'),seed=r.get('seed'),nfe=r['nfe'],total_nfe=r.get('total_nfe'),
             latency_s=r.get('latency_s'),total_latency_s=r.get('total_latency_s'),memory_mib=r.get('peak_reserved_mib'),
             eot=r.get('eot'),visible_tokens=r.get('visible_tokens'),mask_count=r.get('mask_count'),R1=cm.get('R1'),
             R2=cm.get('R2'),R3=cm.get('R3'),sentence_ending=bool(text and text.rstrip().endswith(('.','!','?'))),
             exact_native=bool(text==case['native']) if text else None)
    metrics.append(new)
    if text:
        review.append(dict(row_id=row_id,image_id=i,split=case['split'],stratum=case['stratum'],
                           original_text=case['native'],candidate_text=text,
                           reference_facts=json.dumps(sorted({x['fact'] for x in case['truth'] if x['visual_status']=='supported'})),
                           quality_review='INHERIT_NATIVE' if text==case['native'] else 'PENDING_ASSISTANT_OR_HUMAN_REVIEW',
                           redundant_fact_retained='',valid_repair='',fact_retention='',new_supported='',new_unverified='',new_error=''))
    if r['phase']=='p2' and r['arm'] in ('B','C'):
        pools[(i,r['arm'])].append((r.get('ids'),text,usable))
diversity=[]
for (i,arm),rr in pools.items():
    complete=[(tuple(ids),signature(text or '')) for ids,text,usable in rr if usable and ids]
    distances=[]
    for (_,x),(_,y) in combinations(complete,2):
        sx,sy=set(x),set(y)
        distances.append(1-len(sx&sy)/max(1,len(sx|sy)))
    diversity.append(dict(image_id=i,split=cases[i]['split'],arm=arm,attempts=len(rr),completed=len(complete),
                          distinct_ids=len({x for x,_ in complete}),mean_word_jaccard_distance=mean(distances) if distances else None,
                          oracle_repair_at_k='PENDING_REVIEW'))
for name,tab in [('gpu_metrics.csv',metrics),('review_queue.csv',review),('candidate_diversity.csv',diversity)]:
    if not tab:continue
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
print(Counter((r['phase'],r['split'],r['arm'],r['status']) for r in metrics))
