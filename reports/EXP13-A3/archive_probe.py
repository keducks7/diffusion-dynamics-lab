"""Extract recorded ranks, margins, and Top-5 values without model replay."""
import gzip,json,sys
from pathlib import Path
keys=json.load(sys.stdin)
for i in sorted({x[0] for x in keys}):
    path=Path(f'run100/groups/block32_threshold_090/measured/block32_threshold_090__{i}.json.gz')
    with gzip.open(path,'rt') as f: doc=json.load(f)
    for k,t,j in keys:
        if k!=i:continue
        p=next(x for x in doc['trace'][t-1]['predictions'] if x['pos']==j)
        future=next(x for x in doc['trace'][t]['predictions'] if x['pos']==j)
        old=p['native_top1']
        print(json.dumps(dict(image_id=i,frame=t,position=j,margin_logit=p['margin_logit'],p=p['p_max'],entropy=p['entropy'],
                              original_top5=p['top_ids'],original_top5_p=p['top_probs'],next_top5=future['top_ids'],
                              old_rank_next=future['top_ids'].index(old)+1 if old in future['top_ids'] else '>5',
                              minimum_logit_decrement_to_tie=p['margin_logit'])))
