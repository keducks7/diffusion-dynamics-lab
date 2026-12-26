"""Audit equal-size contiguous ordinary controls for each isolated reference."""
import json,sys
from itertools import product
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import TOK,rows,aligned_annotations
states=json.loads((HERE/'context_screen.json').read_text())
native={r['image_id']:r for r in rows(HERE.parent/'EXP13-A/native_projection.jsonl.gz')}
atoms=[r for r in rows(HERE.parent/'EXP4_EXP6_COCO100/atomic_mentions.jsonl')]
for s in states:
 if len(s['visible_references'])<2:continue
 c=s['case']; i=c['image_id']; p=native[i]
 done={j for f in p['frames'][:c['frame']-1] for j,_ in f['writes']}
 refids={j for sp in s['visible_references'] for j in sp}
 private=set(c['target_span'])
 doc=aligned_annotations(p,[a for a in atoms if a['image_id']==i])
 full=TOK.encode(p['text'],add_special_tokens=False)
 opts=[]
 for ref in s['visible_references']:
    n=len(ref); found=[]
    for positions,facts in doc.items():
        if not set(positions)<=done or set(positions)&(private|refids):continue
        if any(a['fact'] in s['confirmed_fact_keys'] for a in facts):continue
        if not any(a['visual_status']=='supported' for a in facts):continue
        for start in range(len(positions)-n+1):
            region=list(positions[start:start+n])
            j,k=region[0],region[-1]
            lo,hi=full.offsets[j][0],full.offsets[k][1]
            if lo>0 and p['text'][lo].isalnum() and p['text'][lo-1].isalnum():continue
            if hi<len(p['text']) and p['text'][hi-1].isalnum() and p['text'][hi].isalnum():continue
            tokens=[p['ids'][q] for q in region]
            text=TOK.decode(tokens,skip_special_tokens=False)
            if TOK.encode(text,add_special_tokens=False).ids!=tokens:continue
            found.append((sum(abs(a-b) for a,b in zip(region,ref)),region,text))
    opts.append(sorted(found))
 matched=[]
 if all(opts):
    proposals=[x for x in product(*opts) if len({j for _,js,_ in x for j in js})==sum(len(js) for _,js,_ in x)]
    if proposals:matched=min(proposals,key=lambda x:sum(z[0] for z in x))
 if matched:
    s['ordinary_matched_windows']=[x[1] for x in matched]
    s['ordinary_matched_texts']=[x[2] for x in matched]
    s['status']='MATCHED_TOKEN_WINDOWS'
(HERE/'context_control_panel.json').write_text(json.dumps(states,indent=2))
print([(r['image_id'],r['status'],r.get('ordinary_matched_texts')) for r in states])
