"""Screen unused image IDs without reading A3 outcomes."""
import csv,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import spacy
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import TOK, MASK, rows, aligned_annotations
base=HERE.parent/'EXP13-A'
dev={r['image_id'] for r in json.loads((HERE.parent/'EXP13-A2/frozen_panel.json').read_text())['cases']}
test=set(json.loads((base/'dataset_split.json').read_text())['test'])-dev
witness={r['image_id']:r for r in rows(HERE.parent/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
formal={r['image_id']:r['aligned_R3'] for r in json.loads((HERE.parent/'resource_changes/server22642_20261212/final_lexical_results/per_image.json').read_text())['block32_threshold_090']}
atoms=defaultdict(list)
for a in rows(HERE.parent/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atoms[a['image_id']].append(a)
nlp=spacy.load('en_core_web_sm',disable=['parser','ner'])
audit=[];passed=[]
for p in rows(base/'native_projection.jsonl.gz'):
    i=p['image_id']
    if i not in test:continue
    native=p['ids']
    enc=TOK.encode(p['text'],add_special_tokens=False)
    if enc.ids!=native:
        audit.append(dict(image_id=i,status='INVALID_FINAL_ALIGNMENT'))
        continue
    facts=aligned_annotations(p,atoms[i])
    ordinary={j for pos,aa in facts.items() if aa and all(a['visual_status']=='supported' and a['novelty']=='first' for a in aa) for j in pos}
    turns={j:f['t'] for f in p['frames'] for j,_ in f['writes']}
    doc=nlp(p['text'])
    labels=[]
    for a,b in enc.offsets:
        hit=[t for t in doc if t.idx<b and t.idx+len(t)>a and t.is_alpha]
        labels.append((hit[0].i,hit[0].pos_) if len(hit)==1 else (None,None))
    lengths=Counter(k for k,pos in labels if k is not None)
    w=witness.get(i,{})
    candidates=[]
    if w.get('status')=='MEASURED' and not w['formal_R3'] and w['visual']=='supported':
        candidates.append(('Pure_semantic',w['positions'],w['reference']))
    for pair in formal[i]:
        target,ref=pair['later'],pair['reference']
        aa=facts.get(tuple(target),[])
        if aa and all(a['visual_status']=='supported' and a['novelty']=='repeat' for a in aa):
            candidates.append(('Literal_R3',target,ref))
    state=[MASK]*256
    used=Counter()
    found=None
    for f in p['frames']:
        t=f['t']; block=f['block']
        legal=set(f['eligible']); planned={j for j,_ in f['writes']}
        stats={j:v for j,v,_ in f['stats']}
        if len(legal)<=32-used[block] and t>1:
            for kind,target,ref in candidates:
                if any(state[j]==MASK for j in ref) or any(f['virtual'][j]!=native[j] for j in target):continue
                for j in sorted(set(target)&planned):
                    word,pos=labels[j]
                    if pos not in {'NOUN','VERB','ADJ','PROPN','NUM'}:continue
                    possible=[k for k in legal&ordinary-set(target)-set(ref) if f['virtual'][k]==native[k]
                              and labels[k][1]==pos and lengths[labels[k][0]]==lengths[word] and abs(stats[k]-stats[j])<=.08]
                    if not possible:continue
                    k=min(possible,key=lambda a:(abs(stats[a]-stats[j]),abs(a-j),a))
                    found=dict(image_id=i,split='test',kind=kind,frame=t,block=block,prior_block_forwards=used[block],
                               remaining_nominal=(8-block)*32-used[block],source_sha=p['sha'],image_sha=p['image_sha'],
                               state_sha=hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest(),
                               target_span=target,reference_span=ref,target_token_ids=[native[j] for j in target],
                               target_pending=[j],matched={j:k},confidence_difference=abs(stats[k]-stats[j]),
                               active_writable=f['eligible'],native_planned=f['writes'],native_fact_complete_at=max(turns[j] for j in target))
                    break
                if found:break
        if found:break
        used[block]+=1
        for j,v in f['writes']:state[j]=v
    audit.append(dict(image_id=i,status='FROZEN' if found else 'NO_MATCHED_WRITABLE_VERIFIED_STATE' if candidates else 'NO_EXACT_VERIFIED_TARGET'))
    if found:passed.append(found)
with (HERE/'test_screen.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=['image_id','status'])
    out.writeheader();out.writerows(audit)
(HERE/'fresh_test_panel.json').write_text(json.dumps(dict(cases=passed,development_excluded=sorted(dev)),indent=2))
print(Counter(r['status'] for r in audit))
print([(r['image_id'],r['kind'],r['frame']) for r in passed])
