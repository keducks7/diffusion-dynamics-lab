"""Match archive-observed repeated and ordinary predicted tokens on current state."""
import csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import spacy
HERE=Path(__file__).resolve().parent
REPORTS=HERE.parent
sys.path.insert(0,str(REPORTS/'EXP13-A'))
from build import TOK, rows, aligned_annotations

INPUT=REPORTS/'EXP13-A'
a2=json.loads((REPORTS/'EXP13-A2/frozen_panel.json').read_text())
development={r['image_id'] for r in a2['cases']}
arch_split=set(json.loads((INPUT/'dataset_split.json').read_text())['test'])
atoms=defaultdict(list)
for a in rows(REPORTS/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):atoms[a['image_id']].append(a)
witness={r['image_id']:r for r in rows(REPORTS/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
formal=json.loads((REPORTS/'resource_changes/server22642_20261212/final_lexical_results/per_image.json').read_text())['block32_threshold_090']
formal={r['image_id']:r['aligned_R3'] for r in formal}
nlp=spacy.load('en_core_web_sm',disable=['ner','parser'])
paired=[]; missing=[]; state_rows={}
for path in rows(INPUT/'native_projection.jsonl.gz'):
    i=path['image_id']
    split='test' if i in arch_split and i not in development else 'dev'
    supported=aligned_annotations(path,atoms[i])
    ids=path['ids']
    aligned=TOK.encode(path['text'],add_special_tokens=False)
    if ids!=aligned.ids:continue
    doc=nlp(path['text'])
    pos=[]
    word_index=[]
    for a,b in aligned.offsets:
        lex={t.pos_ for t in doc if t.idx<b and t.idx+len(t)>a and not t.is_space and not t.is_punct}
        pos.append(next(iter(lex)) if len(lex)==1 else None)
        matching=[t.i for t in doc if t.idx<b and t.idx+len(t)>a and not t.is_space and not t.is_punct]
        word_index.append(matching[0] if len(matching)==1 else None)
    lengths=Counter(x for x in word_index if x is not None)
    mapspan=defaultdict(list)
    def add(kind,js,after=-1,ref=()):
        for j in js:
            if j<len(ids) and pos[j]:
                mapspan[j].append((kind,lengths[word_index[j]],after,tuple(ref),tuple(js)))
    seen=set()
    for pair in formal[i]:
        left=pair['reference']; right=pair['later']
        # The stored "later" is textual. The completion time of the committed reference is checked independently.
        k=tuple(right)
        if k not in seen:
            seen.add(k)
            add('Literal_R3',right,0,left)
    w=witness.get(i,{})
    if w.get('status')=='MEASURED' and not w['formal_R3'] and w['visual']=='supported':
        add('Pure_semantic',w['positions'],w['t_reference'],w['reference'])
    for js,aa in supported.items():
        if aa and all(a['visual_status']=='supported' and a['novelty']=='first' for a in aa):
            add('Novel_supported_sentence',js)
        elif any(a['visual_status']=='necessary' for a in aa) and all(a['visual_status'] in ('necessary','non_visual') for a in aa):
            add('Normal_connective',js)
    writes={j:f['t'] for f in path['frames'] for j,_ in f['writes']}
    candidates=defaultdict(list)
    for f,g in zip(path['frames'],path['frames'][1:]):
        t=f['t']; block=f['block']; eligible=set(f['eligible'])
        if block!=g['block']:continue
        gstats={j for j,_,_ in g['stats']}
        for j,p,entropy in f['stats']:
            if j not in gstats or j>=len(ids) or f['virtual'][j]!=ids[j]:continue
            for key,n,after,ref,span in mapspan.get(j,[]):
                if t<=after or ref and any(writes[k]>=t for k in ref):continue
                candidates[key].append(dict(j=j,t=t,block=block,remaining=len(eligible),p=p,entropy=entropy,pos=pos[j],n=n,
                                            stable=int(f['virtual'][j]==g['virtual'][j]),span=span,reference=ref,anchor_planned=j in {p for p,_ in f['writes']}))
    for group in ('Literal_R3','Pure_semantic'):
        for control in ('Novel_supported_sentence','Normal_connective'):
            opts=[]
            for a in candidates[group]:
                for b in candidates[control]:
                    if a['j']==b['j'] or a['pos']!=b['pos'] or a['block']!=b['block']:continue
                    dt,dm,dp,dl=abs(a['t']-b['t']),abs(a['remaining']-b['remaining']),abs(a['p']-b['p']),abs(a['n']-b['n'])
                    if dt<=4 and dm<=3 and dp<=.08 and dl==0:
                        opts.append(((dt,dm,dp,dl,a['t'],a['j'],b['j']),a,b))
            if not opts:
                missing.append(dict(image_id=i,split=split,group=group,control=control,repeated_rows=len(candidates[group]),ordinary_rows=len(candidates[control]),status='NO_PAIR'))
                continue
            key,a,b=min(opts,key=lambda item:item[0])
            row=dict(image_id=i,split=split,group=group,control=control,dt=key[0],dmask=key[1],dp=key[2],dlength=key[3])
            row.update({prefix+'_'+k:v for prefix,rec in [('repeat',a),('ordinary',b)] for k,v in rec.items()})
            paired.append(row)
def table(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if paired:table('matched_tokens.csv',paired)
table('match_exclusions.csv',missing)
print(Counter((r['split'],r['group'],r['control']) for r in paired))
