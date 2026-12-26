"""Score current observed candidate text against only original oracle-labelled clauses."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import spacy

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import MASK,TOK,rows
from score import Encoder,atomic,chunks,proposition_match

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path)
    a=p.parse_args()
    start=perf_counter()
    plan={r['key']:r for r in json.loads((H/'EXP-A-Span-Audit/frozen_panel.json').read_text())['rows'] if r['status']=='ELIGIBLE'}
    n={r['image_id']:r for r in rows(R/'EXP13-A/native_projection.jsonl.gz')}
    pack=[]
    selected={}
    for key,r in plan.items():
        src=n[r['image_id']]
        before=r['selected']['frame']
        d=src['frames'][before-1]
        # No terminal or edited witness is read as scoring input.
        selected[key]=dict(positive=' '.join(x['phrase'] for x in r['pos_evidence']).strip().rstrip('.')+'.',
                           negative=' '.join(x['phrase'] for x in r['neg_evidence']).strip().rstrip('.')+'.')
        vs=[d['virtual'][j] for j in r['scope']]
        has_mask=any(r['selected']['before'][j]==MASK for j in r['scope'])
        pack.append(dict(key=key,arm='Native',stage='FROZEN_NATIVE_VIRTUAL' if has_mask else 'FROZEN_NATIVE_COMMITTED',
                         text=TOK.decode(vs,skip_special_tokens=False),candidate_actual_complete=False))
    if a.runs:
        for r in rows(a.runs):
            if r['record']!='continuation':
                continue
            key=r['key']
            arm=r['arm']
            assert key in plan
            if r['trace']:
                frames=[r['trace'][0]]
                if r['trace'][-1]['forward']!=frames[0]['forward']:
                    frames.append(r['trace'][-1])
                for q in frames:
                    pack.append(dict(key=key,arm=arm,stage=f'VIRTUAL_F{q["forward"]}',
                                     text=TOK.decode(q['virtual_target'],skip_special_tokens=False),candidate_actual_complete=False))
            # Stopped body MASK branches are not completed candidates.
            if r['status']=='COMPLETE':
                pack.append(dict(key=key,arm=arm,stage='ACTUAL_FINAL_TARGET',text=r['target_text'],
                                 candidate_actual_complete=True))
    embedding=Encoder('embedding')
    nli=Encoder('nli')
    parser=spacy.load('en_core_web_sm',disable=['ner'])
    unique=list(dict.fromkeys([r['text'] for r in pack]+[x for p in selected.values() for x in p.values()]))
    z={}
    for batch in chunks(unique,48):
        z.update(zip(batch,embedding.infer(batch),strict=True))
    props={s:atomic(d) for s,d in zip(unique,parser.pipe(unique,batch_size=64),strict=True)}
    directed=[]
    for r in pack:
        v=selected[r['key']]
        directed.extend((r['text'],v[x]) for x in ('positive','negative'))
    pairs=list(dict.fromkeys(directed))
    scores={}
    for batch in chunks(pairs,40):
        scores.update(zip(batch,nli.infer(batch),strict=True))
    out=[]
    for r in pack:
        t=r['text']
        v=selected[r['key']]
        row=dict(r)
        plausible=bool(re.search(r'[.!?]\s*$',t.strip())) and '<|' not in t
        row['surface_complete']=plausible
        for kind,claim in v.items():
            row[kind+'_oracle_evidence_from_original']=claim
            words=set(re.findall(r"\b\w+\b",claim.casefold()))
            seen=set(re.findall(r"\b\w+\b",t.casefold()))
            row[kind+'_token_overlap']=len(seen&words)/len(words) if words else 0
            row[kind+'_entailment']=float(scores[t,claim])
            row[kind+'_embedding']=float(np.clip(z[t]@z[claim],0,1))
            row[kind+'_atomic']=proposition_match(props[t],props[claim])
        row['M1_positive_minus_negative']=row['positive_embedding']-row['negative_embedding']
        row['M0_positive_minus_negative']=row['positive_token_overlap']-row['negative_token_overlap']
        row['M2_positive_minus_negative']=row['positive_entailment']-row['negative_entailment']
        row['M3_positive_minus_negative']=row['positive_atomic']-row['negative_atomic']
        row['M4_mean_delta']=sum(row[k+'_positive_minus_negative'] for k in ('M1','M2','M3'))/3
        row['visual_verification']='NOT_RUN'
        out.append(row)
    path=H/'EXP-C-Semantic-Verification'
    with (path/'candidate_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    (path/'cost.json').write_text(json.dumps(dict(records=len(out),actual_complete=sum(r['candidate_actual_complete'] for r in out),
                                                  embedding_inputs=len(unique),directed_nli_pairs=len(pairs),
                                                  CPU_s=perf_counter()-start,new_lladav_forward=0),indent=2)+'\n')

if __name__=='__main__':
    main()
