"""Reuse EXP13/EXP21 inference for review triage, with no semantic gold inference."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import spacy
from audit import H,R
sys.path.insert(0,str(R/'EXP21'))
from runtime import Encoder,parse_doc,scored_pair,chunks
from score import lexical
from build import TOK,SENTENCE,WORD

def screen(rows):
    parser=spacy.load('en_core_web_sm',disable=['ner'])
    embed=Encoder('embedding')
    nli=Encoder('nli')
    lists=[list(dict.fromkeys(m[0].strip() for m in SENTENCE.finditer(d['text']) if len(WORD.findall(m[0]))>=4)) for d in rows]
    text=list(dict.fromkeys(x for l in lists for x in l))
    atoms={x:parse_doc(doc) for x,doc in zip(text,parser.pipe(text,batch_size=64),strict=True)}
    vectors={}
    for batch in chunks(text,48):
        vectors.update(zip(batch,embed.infer(batch),strict=True))
    shortlist=[]
    for d,sent in zip(rows,lists,strict=True):
        for j,s in enumerate(sent):
            all_pairs=[scored_pair(s,dict(text=ref,j=k),vectors,atoms) for k,ref in enumerate(sent[:j])]
            if not all_pairs:
                continue
            selected=sorted(all_pairs,key=lambda p:-p['emb'])[:2]
            for internal in ('atom','lex'):
                best=max(all_pairs,key=lambda p:p[internal])
                if best not in selected:
                    selected.append(best)
            shortlist.extend((d,j,s,p) for p in selected)
    pairs=list(dict.fromkeys((s,p['ref']['text']) for _,_,s,p in shortlist))
    entail={}
    for batch in chunks(pairs,20):
        result=nli.infer(batch+[(b,a) for a,b in batch])
        entail.update(zip(batch,zip(result[:len(batch)],result[len(batch):],strict=True),strict=True))
    for d,j,s,p in shortlist:
        ref=p['ref']['text']
        pair=tuple(map(float,entail[s,ref]))
        values=[float(p[k]) for k in ('lex','emb','atom')]+[min(pair)]
        yield dict(config=d['config'],image_id=int(d['image_id']),panel=d['panel'],source_sentence=ref,
                   target_sentence=s,source_index=p['ref']['j'],target_index=j,score_M0=values[0],score_M1=values[1],
                   score_M2=values[3],score_M3=values[2],score_M4=sum(values)/4,entailment_pair=pair,
                   semantic_label='PENDING_HUMAN_OR_ASSISTANT_FACT_REVIEW')

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--add-endpoints',action='store_true')
    a=cli.parse_args()
    folder=H/'EXP-F-Semantic-Review'
    with (folder/'review_queue.csv').open() as f:
        items=list(csv.DictReader(f))
    if a.add_endpoints:
        with (H/'EXP-E-Repetition-Metrics/endpoint_results.csv').open() as f:
            wanted={(x['config'],int(x['image_id'])) for x in csv.DictReader(f) if x['panel']=='EXP24_final500' and x['source']=='EXP24_NATIVE'}
        already={(x['config'],int(x['image_id'])) for x in items if x['panel']=='EXP24_final500'}
        from audit import read
        for c,i in sorted(wanted-already):
            d=read(H/'EXP-C-Generation/paths'/c/f'{i}.json.gz')
            items.append(dict(config=c,image_id=i,panel='EXP24_final500',output_status=d['status'],text=d['text']))
    unique=list({(x['config'],int(x['image_id']),x['panel']):x for x in items if x['output_status']=='COMPLETE'}.values())
    with (folder/'detector_candidates.jsonl').open('w') as f:
        for x in screen(unique):
            f.write(json.dumps(x,separators=(',',':'))+'\n')

if __name__=='__main__':
    main()
