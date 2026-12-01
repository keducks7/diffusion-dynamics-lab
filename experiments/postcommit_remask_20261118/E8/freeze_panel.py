"""Freeze the 24-image E8 panel and audit all 100 archived native traces."""
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/'E6'),str(BASE)]
from native import e1, TK, MASK, EOS, ROOT, read, sha, validate_trace

SEED=20261128
CONFIGS=[(64,64,16),(128,128,32),(256,256,64),(64,64,32),(256,256,32)]
PROMPT='Please describe the image in detail.'
IMAGE_DIR=BASE/'sources/images/images'

def save(name,data):
    dest=HERE/name
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if dest.exists() and name in ('panel.json','seal.json'):
        assert dest.read_text()==payload
    else:
        dest.write_text(payload)

def csv_out(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def audit_archives():
    folder=e1.P2/'Vanilla_S32'
    tax=[r for r in csv.DictReader((BASE/'e1_taxonomy.csv').open()) if r['condition']=='Vanilla_S32']
    origins=[json.loads(line) for line in (folder/'native/outputs.jsonl').read_text().splitlines()]
    meta=read(folder/'native/run_meta.json')
    specs=read(e1.REFS)
    refs=specs['conditions']['Vanilla_S32']
    assert len(tax)==len(origins)==len(refs)==100
    assert len({r['image'] for r in tax})==100
    rows=[]
    for row,record,reference in zip(tax,origins,refs,strict=True):
        i=int(row['source_index'])
        p=folder/'traces'/f'{i:03}.json'
        raw=read(p)
        assert sha(p)==reference['trace_sha256']==row['trace_sha256']
        ts,final=validate_trace(raw,row)
        assert final==reference['raw_ids'] and raw['metrics']['text']==record['text']
        assert raw['metrics']['ids']==reference['effective_ids'] and raw['metrics']['ids']==record['ids']
        assert row['image']==record['image']==reference['image']
        assert all(f['g0']==ts[0]['g0'] for f in ts)
        hashes=sha(IMAGE_DIR/row['image'])
        eos=final.index(EOS)
        f=next(f for f in ts if eos in f['positions'])
        assert eos==127 and f['forward']==1 and f['proposed'][f['positions'].index(eos)]==EOS
        text=record['text']
        assert TK.decode(final[:eos],skip_special_tokens=True)==text
        count=sum(w.casefold() not in e1.FUNCTION for w in re.findall(e1.WORD,text))
        rows.append(dict(case=row['case_id'],image_id=int(row['image_id']),image=row['image'],image_sha256=hashes,
            source_index=i,roundtrip=row['roundtrip_exact']=='True',sentence=row['Sentence']=='True',
            baseline_r1=row['R1']=='True',baseline_r2=row['R2']=='True',
            baseline_content_word_count=count,baseline_nfe=len(ts),expanded_prompt_tokens=ts[0]['g0'],
            baseline_ids=final,baseline_text=text,baseline_trace=str(p.relative_to(ROOT)),baseline_trace_sha256=sha(p),
            baseline_eos_pos=eos,baseline_eos_first_top1_forward=1,baseline_eos_commit_forward=f['forward'],
            baseline_eos_probability=f['confidence'][f['positions'].index(eos)],prompt=PROMPT,conv_template='llava_llada'))
    return rows,meta

def main():
    a=read(BASE/'E5-A/input.json')
    rows,meta=audit_archives()
    print('native metadata',meta)
    assert meta['protocol']['prompt']==PROMPT
    assert all(s['prompt']==PROMPT for s in a['states'].values())
    valid=[r for r in rows if r['sentence'] and r['roundtrip']]
    negative=[r for r in rows if not r['sentence']]
    assert len(valid)>0
    pool=[r for r in negative if r['roundtrip']]
    panel=[]
    for r in valid:
        panel.append(dict(r,group='sentence_positive',match_case=None))
    for i in range(12):
        r=valid[i%len(valid)]
        match=min(pool,key=lambda x:(abs(x['expanded_prompt_tokens']-r['expanded_prompt_tokens']),
                  abs(x['baseline_content_word_count']-r['baseline_content_word_count']),
                  abs(int(x['baseline_r1'])-int(r['baseline_r1']))+abs(int(x['baseline_r2'])-int(r['baseline_r2'])),
                  x['image_id']))
        pool.remove(match)
        panel.append(dict(match,group='matched_negative',match_case=r['case'],
            match_content_word_gap=abs(r['baseline_content_word_count']-match['baseline_content_word_count']),
            match_prompt_token_gap=abs(r['expanded_prompt_tokens']-match['expanded_prompt_tokens'])))
    used={r['image_id'] for r in panel}
    pool=[r for r in negative if r['image_id'] not in used]
    for r in random.Random(SEED).sample(pool,24-len(panel)):
        panel.append(dict(r,group='random_negative',match_case=None))
    assert len({r['image_id'] for r in panel})==24
    for i,r in enumerate(panel):
        r.update(panel_index=i,shard=i%2,selection_seed=SEED)
    c=[dict(L=l,B=b,S=s,quota=l//s,mode=('shared_baseline' if l==128 else 'fixed_quota4' if l//s==4 else 'fixed_forward32'),
            archived_only=l==128,expected_samples=24) for l,b,s in CONFIGS]
    lock=a['source_lock']
    plan=dict(panel=panel,configs=c,seed=0,selection_seed=SEED,prompt=PROMPT,tokenizer_sha256=sha(e1.TOKENIZER),
         selection_rule='All exact-roundtrip archived sentence positives. Twelve unique exact-roundtrip negatives in round-robin positive order, minimize prompt geometry then content-word count gap then R1/R2 status gap then numeric image id. Seeded random sample from all remaining sentence negatives.',
         environment=a['expected_environment'],source_lock=lock,
         excluded_sentence_positives=[r['case'] for r in rows if r['sentence'] and not r['roundtrip']],
         input_archive_metadata=meta)
    save('panel.json',plan)
    save('seal.json',dict(panel_sha256=sha(HERE/'panel.json')))
    csv_out('e8_frozen_panel.csv',panel)
    csv_out('e8_length_config.csv',c)
    eosrows=[{k:v for k,v in r.items() if k not in ('baseline_ids','baseline_text','baseline_trace')} for r in rows]
    csv_out('archive_eos100.csv',eosrows)
    print('baseline',Counter((r['sentence'],r['roundtrip']) for r in rows),'panel',Counter(x['group'] for x in panel))

if __name__=='__main__':
    main()
