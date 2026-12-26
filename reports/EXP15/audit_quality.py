"""Pair previously reviewed remasking and rewrite branches against native."""
import csv
import json
import re
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'EXP15'
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
CLAUSE=re.compile(r'[^.!?。！？\n\r]+')
STOP=re.compile(r'[.!?。！？]+')

def csv_rows(path, delimiter=','):
    with path.open() as f:return list(csv.DictReader(f,delimiter=delimiter))

def rows(path):
    with path.open() as f:return [json.loads(line) for line in f if line.strip()]

def r3(text):
    sentences=[]
    for m in CLAUSE.finditer(text):
        stop=STOP.match(text,m.end())
        words=tuple(WORD.findall(m.group().casefold()))
        if stop and len(words)>=4 and not stop.group().startswith('...'):
            sentences.append(words)
    return len(set(sentences))<len(sentences) if len(sentences)>=2 else None

def key(r):
    return ':'.join(str(r.get(k,'')) for k in ('image_id','phase','arm','condition','seed'))

def save(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)

def quality(result,exact):
    if exact:return 'EXACT_RECOVERY'
    return result or 'QUALITY_MISSING'

p1=ROOT/'EXP14-P'
p4=ROOT/'EXP14-P4'
a3=ROOT/'EXP13-A3'
p1_pan={r['image_id']:r for r in json.loads((p1/'frozen_panel.json').read_text())['cases']}
p4_pan={r['image_id']:r for r in json.loads((p4/'frozen_panel.json').read_text())['rows']}
p1_review={r['row_id']:r for r in csv_rows(p1/'fact_quality_review.csv')}
p4_review={r['key']:r for r in csv_rows(p4/'quality_review.csv')}
a3_review={(int(r['image_id']),r['arm'],int(r['hold'])):r for r in csv_rows(a3/'fact_review.csv')}
a3_raw=[]
for name in ('smoke_attempt1','dev_gpu0_attempt1','dev_gpu1_attempt1'):
    a3_raw.extend(rows(a3/'gpu_evidence'/name/'results.jsonl'))

data=[]
def add(source,split,i,arm,run,native,text,exact,verdict,note):
    a,b=r3(native),r3(text)
    data.append(dict(source=source,split=split,image_id=i,arm=arm,run=run,native_r3=a,
                     endpoint_r3=b,r3_transition='MISSING' if None in (a,b) else f'{int(a)}->{int(b)}',
                     exact_ids=exact,quality=quality(verdict,exact),evidence=note))

for r in a3_raw:
    if r.get('status')!='MEASURED' or r['arm']=='A':continue
    i=r['image_id']
    exact=r['ids']==p1_pan[i]['ids']
    rev=a3_review.get((i,r['arm'],r['hold']),{})
    add('EXP13-A3','dev',i,r['arm'],r['hold'],p1_pan[i]['native'],r['text'],exact,
        rev.get('semantic_status'),rev.get('review',''))
for path in sorted((p1/'evidence').glob('*_latest.jsonl')):
    for r in rows(path):
        if r.get('status')!='MEASURED':continue
        i=r['image_id']
        rev=p1_review.get(key(r),{})
        add('EXP14-'+r['phase'].upper(),r['split'],i,r['arm'],r.get('condition','')+':'+str(r.get('seed','')),
            p1_pan[i]['native'],r['text'],r['ids']==p1_pan[i]['ids'],rev.get('verdict'),rev.get('new_unsupported_or_wrong_examples',''))
for path in (p4/'evidence/joint.jsonl',p4/'evidence/single.jsonl'):
    for r in rows(path):
        if r.get('status')!='MEASURED' or r['arm']=='A':continue
        i=r['image_id']
        rev=p4_review.get(f'{i}:{r["arm"]}:{r["variant"]}:{r["seed"]}',{})
        add('EXP14-P4','dev',i,r['arm']+'_'+r['variant'],r['seed'],p4_pan[i]['native_text'],r['text'],
            r['ids']==p4_pan[i]['native_ids'],rev.get('verdict'),rev.get('note',''))

save(OUT/'a_paired_quality.csv',data)
groups=defaultdict(list)
for r in data:groups[r['source'],r['split'],r['arm']].append(r)
summary=[]
for (source,split,arm),rr in sorted(groups.items()):
    transformed=[r for r in rr if r['r3_transition']=='1->0']
    summary.append(dict(source=source,split=split,arm=arm,branches=len(rr),images=len({r['image_id'] for r in rr}),
                        native_r3_positive_images=len({r['image_id'] for r in rr if r['native_r3'] is True}),
                        r3_transitions=json.dumps(Counter(r['r3_transition'] for r in rr)),
                        r3_positive_to_negative_quality=json.dumps(Counter(r['quality'] for r in transformed)),
                        r3_positive_to_negative_images=len({r['image_id'] for r in transformed}),
                        all_quality=json.dumps(Counter(r['quality'] for r in rr))))
save(OUT/'a_quality_summary.csv',summary)
save(OUT/'a_r3_removed_examples.csv',[r for r in data if r['r3_transition']=='1->0'])
