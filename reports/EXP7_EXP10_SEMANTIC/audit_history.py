"""Rescore complete historical outputs using the exact EXP4 lexical rule."""
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BACKUP=ROOT/'server22938_backup_20261107/payload'
sys.path[:0]=[str(ROOT/'experiments/p4'),str(BACKUP/'dLLM-dVLM-Phenomena/eval')]
from analyze_editing import content_metrics
import repeat_metrics

sentence=re.compile(r'[^.!?。！？\n\r]+')
terminal=re.compile(r'[.!?。！？]+')
word=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")

def lines(path):
    with path.open() as stream:
        return [json.loads(s) for s in stream if s.strip()]

def image_name(row):
    return Path(row['image']).name

def sentence_signatures(text):
    for fragment in sentence.finditer(text):
        ending=terminal.match(text,fragment.end())
        words=tuple(w.casefold() for w in word.findall(fragment.group()))
        if ending and len(words)>=4 and (len(ending.group())<3 or set(ending.group())!={'.'}):
            yield words

def csv_write(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

history=BACKUP/'cota-22938/results/baselines'
final=lines(HERE/'archive/final500_L512.jsonl')
panel_seed=json.loads((BACKUP/'dLLM-dVLM-Phenomena/data/coco500_seed42.json').read_text())['files']
panel_final=[image_name(r) for r in final[0]['rows']]
groups=[]
excluded=[]
for baseline in sorted(history.iterdir()):
    if not re.fullmatch(r'L\d+_B\d+_(vanilla|cache)',baseline.name) or not (baseline/'outputs.jsonl').exists():
        continue
    path=baseline/'outputs.jsonl'
    if baseline.name=='L128_B32_vanilla':
        path=history/'attempts/L128_B32_vanilla_recovery_v2/combined500/outputs.jsonl'
    rows=lines(path)
    if len(rows)!=500 or not (path.parent/'summary.json').exists():
        excluded.append(dict(config=baseline.name,rows=len(rows),reason='No complete 500-row result'))
        continue
    protocol=json.loads((path.parent/'summary.json').read_text())['config']['protocol']
    groups.append((baseline.name,'seed42',panel_seed,rows,protocol['steps'],str(path.relative_to(ROOT)),hashlib.sha256(path.read_bytes()).hexdigest()))
for name, relative in [
    ('L64_B64_vanilla_full500','full500/L64/baseline'),
    ('L128_B16_vanilla_remaining','remaining/block_16_baseline'),
]:
    path=history.parent/relative/'outputs.jsonl'
    rows=lines(path)
    names=[image_name(r) for r in rows]
    assert len(rows)==500 and len(set(names))==500
    panel='seed42' if names==panel_seed else 'final500' if names==panel_final else 'original_archive_order'
    protocol=json.loads((path.parent/'summary.json').read_text())['config']['protocol']
    groups.append((name,panel,names,rows,protocol['steps'],str(path.relative_to(ROOT)),hashlib.sha256(path.read_bytes()).hexdigest()))
for group in final:
    arm=group['marker']['arm']
    groups.append((f'L512_B512_{arm}','final500',panel_final,group['rows'],512,group['marker']['output'],None))
summary=[]
positives=[]
for config,panel,expected,rows,steps,source,digest in groups:
    names=[image_name(r) for r in rows]
    assert len(names)==len(set(names))==500 and names==expected,(config,names[:2],expected[:2])
    token_metrics=[]; raw=[]; valid1=[]; valid2=[]; valid3=[]; lengths=[]; nfe=[]
    for row in rows:
        ids=row['ids']
        assert isinstance(ids,list) and all(type(t)==int and t>=0 for t in ids)
        trimmed=repeat_metrics.trim_at_eot(ids,126348)
        token_metrics.append(repeat_metrics.sample_metrics(ids,126348))
        raw.append(any(a==b for a,b in zip(trimmed,trimmed[1:])))
        lengths.append(len(trimmed))
        if type(row.get('nfe')) is int and row['nfe']>0:
            nfe.append(row['nfe'])
        text=row['text']
        lex=content_metrics(text)
        if lex['content_words']:
            valid1.append(bool(lex['R1']))
            valid2.append(bool(lex['R2']))
        sig=list(sentence_signatures(text))
        if len(sig)>=2:
            valid3.append(len(set(sig))<len(sig))
        if '_vanilla' in config.lower() and (lex['R1'] or lex['R2']):
            positives.append(dict(config=config,panel=panel,image=image_name(row),R1=bool(lex['R1']),R2=bool(lex['R2']),text=text,ids=ids))
    m=repeat_metrics.aggregate(token_metrics)
    summary.append(dict(config=config,panel=panel,steps=steps,n=len(rows),raw_adjacent_positive=sum(raw),layout_srr_pct=100*m['SRR'],
                        layout_arr_pct=m['ARR_mean_pct'],r1=sum(valid1),r1_n=len(valid1),r2=sum(valid2),r2_n=len(valid2),
                        r3=sum(valid3),r3_n=len(valid3),r3_out_of_all=sum(valid3)/len(rows),effective_length=mean(lengths),
                        nfe_n=len(nfe),nfe_mean=mean(nfe) if nfe else '',raw_source=source,source_sha256=digest))
csv_write(HERE/'exp8/history.csv',summary)
(HERE/'exp8/vanilla_positives.json').write_text(json.dumps(positives,ensure_ascii=False,indent=1))
(HERE/'exp8/excluded.json').write_text(json.dumps(excluded,indent=1))
with gzip.open(ROOT/'reports/EXP4_EXP6_COCO100/paths.jsonl.gz','rt') as stream:
    main_ids={int(json.loads(s)['image_id']) for s in stream}
candidate=[name for name in panel_final if int(re.search(r'(\d+)\.jpg$',name).group(1)) not in main_ids]
frozen=sorted(candidate,key=lambda x:hashlib.sha256(('EXP8B-20261214:'+x).encode()).hexdigest())[:50]
assert len(frozen)==50 and len(set(frozen))==50
(HERE/'exp8/frozen50.json').write_text(json.dumps(dict(cohort='final500',rule='Rank SHA256 of EXP8B-20261214: plus filename, excluding EXP4 image IDs',images=frozen),indent=1))
print(len(summary),'complete groups;',len(positives),'Vanilla positives;',len(excluded),'incomplete groups')
