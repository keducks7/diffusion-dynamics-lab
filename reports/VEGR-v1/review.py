"""Summarize reviewed local outcomes and preserve the full-output diagnostics."""
import csv
import json
import re
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'EXP13-A'))
from build import content_metrics

def strict_r3(text):
    sentences=[]
    for m in re.finditer(r'[^.!?。！？\n\r]+',text):
        terminal=re.match(r'[.!?。！？]+',text[m.end():])
        words=tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*",m.group().casefold()))
        if terminal and not terminal.group().startswith('...') and len(words)>=4:
            sentences.append(words)
    return len(set(sentences))<len(sentences) if len(sentences)>=2 else None

notes=json.loads((H/'quality_notes.json').read_text())
rows=[]
for phase in ('ab','auto'):
    file=H/'evidence'/f'{phase}_results.jsonl'
    if not file.exists():continue
    original={v['case']['image_id']:v['case']['native_text'] for v in json.loads((H/f'freeze_{phase}.json').read_text())['rows']}
    metrics={(int(r['image_id']),r['arm']):r for r in csv.DictReader((H/f'{phase}_metrics.csv').open())}
    for row in map(json.loads,file.read_text().splitlines()):
        i,arm=row['image_id'],row['arm']
        exact=row['text']==original[i]
        q=notes.get(f'{i}:{arm}')
        if q is None and exact:
            q=['NO','NO','YES','NO_CHANGE','全文恢复原生，沿用此前图文核对。']
        if not q:raise ValueError((i,arm))
        cm=content_metrics(row['text'])
        m=metrics[i,arm]
        rows.append(dict(phase=phase,image_id=i,arm=arm,forced_n=m['anchor_count'],anchor_ratio=m['anchor_ratio'],
                         target_complete_hit=q[0],valid_local_edit=q[1],target_semantic_recovery=q[2],
                         new_fact_issue=q[3],note=q[4],R1=cm['R1'],R2=cm['R2'],
                         strict_R3=strict_r3(row['text']),native_R3=strict_r3(original[i]),eot=m['eot'],body_masks=m['body_masks'],
                         exact_native_text=exact,target=row['target_text']))
with (H/'quality_review.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Reviewed',len(rows))
