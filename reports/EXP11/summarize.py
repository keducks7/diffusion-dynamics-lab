"""Combine EXP11 raw rows and produce lexical plus reviewed metrics."""
import csv
import json
from collections import Counter
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'experiments/p4'))
from analyze_editing import content_metrics
SENTENCE=re.compile(r'[^.!?。！？\n\r]+')
TERMINAL=re.compile(r'[.!?。！？]+')
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")

def csv_write(name, entries):
    if not entries:
        return
    with (HERE/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(dict.fromkeys(k for r in entries for k in r)))
        w.writeheader()
        w.writerows(entries)

def formal_r3(text):
    signatures=[]
    for m in SENTENCE.finditer(text):
        terminal=TERMINAL.match(text,m.end())
        words=tuple(w.casefold() for w in WORD.findall(m.group()))
        if terminal and len(words)>=4 and (len(terminal.group())<3 or set(terminal.group())!={'.'}):
            signatures.append(words)
    if len(signatures)<2:
        return None
    return sum(n*(n-1)//2 for n in Counter(signatures).values())

cases={c['image_id']:c for c in json.loads((HERE/'experiment_config.json').read_text())['cases']}
verdicts={}
manual=HERE/'verdicts.tsv'
if manual.is_file():
    with manual.open() as stream:
        for v in csv.DictReader(stream,delimiter='\t'):
            verdicts[int(v['image_id']),v['stage'],v['arm'],v['condition']]=v
raw=[];metrics=[];queue=[]
for file in sys.argv[1:]:
    path=Path(file)
    for l in path.open():
        r=json.loads(l)
        if 'arm' not in r:
            continue
        c=cases[r['image_id']]
        condition=r.get('condition','Real')
        stage='Visual' if 'condition' in r else 'Span'
        raw.append(dict(r,stage=stage,condition=condition))
        ident=dict(image_id=r['image_id'],frame=c['frame'],stage=stage,arm=r['arm'],condition=condition,status=r['status'])
        text=r.get('text')
        valid=r['status'] in ('MEASURED','REUSED_IDENTICAL_INPUT')
        lex=content_metrics(text) if valid else {}
        v=verdicts.get((r['image_id'],stage,r['arm'],condition),{})
        metric=dict(**ident,nfe=r.get('nfe'),budget=r.get('budget'),
                    span_tokens=len(r.get('requested_span',[])),remasked=len(r.get('remasked_positions',[])),
                    effective_tokens=r.get('effective_length'),remaining_mask=r.get('remaining_mask'),
                    eos_or_full_window=r.get('eot'),changed=len(r.get('changed_vs_native',[])),
                    changed_outside=len(r.get('changes_outside_span',[])),
                    R1=lex.get('R1'),R2=lex.get('R2'),R3_pairs=formal_r3(text) if valid else None,
                    fact_correctness=v.get('fact_correctness'),semantic_novelty=v.get('semantic_novelty'),
                    semantic_repetition=v.get('semantic_repetition'),visual_grounding=v.get('visual_grounding'),
                    sentence_coherence=v.get('sentence_coherence'),question_relevance=v.get('question_relevance'),
                    hallucination=v.get('hallucination'),span_compatibility=v.get('span_compatibility'),
                    review_note=v.get('note'),generation_s=r.get('generation_s'),
                    visual_prefills=r.get('new_prefills',0),peak_reserved_mib=r.get('peak_reserved_mib'))
        metrics.append(metric)
        if text is not None:
            queue.append(dict(**ident,target=c['review']['uncovered_fact'],reviewer='ASSISTANT_SINGLE' if v else 'PENDING',
                              image=c['image_row']['image'],scope=c['sentence'],generated=text,
                              novel_fact_type='correction' if r['image_id']==397063 else 'visual_detail'))
assert len({(r['stage'],r['image_id'],r['arm'],r['condition']) for r in raw})==len(raw)
with (HERE/'reconstruction_results.jsonl').open('w') as out:
    for r in raw:out.write(json.dumps(r,ensure_ascii=False)+'\n')
csv_write('metrics.csv',metrics)
csv_write('review_queue.csv',queue)
print(len(raw),'rows',Counter(r['status'] for r in raw),sum(r['nfe'] for r in raw),'Forward')
