"""Separate trace-grounded label review and offline localization from online inputs."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'EXP13-A'
sys.path.insert(0,str(PRE))
from build import TOK,rows,signature

sample=list(rows(HERE/'review_source.jsonl'))
marks=json.loads((HERE/'review_marks.json').read_text())
protected_quotes=json.loads((HERE/'protected_quotes.json').read_text())
prior={r['candidate_id']:r for r in rows(PRE/'candidate_dataset.jsonl')}
strategies={m:{r['candidate_id']:r for r in csv.DictReader((PRE/f'{m}_{name}_results.csv').open())}
            for m,name in [('M0','lexical'),('M1','embedding'),('M2','nli'),('M3','atomic'),('M4','hybrid')]}
witness={r['image_id']:r for r in rows(HERE.parent/'EXP7_EXP10_SEMANTIC/exp7/retrospective.jsonl')}
paths={r['image_id']:r for r in rows(PRE/'native_projection.jsonl.gz')}
output=[]
for n,s in enumerate(sample):
    cid=s['candidate_id']
    online=prior[cid]
    w=witness.get(s['image_id'],{})
    future=paths[s['image_id']]['ids']
    p=set(w.get('positions') or [])
    q=set(w.get('reference') or [])
    pool=online['reference_pool']
    curr_ids=online['virtual_token_ids']
    linked=bool(p and q and p<=set(s['candidate_positions']) and all(j<len(future) and curr_ids[j]==future[j] for j in p)
                and any(q<=set(r['positions']) for r in pool) and w.get('visual')=='supported')
    selected_ref=json.loads(strategies['M4'][cid]['reference'])
    statement='Unknown'; fate='Unknown'; basis='证据或语义不足，未强制给出正负标签'
    gold=[]; protect=[]; reference=[]
    atoms=s['source_sentence_atoms'] if s['same_ids_at_termination'] else []
    new=[a for a in atoms if a['novelty']=='first' and a['visual_status']=='supported']
    present={a['fact'] for _,rr in s['reference_fact_labels'] for a in rr if a['visual_status']=='supported'}
    redundant=[a for a in atoms if a['novelty']=='repeat' and a['fact'] in present and a['visual_status']=='supported']
    if linked or redundant:
        statement='Mixed Facts' if new or n in marks['mixed_persistent'] else 'Redundant Fact'
        fate='Persistent'
        basis='原历史事实审阅与当前已提交参考对齐'
        if linked:
            gold=sorted(p)
            reference=sorted(q)
    elif n in marks['redundant_persistent'] or n in marks['mixed_persistent']:
        statement='Mixed Facts' if n in marks['mixed_persistent'] else 'Redundant Fact'
        fate='Persistent'
        basis='助手核对当前措辞、互相关联的已提交状态及相同位置终态；语义保留，精确命题边界待核'
        reference=selected_ref['positions']
    elif new and all(a['visual_status'] in ('supported','necessary','non_visual') and a['novelty']!='repeat' for a in atoms):
        statement='Novel Supported Fact'
        fate='Persistent'
        basis='精确整句对齐，至少一条先前审核的有图像支持的新事实'
        if all(a['novelty']=='first' and a['visual_status']=='supported' for a in atoms):protect=s['candidate_positions']
    elif atoms and all(a['visual_status']=='necessary' for a in atoms):
        statement='Necessary Repetition'
        fate='Persistent'
        basis='完整复用历史必要衔接标注'
    elif atoms and all(a['visual_status'] in ('contradicted','unverifiable') for a in atoms):
        statement='Unsupported Fact'
        fate='Persistent'
        basis='完整复用历史无法核实或与图像矛盾的命题'
    elif n in marks['refused_new_fact_claim']:
        basis='当前句与参考存在不同实体、属性或推测；现有证据不足以授予新正确事实标签'
    if str(n) in protected_quotes:
        quote,note=protected_quotes[str(n)]
        chunk=TOK.decode(s['span_ids'],skip_special_tokens=False)
        enc=TOK.encode(chunk,add_special_tokens=False)
        loc=chunk.find(quote)
        local_new=[a for a in s['source_sentence_atoms'] if a['novelty']=='first' and a['visual_status']=='supported' and a['fact'] not in present]
        retained=' '.join(signature(quote)) in ' '.join(signature(s['final_local']))
        if loc>=0 and enc.ids==s['span_ids'] and local_new and retained:
            protect=[j for j,(lo,hi) in zip(s['candidate_positions'],enc.offsets,strict=True)
                     if lo<hi and lo<loc+len(quote) and hi>loc]
            if protect and not gold:
                statement='Novel Supported Fact'
                fate='Persistent'
                basis=note
                new=local_new
    output.append(dict(candidate_id=cid,review_index=n,image_id=s['image_id'],split=s['split'],frame=s['frame'],
                       current_semantics=statement,native_evolution=fate,reviewer='ASSISTANT_ONE_REVIEWER',
                       reason=basis,unknown_reason=('NO_EXACT_OUTCOME_ALIGNMENT' if not s['same_ids_at_termination'] else 'UNREVIEWED_OR_INSUFFICIENT_REFERENCE') if statement=='Unknown' else '',
                       redundant_token_span=json.dumps(gold) if gold else 'MISSING',
                       reference_token_span=json.dumps(reference) if reference else 'MISSING',
                       protected_token_span=json.dumps(protect) if protect else 'MISSING',
                       protected_facts=json.dumps([a['fact'] for a in new]),planned=json.dumps(s['planned']),
                       first_observed_frame=s['first_observed'],native_commit_step=json.dumps(s['native_commit_step'])))
def dump(name,items):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

dump('semantic_review.csv',output)
metric=[]; overview=[]
for m,ds in strategies.items():
    labels=[r for r in output if r['current_semantics']!='Unknown']
    evaluate=[(r['current_semantics'] in ('Redundant Fact','Mixed Facts'),ds[r['candidate_id']]['predicted_class']=='Persistent') for r in labels]
    tp=sum(x and y for x,y in evaluate); fp=sum(not x and y for x,y in evaluate); fn=sum(x and not y for x,y in evaluate)
    for r in output:
        cid=r['candidate_id']
        proposed=set(json.loads(ds[cid]['proposed_active_span']))
        span=set(json.loads(r['redundant_token_span'])) if r['redundant_token_span']!='MISSING' else set()
        protect=set(json.loads(r['protected_token_span'])) if r['protected_token_span']!='MISSING' else set()
        writable=set(prior[cid]['prediction_positions'])
        gold=span&writable
        protect&=writable
        if not gold and not protect:continue
        h=len(proposed&gold)
        metric.append(dict(detector=m,image_id=r['image_id'],candidate_id=cid,true_positive_tokens=h,proposed_tokens=len(proposed),gold_tokens=len(gold),
                           precision=h/len(proposed) if gold and proposed else None,recall=h/len(gold) if gold else None,
                           f1=2*h/(len(gold)+len(proposed)) if gold else None,iou=h/len(gold|proposed) if gold else None,
                           protected_tokens=len(protect),covered_protected_tokens=len(proposed&protect)))
    overview.append(dict(method=m,scope='ALL_STRATIFIED_ANNOTATED_DIAGNOSTIC_ROWS',n=len(labels),positive=tp+fn,
                         tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                         f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,iou=tp/(tp+fp+fn) if tp+fp+fn else None))
dump('sentence_localization.csv',overview)
if metric:dump('fact_localization.csv',metric)
print(Counter((r['current_semantics'],r['native_evolution']) for r in output))
print('Exact fact and protected spans',sum(x['redundant_token_span']!='MISSING' for x in output),sum(x['protected_token_span']!='MISSING' for x in output))
