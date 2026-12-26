"""Freeze deterministic QA-to-anchor mapping before VEGR-v1 outputs are read."""
import hashlib
import json
import re
import sys
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,BANNED,EOT

# Construction reads EXP16 visible context and raw QA only.
source=R/'EXP16/frozen_dev.json'
qa=R/'EXP16/evidence/A_results.jsonl'
answers={(r['image_id'],r['arm']):r for r in map(json.loads,qa.read_text().splitlines())}
choices=[
    (r'\blamp\b',r'\b(?:has|with) (?:a )?(yellow|white|blue|red|green|black|cream|orange|purple) shade\b', 'B',
     lambda m:(f'The lamp has a {m[1].lower()} shade.',('lamp',f'{m[1].lower()} shade'))),
    (r'\b(?:two|both) (?:pieces of )?(?:pizza dough|pizzas)\b',
     r'\b(shredded) cheese(?: on top)?,? while (?:the second one|the second piece) has (slices of cheese|sliced cheese)',
     'C',lambda m:(f'One base has {m[1].lower()} cheese, while the other has {m[2].lower()}.',(f'{m[1].lower()} cheese',m[2].lower()))),
    (r'\b(?:pizza|toppings)\b',r'\b(red|green|yellow) (?:spots|patches) (?:are visible )?(?:among|between) (?:the )?(?:pale )?(?:melted )?toppings',
     'C',lambda m:(f'{m[1].capitalize()} patches are visible among the toppings.',(f'{m[1].capitalize()} patches','toppings'))),
]
items=[]
records=[]
for c in json.loads(source.read_text())['cases']:
    i=c['image_id']; scope=c['positions']['D']; context=' '.join(v['text'] for v in c['visible_clauses'])
    regex,question,render=next((p,q,f) for entity,p,q,f in choices if re.search(entity,context,re.I))
    native=TOK.encode(c['native_text'],add_special_tokens=False).ids
    arms=[]
    for visual in ('real','blank'):
        a=answers[i,f'{question}_{visual}']
        m=re.search(regex,a['text'],re.I)
        rec=dict(image_id=i,visual=visual,question_arm=f'{question}_{visual}',archived_qa_nfe=a['nfe'],match=m[0] if m else None)
        if m:
            sentence,phrases=render(m)
            norm=lambda s:' '.join(re.findall(r"[a-z]+",s.casefold()))
            if all(norm(phrase) in norm(context) for phrase in phrases):
                rec['status']='ALREADY_EXPRESSED_LEXICAL'
            else:
                during=' '+sentence
                e=TOK.encode(during,add_special_tokens=False)
                positions=[]
                for phrase in phrases:
                    lo=during.index(phrase)
                    hi=lo+len(phrase)
                    indices=[j for j,(x,y) in enumerate(e.offsets) if x<y and x<hi and y>lo]
                    if TOK.decode([e.ids[j] for j in indices],skip_special_tokens=False).strip()!=phrase:
                        indices=[]
                    positions.extend(indices)
                hard={scope[0]+j:e.ids[j] for j in positions}
                rec.update(sentence=sentence,template_tokens=len(e.ids),hard=hard)
                if not hard or len(hard)>=len(scope)/2 or len(e.ids)>len(scope) or set(hard.values())&(BANNED|{EOT}):
                    rec['status']='NOT_FEASIBLE_ALIGNMENT_OR_BUDGET'
                else:
                    rec['status']='ELIGIBLE'; rec['direct_edit']=c['prefix']+during+c['suffix']
                    rec['direct_edit_span_len']=len(e.ids)
                    arms.append(dict(arm=f'auto_{visual}',hard=hard,origin=f'raw_EXP16_{question}_{visual}'))
                    if visual=='real':
                        arms.append(dict(arm='auto_old_matched',hard={j:native[j] for j in hard},origin='existing_fact_same_slots'))
        else:
            rec['status']='NO_PARSED_FACT'
        records.append(rec)
    if arms:
        items.append(dict(case=c,arms=arms,old_ids=[native[j] for j in scope]))
# The Oracle IDs below are logging-only counterfactual probes used by the shared
# VEGR-v0 engine. Use the native IDs instead to avoid reading any Oracle data.
for item in items:item['oracle_ids']=item['old_ids']
(H/'freeze_auto.json').write_text(json.dumps(dict(rows=items,policy=dict(soft_lambda_nats=0,soft_forward_limit=0),
            source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
            qa_sha=hashlib.sha256(qa.read_bytes()).hexdigest()),ensure_ascii=False,indent=2)+'\n')
(H/'auto_construction.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
for r in records:print({k:v for k,v in r.items() if k!='direct_edit'})
