"""Create the EXP16 panel from sealed EXP15 artifacts without reading Oracle answers for question generation."""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK
source=R/'EXP15/frozen_dev.json'
panel=json.loads(source.read_text())['cases']
# Generic categories detected in visible clauses alone. Questions contain no answer words.
ENTITIES=re.compile(r'\b(lamp|bookcase|bookshelf|chair|pizza dough|pizza|tray|cutting board|toppings|countertop)\b',re.I)
PAIR_ENTITIES=re.compile(r'\b(two|both|pair of)\s+(?:pieces of )?(pizza dough|pizzas|pies)\b',re.I)
COLORS=r'(?:red|orange|yellow|green|blue|white|black|cream|brown|golden)'
for c in panel:
    context=' '.join(r['text'] for r in c['visible_clauses'])
    all_entities=list(dict.fromkeys(m.group().lower() for m in ENTITIES.finditer(context)))
    assert all_entities
    entity=all_entities[0]
    pairs=PAIR_ENTITIES.search(context)
    uncovered=[name for name in all_entities if not re.search(rf'\b{COLORS}(?:[-\w]+)?(?: \w+){{0,2}} {re.escape(name)}\b|\b{re.escape(name)}\b (?:is|are) {COLORS}\b',context,re.I)]
    target=uncovered[0] if uncovered else entity
    q_b=f'What is the visible color of the {entity}? Answer in one short sentence, or say uncertain.'
    if pairs:
        q_c=f'How do the visible toppings differ across the two {pairs.group(2)} pieces? Describe only the difference you can see.'
    elif set(all_entities)&{'pizza','pizza dough','toppings'}:
        q_c='What visible color or pattern can you see among the toppings? Describe the appearance without guessing ingredients.'
    else:
        q_c=f'What visible attribute of the {target} is absent from the description? State one observation, or say uncertain.'
    c['a_questions']={'B':q_b,'C':q_c}
    c['question_entities']=all_entities
    native=c['native_text']
    span=c['positions']['D']
    e=TOK.encode(native,add_special_tokens=False)
    lo,hi=e.offsets[span[0]][0],e.offsets[span[-1]][1]
    assert native[lo:hi].strip()==c['sentence'].strip(),(c['image_id'],native[lo:hi],c['sentence'])
    c['native_span_chars']=[lo,hi]
    c['initial_token_span_ids']=e.ids[span[0]:span[-1]+1]
    c['prefix'],c['suffix']=native[:lo],native[hi:]
    assert c['prefix']+native[lo:hi]+c['suffix']==native
frozen=dict(cases=panel,source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
            questions_rule='Entity/color and relational coverage templates derive only from visible clauses, with shared lexical rules.',
            configuration='L256/B32/S256 threshold .90 temp0; independent QA/edit windows are new conditions.')
(HERE/'frozen_dev.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
for c in panel:print(c['image_id'],c['a_questions'],c['native_span_chars'])
