"""Freeze verified active-block development states and visible fact memory."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import MASK,text_segments,sha

config=R/'EXP12/experiment_config.json'
qualification=R/'EXP12/qualified_selection.json'
dev_ids=(386912,405444,261757)
# Original QA source fields are kept in private review metadata, outside candidate prompts.
qa=json.loads(qualification.read_text())
qualified={r['image_id'] for r in qa['qualified'] if r['qa_correctness']=='CORRECT'}
assert set(dev_ids)<=qualified
assert qa['config_sha256']==sha(config)
frozen=[]; evidence=[]
for c in json.loads(config.read_text())['candidates']:
    i=c['image_id']
    if i not in dev_ids:continue
    before=c['before']
    assert hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()==c['state_sha']
    span=c['positions']['D']
    revoked=[j for j in span if before[j]!=MASK]
    assert revoked==c['remasked']['D'] and revoked
    assert span==list(range(span[0],span[-1]+1))
    assert all(c['block_start']<=j<c['block_end'] for j in span)
    assert c['active_masks']+len(revoked)<=c['block_budget']
    # Reconstruct statements only when every supporting token is visible now.
    _,segments,_=text_segments(tuple(before))
    visible=[]
    for positions,sentence in segments:
        if set(positions)&set(span):continue
        if all(before[j]!=MASK for j in positions):
            visible.append(dict(positions=list(positions),text=sentence))
    assert visible
    memory=[];seen=set()
    for unit in visible:
        text=unit['text'].rstrip('.!?')
        # Conservative syntactic proxy. Unparsed clauses remain in the text condition.
        m=re.search(r"(?i)\b(is|are|has|have|wears?|holds?|stands?|sits?|contains?|shows?|rests?|lies|appears?|features?|includes?)\b",text)
        if not m:continue
        entity=text[:m.start()].strip()
        if not entity:continue
        predicate=text[m.start():].strip()
        role='Action' if re.match(r'(?i)^(wear|hold|stand|sit|rest|lie)',predicate) else 'Attribute'
        loc=re.search(r"(?i)\b(in|on|above|below|at|under|near|behind|beside|across|to the left of|to the right of)\b.+",predicate)
        entry=dict(Entity=entity,Attribute=predicate if role=='Attribute' else '',
                   Action=predicate if role=='Action' else '',Relation=loc.group(0) if loc else '',
                   Location=loc.group(0) if loc else '',source_positions=unit['positions'],source_text=unit['text'])
        sig=(entity.casefold(),predicate.casefold())
        if sig not in seen:
            memory.append(entry);seen.add(sig)
    assert memory
    kept={k:v for k,v in c.items() if k not in ('expected','probe_phrase','question','target_fact','target_quote','reference_quote')}
    frozen.append(dict(**kept,visible_clauses=visible,fact_memory=memory))
    evidence.append(dict(image_id=i,frame=c['frame'],target_roundtrip_len=len(span),
                         revocable=len(revoked),rewrites_capacity=c['block_budget'],
                         visible_complete_clauses=len(visible),fact_memory_entries=len(memory),
                         original_question=c['question'],original_verified_answer=c['expected']))
(HERE/'frozen_dev.json').write_text(json.dumps(dict(cases=frozen,source_sha=sha(config),
     control_scope='EXP12 same D sentence active-block permissions, excluding target span from evidence'),
     ensure_ascii=False,indent=2)+'\n')
with (HERE/'freeze_validation.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(evidence[0]));w.writeheader();w.writerows(evidence)
print([(x['image_id'],len(x['fact_memory']),len(x['visible_clauses'])) for x in frozen])
