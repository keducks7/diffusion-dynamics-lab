"""Freeze three legal EXP16 Oracle token grids and sparse semantic units."""
import hashlib
import json
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'EXP13-A'))
from build import TOK, MASK, EOT, BANNED
source=root/'EXP16/frozen_dev.json'
pan=json.loads(source.read_text())['cases']
control={r['image_id']:r for r in json.loads((root/'EXP16/archived_controls.json').read_text())}
plan={
261757:[('Attribute','Red patches'),('Relation','among'),('Entity','toppings')],
386912:[('Attribute','yellow shade'),('Entity','lamp'),('Relation','left edge')],
405444:[('Attribute','looks green'),('Relation','on the left'),('Attribute','red and orange')],
}
rows=[]
for case in pan:
    i=case['image_id']; w=control[i]; span=case['positions']['D']
    src_ids=TOK.encode(case['native_text'],add_special_tokens=False).ids
    encoded=TOK.encode(w['F_text_edited'],add_special_tokens=False)
    assert len(encoded.ids)==len(src_ids) and encoded.ids[:span[0]]==src_ids[:span[0]] and encoded.ids[span[-1]+1:]==src_ids[span[-1]+1:]
    assert [encoded.ids[j] for j in span]==w['F_candidate_span_ids']
    assert TOK.decode(w['F_candidate_span_ids'],skip_special_tokens=False).strip()==w['F_oracle_sentence']
    before=case['before']
    left=case['native_span_chars'][0]
    witness=w['F_oracle_sentence']
    delta=len(w['F_text_edited'][left:])-len(w['F_text_edited'][left:].lstrip())
    units=[]
    for role,phrase in plan[i]:
        lo=left+delta+witness.index(phrase)
        hi=lo+len(phrase)
        positions=[j for j,(a,b) in enumerate(encoded.offsets) if a<b and a<hi and b>lo]
        ids=[encoded.ids[j] for j in positions]
        neutral=[src_ids[j] for j in positions]
        assert set(positions)<=set(span) and ids!=neutral and not (set(ids+neutral)&(BANNED|{EOT}))
        assert TOK.decode(ids,skip_special_tokens=False).strip()==phrase,(i,phrase,positions,TOK.decode(ids,skip_special_tokens=False))
        units.append(dict(role=role,phrase=phrase,positions=positions,ids=ids,control_ids=neutral,
                          control_text=TOK.decode(neutral,skip_special_tokens=False)))
    allpos=[j for u in units for j in u['positions']]
    assert len(allpos)==len(set(allpos)) and len(allpos)<len(span)/2
    assert case['remasked']['D']==[j for j in span if before[j]!=MASK]
    assert case['active_masks']+len(case['remasked']['D'])<=case['block_budget']
    rows.append(dict(case=case,witness=w['F_oracle_sentence'],oracle_ids=w['F_candidate_span_ids'],
                     old_ids=[src_ids[j] for j in span],anchors=units))
(here/'freeze.json').write_text(json.dumps(dict(rows=rows,policy=dict(soft_lambda_nats=4,soft_forward_limit=2),
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest()),ensure_ascii=False,indent=2)+'\n')
for row in rows: print(row['case']['image_id'],row['anchors'])
