"""Freeze exact native coordinates and oracle-only, image-checked anchors."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import BANNED,EOT,MASK,TOK

def edits(c,s):
    old=c['native_text']
    sep=' ' if old[c['lo']:c['hi']].startswith(' ') else ''
    return old[:c['lo']]+sep+s+old[c['hi']:],sep+s

def main():
    facts=json.loads((H/'oracle_facts.json').read_text())
    raw=json.loads((R/'EXP12/experiment_config.json').read_text())
    base={c['image_id']:c for c in raw['candidates']}
    qa={int(r['image_id']):r for r in csv.DictReader((R/'EXP12/qa_review.tsv').open(),delimiter='\t')}
    history={r['image_id']:r for r in map(json.loads,(R/'EXP12/extra_controls.jsonl').read_text().splitlines())}
    v2=R/'VEGR-v2/freeze.json'
    cases={r['image_id']:r for r in json.loads(v2.read_text())['cases']}
    rows=[]
    for key,r in facts.items():
        i=int(key)
        c=cases[i]
        original=base[i]
        assert c['before']==original['before'] and c['positions']==original['positions']
        assert c['native_text']==original['native_text'] and original['expected']==r['fact']
        assert qa[i]['qa_correctness']=='CORRECT'
        span=c['positions']['D']
        assert span==list(range(span[0],span[-1]+1))
        assert all(c['block_start']<=j<c['block_end'] for j in span)
        assert c['active_masks']+len(c['remasked']['D'])<=c['block_budget']
        assert c['remasked']['D']==[j for j in span if c['before'][j]!=MASK]
        grid,grid_local=edits(c,r['grid'])
        edit,edit_local=edits(c,history[i]['alternative_sentence'])
        old=TOK.encode(c['native_text'],add_special_tokens=False)
        new=TOK.encode(grid,add_special_tokens=False)
        ge=TOK.encode(grid_local,add_special_tokens=False)
        assert hashlib.sha256(json.dumps(c['before'],separators=(',',':')).encode()).hexdigest()==c['state_sha']
        matched=(len(ge.ids)==len(span) and len(old.ids)==len(new.ids)
                 and old.ids[:span[0]]==new.ids[:span[0]] and old.ids[span[-1]+1:]==new.ids[span[-1]+1:]
                 and [new.ids[j] for j in span]==ge.ids and not set(ge.ids)&(BANNED|{EOT}))
        row=dict(case=c,oracle_fact=r['fact'],oracle_sentence=r['grid'],qa_prompt=original['question'],
                 image_evidence=r['image_evidence'],grid_edit=grid,grid_tokens=len(ge.ids),direct_edit=edit,
                 direct_local=edit_local,direct_tokens=len(TOK.encode(edit_local,add_special_tokens=False).ids),
                 status='ELIGIBLE' if matched else 'NOT_FEASIBLE_GRID')
        if matched:
            components=[]
            for role,phrase in dict(Core=r['single'],**r['extra']).items():
                hits=list(re.finditer(r'(?<![A-Za-z])'+re.escape(phrase)+r'(?![A-Za-z])',grid_local))
                assert len(hits)==1,(i,role,phrase)
                b,e=hits[0].span()
                local=[j for j,(x,y) in enumerate(ge.offsets) if x<e and y>b]
                assert TOK.decode([ge.ids[j] for j in local],skip_special_tokens=False).strip()==phrase
                components.append(dict(role=role,phrase=phrase,positions=[span[j] for j in local],
                                       ids=[ge.ids[j] for j in local]))
            flatten=lambda groups:{j:t for v in groups for j,t in zip(v['positions'],v['ids'],strict=True)}
            d,e=flatten(components[:1]),flatten(components)
            assert d.keys()<e.keys() and len(e)<len(span)
            row.update(components=components,D=d,E=e,F={j:old.ids[j] for j in e},
                       old_ids=c['baseline_span_ids'],oracle_ids=ge.ids)
        rows.append(row)
    with (H/'EXP-A/frozen_plan.json').open('x') as out:
        json.dump(dict(v2_sha=hashlib.sha256(v2.read_bytes()).hexdigest(),
                       fact_spec_sha=hashlib.sha256((H/'oracle_facts.json').read_bytes()).hexdigest(),rows=rows),
                  out,indent=2,ensure_ascii=False)

if __name__=='__main__':
    main()
