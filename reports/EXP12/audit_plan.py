"""Write axis audit, budget, and the original 473299 natural-occurrence control."""
import csv,json,re,sys
from pathlib import Path
from tokenizers import Tokenizer
from engine import ROOT,HOME,MASK,read,sha,verify

def table(name,rows):
    with (HOME/name).open('w',newline='') as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)

cfg=read(HOME/'experiment_config.json')
state=[];spans=[]
for case in cfg['candidates']:
    verify(case)
    state.append(dict(image_id=case['image_id'],frame=case['frame'],state_sha=case['state_sha'],source_sha=case['trace_sha'],
                      image_sha=case['image_sha'],positions_MASK=json.dumps([j for j,t in enumerate(case['before']) if t==MASK]),
                      active_block_start=case['block_start'],active_block_end=case['block_end'],
                      eot=case['before'].index(126348) if 126348 in case['before'] else None,archived_free_prefix=case['real_before'],
                      original_text=case['native_text'],status='CPU_VERIFIED'))
    for arm,k in [('A',None),('B','B'),('C','C'),('D','D'),('E','B')]:
        spans.append(dict(image_id=case['image_id'],frame=case['frame'],arm=arm,
                          nominal_positions=json.dumps(case['positions'][k] if k else []),
                          actually_revoked_if_selected=json.dumps(case['remasked'][k] if k else []),
                          suppressed_reference=json.dumps(case['reference_positions'] if arm=='E' else []),
                          max_nfe=case['remaining_nfe'],block_budget=case['block_budget'],
                          block_masks_after_remask=case['active_masks']+len(case['remasked'][k] if k else []),
                          structurally_valid=True))
table('state_validation.csv',state)
table('span_intervention_audit.csv',spans)
path=ROOT/'exp7_exp10/native/block32_threshold_090__473299.json.gz'
tok=Tokenizer.from_file(str(ROOT/'profile/paper_model/tokenizer.json'))
native=read(path)
encoded=tok.encode(native['text'],add_special_tokens=False)
assert encoded.ids==native['ids']
m=re.search(r'In the background, a ski lift can be seen, ready to transport more adventurers up the mountain\.',native['text'])
assert m
q=[j for j,(a,b) in enumerate(encoded.offsets) if a<b and a<m.end() and b>m.start()]
written={j:step['forward'] for step in native['trace'] for j,_ in step['writes']}
c=dict(image_id=473299,source_sha256=sha(path),control='Natural Occurrence',archived_anchor_forward=119,positions=q,
       first_write=min(written[j] for j in q),last_write=max(written[j] for j in q),text=m.group(),new_nfe=0)
(HOME/'natural_occurrence.json').write_text(json.dumps(c,indent=2))
print(c)
print('Worst-case A-E upper bound',sum(c['remaining_nfe'] for c in cfg['candidates'])*5)
