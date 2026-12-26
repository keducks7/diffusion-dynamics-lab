import hashlib,json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,MASK,text_segments
src=R/'EXP12/experiment_config.json'
cases=json.loads(src.read_text())['candidates']
exclude={x['image_id'] for x in json.loads((R/'EXP15/frozen_dev.json').read_text())['cases']}
panel=[]
for x in cases:
 if x['image_id'] in exclude:continue
 c={k:v for k,v in x.items() if k not in {'expected','question','probe_phrase','target_fact','target_quote','reference_quote'}}
 s=c['positions']['D']; b=c['before']
 assert hashlib.sha256(json.dumps(b,separators=(',',':')).encode()).hexdigest()==c['state_sha']
 assert s==list(range(s[0],s[-1]+1)) and all(c['block_start']<=j<c['block_end'] for j in s)
 assert c['remasked']['D']==[j for j in s if b[j]!=MASK]
 assert c['active_masks']+len(c['remasked']['D'])<=c['block_budget']
 enc=TOK.encode(c['native_text'],add_special_tokens=False)
 lo,hi=enc.offsets[s[0]][0],enc.offsets[s[-1]][1]
 assert c['native_text'][lo:hi].strip()==c['sentence'].strip()
 _,segments,_=text_segments(tuple(b))
 clauses=[dict(text=t,pos=p) for p,t in segments if all(b[j]!=MASK and j not in s for j in p)]
 assert clauses
 c.update(visible=clauses,lo=lo,hi=hi,baseline_span_ids=enc.ids[s[0]:s[-1]+1])
 panel.append(c)
assert len(panel)==11
(H/'freeze.json').write_text(json.dumps(dict(cases=panel,source_sha=hashlib.sha256(src.read_bytes()).hexdigest()),ensure_ascii=False,indent=2)+'\n')
