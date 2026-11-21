"""Freeze a nested extension using inputs only; never examine model outputs."""
import hashlib,json,random,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 import pyarrow.parquet as pq
 out=ROOT/'data/our_study/mini20_expanded'
 assert not (out/'manifest.json').exists(),'Frozen samples already exist'
 base=[json.loads(s) for s in (ROOT/'data/our_study/budget100/writingprompts100.jsonl').read_text().splitlines()]
 source=out/'source/writingprompts_test.parquet'
 assert sha(source)=='c394cb0e5c53fa245fb93af941e4c52052d3cf28f9eacd76b5e27dba1dd4badc'
 raw=pq.read_table(source,columns=['prompt']).to_pylist();seen=set();pool=[]
 for i,r in enumerate(raw):
  text=re.sub(r'^\s*\[\s*[A-Za-z]+\s*\]\s*','',r['prompt']).strip()
  if text and text not in seen:seen.add(text);pool.append((i,'Write a story based on the following prompt:\n\n'+text))
 assert len(raw)==15138 and len(pool)==5477
 old={r['prompt'] for r in base}
 additions=random.Random(20261102).sample([(i,p) for i,p in pool if p not in old],400)
 wp=base+[dict(id=f'wp-ext-{i:05d}',prompt=p,source_row=i) for i,p in additions]
 multi=[json.loads(s) for s in (ROOT/'data/our_study/mini_multitask/samples.jsonl').read_text().splitlines()]
 oldmanifest=json.loads((ROOT/'data/our_study/mini_multitask/manifest.json').read_text())
 manifests=[];expanded=[]
 for task,relative,field in [('qa','nq-open/nq-open-validation.jsonl','question'),('math','gsm8k/test.jsonl','question'),('code','mbpp/mbpp.jsonl','text'),('summary','Xsum/dev.jsonl','dialogue')]:
  source=out/'source'/relative;expected=next(r for r in oldmanifest['selections'] if r['task']==task)
  assert sha(source)==expected['source_sha256']
  rows=[json.loads(s) for s in source.read_text().splitlines() if s.strip()];seen=set();eligible=[]
  prior=[r for r in multi if r['task']==task];prior_indices={r['source_index'] for r in prior}
  for i,r in enumerate(rows):
   text=r.get(field,'');text=text.strip() if isinstance(text,str) else ''
   if not text or text in seen or (task=='summary' and len(text)>6000) or (task=='code' and not 11<=int(r['task_id'])<=510):continue
   seen.add(text)
   if i not in prior_indices:eligible.append((i,r,text))
  chosen=random.Random(20261102).sample(eligible,68)
  expanded.extend(prior)
  for i,r,text in chosen:
   if task=='qa':prompt='Answer the question and briefly explain your answer.\n\nQuestion: '+text;reference=r['answer']
   elif task=='math':prompt='Solve the problem step by step and state the final numeric answer.\n\n'+text;reference=r['answer']
   elif task=='code':prompt='Write a Python solution for the task. Return the code.\n\n'+text;reference={'code':r['code'],'tests':r['test_list']}
   else:prompt='Summarize the following article in a short paragraph.\n\n'+text;reference=r['summary']
   expanded.append(dict(id=f'{task}-{i:05d}',task=task,source_index=i,prompt=prompt,reference=reference))
  manifests.append(dict(task=task,source_sha256=sha(source),original_indices=sorted(prior_indices),additional_indices=[i for i,_,_ in chosen],eligible_unique_inputs=len(seen)))
 for name,records,n in [('writingprompts500',wp,500),('multitask400',expanded,400)]:
  assert len(records)==len({r['id'] for r in records})==len({r['prompt'] for r in records})==n
  (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
 manifest=dict(frozen_before_generation=True,selection_seed=20261102,policy='Nested extension: keep previous 100 story and 32 per task inputs unchanged; add only previously unselected input rows. No output filtering. Prior 228 inputs overlap intentionally; do not count overlaps as new independent inputs across studies.',writingprompts_source_sha256='c394cb0e5c53fa245fb93af941e4c52052d3cf28f9eacd76b5e27dba1dd4badc',writingprompts_additional_rows=[i for i,p in additions],tasks=manifests,datasets={name:sha(out/(name+'.jsonl')) for name in ['writingprompts500','multitask400']})
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(manifest['datasets']))
if __name__=='__main__':main()
