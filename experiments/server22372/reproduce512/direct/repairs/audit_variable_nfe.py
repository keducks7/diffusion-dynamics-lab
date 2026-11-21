from pathlib import Path
import json,gzip,hashlib,time
R=Path('/root/likeda');W=R/'reproduce512_20261111/direct_formal_user_20261111';T=next(t for t in json.loads((W/'tasks.json').read_text()) if t['arm']=='Cache');O=Path(T['out']);A=O/'attempt1';H=W/'repair_variable_nfe_20261112';H.mkdir(exist_ok=True)
images=json.loads((R/'reproduce512_20261111/images500.json').read_text())['files'];carried_file=W/'carried/Cache.jsonl';carried=[json.loads(l) for l in carried_file.read_text().splitlines() if l.strip()];known={r['image']:r for r in carried};selected=[im for im in images if im not in known];files=sorted(A.glob('*.json.gz'));assert len(files)==len(selected)==498
native=[json.loads(l) for l in (A/'generated/outputs.jsonl').read_text().splitlines() if l.strip()];assert [r['image'] for r in native]==selected
new={};shas=[];short=[]
for i,p in enumerate(files):
 raw=p.read_bytes();z=json.loads(gzip.decompress(raw));r=z['row'];n=r['nfe'];trace=z['trace'];assert r['image']==selected[i] and isinstance(n,int) and 0<n<=512 and len(trace)==len(z['commits'])==n and r['extra_validation_nfe']==0 and r['raw_metrics']['termination']['unresolved_masks']==0
 assert native[i]['ids']==r['ids'];prior=None
 for j,(step,commit) in enumerate(zip(trace,z['commits'])):
  assert step['forward']==j+1 and commit['forward']==j+1 and len(step['before'])==len(step['after'])==512
  if prior is not None:assert prior==step['before']
  pos=[k for k in step['positions'] if step['before'][k]==126336 and step['after'][k]!=126336];assert pos==commit['positions'] and len(pos)<=1 and all(0<=k<512 for k in step['positions']);prior=step['after']
 assert r['ids']==(prior[:prior.index(126348)] if 126348 in prior else prior)
 if n<512:short.append(dict(image=r['image'],nfe=n,eos_present=126348 in r['ids']))
 new[r['image']]=r;shas.append(dict(file=str(p),sha256=hashlib.sha256(raw).hexdigest(),nfe=n))
for r in carried:
 src=Path(r['initial_source_file']);assert hashlib.sha256(src.read_bytes()).hexdigest()==r['initial_source_sha256'];z=json.loads(gzip.decompress(src.read_bytes()));assert z['row']['ids']==r['ids'] and z['row']['nfe']==r['nfe']
allrows=[json.loads(l) for l in (A/'combined500.jsonl').read_text().splitlines() if l.strip()];assert len(allrows)==500 and [r['image'] for r in allrows]==images and len(set(images))==500
for r in allrows:
 source=known.get(r['image']) or new[r['image']];assert r['ids']==source['ids'] and r['nfe']==source['nfe']
res=dict(time=time.time(),arm='Cache',n=500,initial_22372=2,direct_generated=498,all_fixed_order_unique_image_ids_and_actual_NFE_verified=True,all_trace_chain_commit_scope_and_unresolved_masks_verified=True,shorter_actual_nfe=short,previous_issue='Prior CPU audit incorrectly required actual NFE==nominal steps 512',no_GPU_rerun=True,A800_outputs_used=False,source_sha256=hashlib.sha256((A/'combined500.jsonl').read_bytes()).hexdigest(),per_new_trace_sha256=shas,old_audit_failure_preserved=True)
(H/'Cache_corrected_audit.json').write_text(json.dumps(res,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in res.items() if k!='per_new_trace_sha256'},ensure_ascii=False))
