from pathlib import Path
import sys,json,hashlib
R=Path('/root/likeda'); D=R/'reproduce512_20261111'; P=R/'study_20261108/dLLM-dVLM-Phenomena'; machine=sys.argv[1]
sys.path.insert(0,str(P/'eval')); import repeat_metrics as RM
lengths=[64,128] if machine=='22647' else [512]; out=[]
for L in lengths:
 if L==512:
  taskfile=D/'direct_formal_user_20261111/user_gpu2_order_20261113/tasks.json'; ap=P/'outputs/cotapp500_L512_fresh_22372_20261111/analysis.json'
 else:
  day='14' if L==64 else '13';taskfile=D/f'L{L}_direct_formal_202611{day}_22647/tasks.json';ap=P/f'outputs/cotapp500_L{L}_fresh_22647_202611{day}/analysis.json'
 images=json.loads((D/'images500.json').read_text())['files'];baseline={x['arm']:x for x in json.loads(ap.read_text())['results']}
 for t in json.loads(taskfile.read_text()):
  if t.get('phase')!='formal500':continue
  marker=json.loads((Path(t['out'])/'complete.json').read_text()); f=Path(marker['output']); rows=[json.loads(z) for z in f.read_text().splitlines() if z.strip()]
  assert len(rows)==500 and [a['image'] for a in rows]==images and len(set(images))==500
  ids=[RM.trim_at_eot(z['ids'],126348) for z in rows]; runs=sorted(k for x in ids for k in RM.run_lengths(x));arr=100*sum(RM.arr(x) for x in ids)/500; srr=100*sum(bool(RM.run_lengths(x)) for x in ids)/500;mrl=max(runs,default=0);arl=sum(runs)/len(runs) if runs else 0; p95=RM._quantile(runs,.95); old=baseline[t['arm']];assert abs(old['ARR_with_layout_pct']-arr)<1e-8 and abs(old['SRR_with_layout']*100-srr)<1e-8 and old['MRL_max_with_layout']==mrl,(L,t['arm']);
  if t['arm']=='Cache_AdjacentBan': assert not runs
  out.append(dict(length=L,arm=t['arm'],n=500,ARR_percent=arr,SRR_percent=srr,MRL=mrl,ARL=arl,p95RL=p95,run_count=len(runs),output_path=str(f),output_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),crosscheck_with_existing_analysis=True))
assert len(out)==5*len(lengths)
print(json.dumps(dict(machine=machine,definition='EOS exclusive; layout included; ARR mean sample; SRR sample positivity; MRL ARL p95 over pooled adjacent ID runs',results=out),ensure_ascii=False,indent=2))
