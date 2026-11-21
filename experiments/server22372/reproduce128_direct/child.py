"""One native generation per missing image; no GPU replay or validation passes."""
from pathlib import Path
import os,sys,json,hashlib,time,gzip,runpy,socket
R=Path('/root/likeda');D=R/'reproduce512_20261111';W=D/'L128_direct_formal_20261111';P=R/'study_20261108/dLLM-dVLM-Phenomena';B=R/'runtime_20261108';task=json.loads(os.environ['COTAPP500_TASK']);A=Path(task['out'])/'attempt1';A.mkdir(parents=True,exist_ok=False)
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)
try:
 import torch
 sys.path[:0]=[str(D),str(D/'train'),str(P/'eval'),str(P/'experiments/p2p3'),str(P/'experiments/p4')]
 from common import NativeTrace,seed,metrics
 from analyze_editing import content_metrics
 from adjacent_constraint import audit
 import repeat_metrics as RM
 from llava.model import builder
 model_source=D/'train/llava/model/language_model/modeling_llada.py';assert hashlib.sha256(model_source.read_bytes()).hexdigest()==json.loads((D/'source_provenance.json').read_text())['overlay_sha256']
 arm=task['arm'];L=task['length'];assert L==128
 images=json.loads((D/'images500.json').read_text())['files'];f=W/'carried'/f'{arm}.jsonl';raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==task['carried_sha256'];carried={r['image']:r for r in [json.loads(l) for l in raw.decode().splitlines() if l.strip()]};selected=[x for x in images if x not in carried];assert selected
 save(A/'images.json',dict(json.loads((D/'images500.json').read_text()),files=selected,n=len(selected)))
 execution=dict(time=time.time(),pid=os.getpid(),parent_pid=os.getppid(),host=socket.gethostname(),physical_gpu=int(os.environ['PHYSICAL_GPU']),uuid=os.environ['CUDA_VISIBLE_DEVICES'],allocator_cap_MiB=None,torch=torch.__version__,cuda=torch.version.cuda,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sampler_sha256=hashlib.sha256(model_source.read_bytes()).hexdigest(),native_calls_per_new_image=1,extra_validation_forward=0,A800_outputs_used=False,carried_initial_22372_rows=len(carried),task=task);save(A/'execution.json',execution)
 seen=[];original=builder.load_pretrained_model
 def loader(*a,**kw):
  result=original(*a,**kw);tok,model=result[:2];native=model.generate;execution.update(dtype=str(next(model.parameters()).dtype),model_class=type(model).__name__);save(A/'execution.json',execution)
  def observed(*a,**kw):
   image=selected[len(seen)];kw=dict(kw)
   if arm=='Cache_AdjacentBan':kw['strict_adjacent_ban']=True
   seed(0);trace=NativeTrace('p2');hook=model.model.register_forward_pre_hook(lambda m,a:trace.forward())
   try:
    with torch.no_grad(),trace:answer=native(*a,**kw)
    torch.cuda.synchronize()
   finally:hook.remove()
   ids=answer[0].detach().cpu().tolist();commits=[]
   for x in trace.rows:
    pos=[p for p in x['positions'] if x['before'][p]==126336 and x['after'][p]!=126336];assert len(pos)<=1;commits.append(dict(forward=x['forward'],positions=pos))
   if arm=='Cache_AdjacentBan':audit(ids)
   score=metrics(ids,tok,{126348},126336);assert score['termination']['unresolved_masks']==0
   row=dict(image=image,ids=ids,text=score['text'],nfe=trace.nfe,extra_validation_nfe=0,raw_metrics=score,content_metrics=content_metrics(score['text']),**RM.sample_metrics(ids,126348),source='fresh_22372_direct_formal',formal_counted=True)
   with gzip.open(A/f'{len(seen):03d}.json.gz','xt',compresslevel=1,encoding='utf8') as stream:json.dump(dict(row=row,trace=trace.rows,commits=commits,extra_GPU_validation_performed=False),stream,ensure_ascii=False,allow_nan=False)
   seen.append(row);print('FORMAL128_ROW',arm,len(seen),image,trace.nfe,flush=True);return answer
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 flags=['--mode','baseline' if arm=='Vanilla' else 'dllm_cache']
 if arm=='CoTA':flags+=['--ctae_mode','gated','--ctae_sigma','5','--ctae_gamma','0.5','--ctev_mode','ctx','--ctev_lambda','0.75','--ctev_window','1']
 if arm=='CoTA++':flags+=['--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--ctar_w','5','--dar_r','4','--dar_mode','legacy','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5']
 sys.argv=['paper_driver','--images',str(A/'images.json'),'--length',str(L),'--steps',str(L),'--block',str(L),'--out',str(A/'generated'),*flags];runpy.run_path(str(D/'paper_driver.py'),run_name='__main__')
 assert [r['image'] for r in seen]==selected;new={r['image']:r for r in seen};combined=[]
 for i,image in enumerate(images):
  row=dict(carried[image] if image in carried else new[image]);row.update(index=i,formal_counted=True);combined.append(row)
 assert len(combined)==len({r['image'] for r in combined})==500
 with (A/'combined500.jsonl').open('x') as stream:
  for row in combined:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 save(A/'summary.json',dict(n=500,aggregate=RM.aggregate(combined),new_single_pass_generated=len(seen),initial_22372_rows_carried=len(carried),new_actual_NFE=sum(r['nfe'] for r in seen),new_extra_validation_NFE=0,initial_prior_extra_validation_NFE=sum(r.get('extra_validation_nfe',0) for r in carried.values()),A800_outputs_used=False))
 save(Path(task['out'])/'complete.json',dict(n=500,arm=arm,length=L,formal_counted=True,fixed_order_IDs_audited=True,reused=0,new_generated=500,output=str(A/'combined500.jsonl'),initial_22372_rows_carried=len(carried),direct_generated=len(seen),extra_GPU_validation=False,A800_outputs_used=False,quality_pending=True))
except BaseException as exc:
 import traceback;save(A/'failed.json',dict(time=time.time(),error=repr(exc),traceback=traceback.format_exc(),no_auto_retry=True));raise
