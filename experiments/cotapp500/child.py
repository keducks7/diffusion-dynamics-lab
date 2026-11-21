from pathlib import Path
import os,sys,json,hashlib,time,runpy,gzip,socket
R=Path('/root/lkd');D=R/'resume_20261109/cotapp500_20261109';P=R/'study_20261108/dLLM-dVLM-Phenomena';B=R/'runtime_20261108'
task=json.loads(os.environ['COTAPP500_TASK']);A=Path(task['out'])/'attempt1';A.mkdir(parents=True,exist_ok=False)
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)
try:
 import torch
 cap=int(os.environ['ALLOCATOR_CAP_MIB']);torch.cuda.set_per_process_memory_fraction(cap*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
 guard=torch.empty(1024*1024,device='cuda',dtype=torch.uint8);torch.cuda.synchronize()
 sys.path[:0]=[str(D),str(D/'train'),str(P/'eval'),str(P/'experiments/p2p3'),str(P/'experiments/p4')]
 from common import NativeTrace,seed,metrics
 from analyze_editing import content_metrics
 from adjacent_constraint import audit
 import repeat_metrics as RM
 from llava.model import builder
 model_source=D/'train/llava/model/language_model/modeling_llada.py'
 assert hashlib.sha256(model_source.read_bytes()).hexdigest()==json.loads((D/'source_provenance.json').read_text())['overlay_sha256']
 arm=task['arm'];L=task['length'];pilot=task['phase']=='pilot3';reuse=json.loads((D/'reuse'/f'{arm}_L{L}.json').read_text());refs={x['image']:x for x in reuse['rows']}
 images=json.loads((D/'images500.json').read_text())['files'];selected=images[:3] if pilot else [x for x in images if x not in refs]
 spec=dict(json.loads((D/'images500.json').read_text()),files=selected,n=len(selected));save(A/'images.json',spec)
 execution=dict(time=time.time(),pid=os.getpid(),parent_pid=os.getppid(),host=socket.gethostname(),physical_gpu=int(os.environ['PHYSICAL_GPU']),uuid=os.environ['CUDA_VISIBLE_DEVICES'],allocator_cap_MiB=cap,torch=torch.__version__,cuda=torch.version.cuda,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sampler_sha256=hashlib.sha256(model_source.read_bytes()).hexdigest(),shared_GPU=True,task=task)
 save(A/'execution.json',execution);seen=[];original=builder.load_pretrained_model
 def loader(*a,**kw):
  result=original(*a,**kw);tok,model=result[:2];native=model.generate;execution.update(dtype=str(next(model.parameters()).dtype),model_class=type(model).__name__);save(A/'execution.json',execution)
  def observed(*a,**kw):
   image=selected[len(seen)];kw=dict(kw)
   if arm=='Cache_AdjacentBan':kw['strict_adjacent_ban']=True
   reference=None;reference_nfe=0
   if pilot:
    count={'n':0};hook=model.model.register_forward_pre_hook(lambda m,a:count.__setitem__('n',count['n']+1));seed(0)
    try:
     with torch.no_grad():reference=native(*a,**kw)
     torch.cuda.synchronize();reference_nfe=count['n']
    finally:hook.remove()
   seed(0);cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone();trace=NativeTrace('p2');hook=model.model.register_forward_pre_hook(lambda m,a:trace.forward())
   try:
    with torch.no_grad(),trace:answer=native(*a,**kw)
    torch.cuda.synchronize()
   finally:hook.remove()
   ids=answer[0].detach().cpu().tolist();assert trace.nfe>0 and trace.rows
   assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state()),'temp0 RNG changed'
   if pilot:assert reference[0].detach().cpu().tolist()==ids and reference_nfe==trace.nfe,'Native/trace gate failed'
   if image in refs:assert refs[image]['row']['ids']==ids,'Saved-ID reuse gate failed'
   commits=[]
   for x in trace.rows:
    pos=[p for p in x['positions'] if x['before'][p]==126336 and x['after'][p]!=126336];assert len(pos)<=1,'Single-commit protocol violated';commits.append(dict(forward=x['forward'],positions=pos))
   if arm=='Cache_AdjacentBan':audit(ids)
   score=metrics(ids,tok,{126348},126336);assert score['termination']['unresolved_masks']==0
   row=dict(image=image,ids=ids,text=score['text'],nfe=trace.nfe,extra_validation_nfe=reference_nfe,raw_metrics=score,content_metrics=content_metrics(score['text']),**RM.sample_metrics(ids,126348),source='new_A800',formal_counted=not pilot)
   with gzip.open(A/f'{len(seen):03d}.json.gz','xt',compresslevel=1,encoding='utf-8') as f:json.dump(dict(row=row,trace=trace.rows,commits=commits,ids_nfe_gate_passed=pilot),f,ensure_ascii=False,allow_nan=False)
   seen.append(row);print('COTAPP500_ROW',task['id'],len(seen),image,trace.nfe,flush=True);return answer
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 flags=['--mode','baseline' if arm=='Vanilla' else 'dllm_cache']
 if arm=='CoTA':flags+=['--ctae_mode','gated','--ctae_sigma','5','--ctae_gamma','0.5','--ctev_mode','ctx','--ctev_lambda','0.75','--ctev_window','1']
 if arm=='CoTA++':flags+=['--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--ctar_w','5','--dar_r','4','--dar_mode','legacy','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5']
 assert selected,'No missing inputs; use already-complete reuse audit instead of generation'
 sys.argv=['paper_driver','--images',str(A/'images.json'),'--length',str(L),'--steps',str(L),'--block',str(L),'--out',str(A/'generated'),*flags]
 runpy.run_path(str(D/'paper_driver.py'),run_name='__main__');assert len(seen)==len(selected) and [x['image'] for x in seen]==selected
 save(A/'native_trace_gate.json',dict(samples=len(seen) if pilot else 0,passed=pilot,validation_not_formal=pilot))
 if pilot:
  save(Path(task['out'])/'complete.json',dict(n=3,all_native_trace_ID_NFE_equal=True,formal_counted=False,arm=arm,length=L));sys.exit(0)
 new={x['image']:x for x in seen};combined=[];checked=set()
 for index,image in enumerate(images):
  if image in refs:
   r=refs[image];source=Path(r['source_file'])
   if str(source) not in checked:assert hashlib.sha256(source.read_bytes()).hexdigest()==r['source_sha256'];checked.add(str(source))
   row=dict(r['row']);row.update(source='reused_saved_output',reuse_provenance={k:r[k] for k in ['source_file','source_sha256','source_index']},nfe=r.get('nfe'),formal_counted=True)
  else:row=dict(new[image])
  row.update(index=index,image=image,**RM.sample_metrics(row['ids'],126348));combined.append(row)
 assert len(combined)==len({x['image'] for x in combined})==500
 with (A/'combined500.jsonl').open('x') as f:
  for row in combined:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 save(A/'summary.json',dict(aggregate=RM.aggregate(combined),n=500,reused=len(refs),new_generated=len(seen),actual_new_native_NFE=sum(x['nfe'] for x in seen),reused_NFE_unavailable=sum(x.get('nfe') is None for x in combined),timing_note='Reused and new rows span hosts/load; no controlled full500 throughput claim'))
 save(Path(task['out'])/'complete.json',dict(n=500,formal_counted=True,fixed_order_IDs_audited=True,reused=len(refs),new_generated=len(seen),output=str(A/'combined500.jsonl'),quality_pending=True,arm=arm,length=L))
except SystemExit:raise
except Exception as exc:
 import traceback
 save(A/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc(),time=time.time(),no_auto_retry=True));raise
