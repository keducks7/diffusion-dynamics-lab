"""Preserved-partial recovery v2: stable idle + early exclusive CUDA context."""
import argparse,contextlib,fcntl,json,os,subprocess,sys,time
from pathlib import Path
R=Path('/root/likeda');P=R/'dLLM-dVLM-Phenomena';C=R/'cota-22938'
JOB='L128_B32_vanilla';A=C/'results/baselines/attempts/L128_B32_vanilla_recovery_v2'

def readrows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def join_rows(original,tail,images):
 rows=original+[dict(r,idx=i+len(original)) for i,r in enumerate(tail)]
 assert [r['image'] for r in rows]==images,'Fixed input order mismatch'
 assert len(rows)==len({r['image'] for r in rows})==500
 assert rows[:len(original)]==original,'Preserved rows changed'
 return rows

def stable_idle_ready(since,gpu,now,busy,required=60):
 if busy:since.pop(gpu,None);return False
 start=since.setdefault(gpu,now)
 return now-start>=required

def gpu_pids(gpu):
 text=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
 return {int(v.strip()) for v in text.splitlines() if v.strip().isdigit()}

def reserve_context(gpu):
 import torch
 torch.cuda.init();torch.cuda.set_device(0)
 guard=torch.empty(1024*1024,dtype=torch.uint8,device='cuda:0');torch.cuda.synchronize()
 foreign=gpu_pids(gpu)-{os.getpid()}
 assert not foreign,'Foreign CUDA owner detected during preflight: '+str(sorted(foreign))
 save(A/'cuda_preflight.json',dict(gpu=gpu,pid=os.getpid(),time=time.time(),visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),guard_bytes=guard.numel(),exclusive_context_acquired=True))
 print('CUDA_CONTEXT_READY before model/tokenizer loading',gpu,os.getpid(),flush=True)
 return guard

def validate(gpu):
 import runpy,torch
 sys.path[:0]=[str(C/'paper_runtime/train'),str(P/'eval'),str(P/'experiments/p2p3')]
 from common import NativeTrace,seed
 from llava.model import builder
 original_load=builder.load_pretrained_model;old=readrows(C/'results/baselines'/JOB/'outputs.jsonl');seen=[];loaded=[]
 def loader(*args,**kw):
  result=original_load(*args,**kw);tok,model=result[:2];native=model.generate;loaded.append((result,native))
  def observed(*aa,**kk):
   state=NativeTrace('p2');h=model.model.register_forward_pre_hook(lambda m,a:state.forward())
   try:
    seed(0);before_cpu=torch.get_rng_state().clone();before_gpu=torch.cuda.get_rng_state().clone()
    ref=native(*aa,**kk);torch.cuda.synchronize();nfe=state.nfe
    unchanged=torch.equal(before_cpu,torch.get_rng_state()) and torch.equal(before_gpu,torch.cuda.get_rng_state())
    state.nfe=0;seed(0)
    with state:out=native(*aa,**kk)
    torch.cuda.synchronize();returned=out[0].detach().cpu().tolist();refids=ref[0].detach().cpu().tolist()
    ids=returned[-128:] if len(returned)>128 else returned
    record=dict(image=old[len(seen)]['image'],returned_ids=returned,reference_return_ids=refids,preserved_ids=old[len(seen)]['ids'],decoded_text=tok.decode(ids,skip_special_tokens=True),ids_equal=returned==refids,preserved_ids_equal=ids==old[len(seen)]['ids'],nfe=nfe,reference_nfe=state.nfe,rng_unchanged=unchanged,trace=state.rows)
    save(A/'validation'/f'{len(seen):03d}.json',record)
    assert returned==refids and state.nfe==nfe and state.rows,'Observer ID/NFE mismatch'
    assert ids==old[len(seen)]['ids'],'Recovered model differs from preserved fixed-input output'
    assert unchanged,'Native generation consumed RNG; offset recovery needs RNG-state replay'
    seen.append(record);return out
   finally:h.remove()
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 sys.argv=['paper_driver','--images',str(C/'paper_images500.json'),'--length','128','--steps','128','--block','32','--mode','baseline','--limit','3','--out',str(A/'validation/native')]
 try:runpy.run_path(str(C/'paper_driver.py'),run_name='__main__')
 finally:
  builder.load_pretrained_model=original_load
  for result,native in loaded:result[1].generate=native
 assert len(seen)==3 and len(loaded)==1
 save(A/'native_replay_passed.json',dict(fixed_first_samples=3,all_ids_equal_preserved=True,all_observer_ids_nfe_equal=True,temperature_zero_rng_unchanged=True,download_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',original_weight_sha_not_available=True,scope='Fixed-sample native replay equivalence; not proof of original weight-byte identity'))
 return loaded[0][0]

def resume_child(gpu):
 # All work stays in one CUDA process: no ownership gap between validation/tail.
 guard=reserve_context(gpu)
 loaded=validate(gpu)
 import runpy,random,numpy as np,torch
 from llava.model import builder
 original_load=builder.load_pretrained_model
 def reuse_model(*args,**kw):
  assert Path(args[0]).resolve()==(C/'paper_model').resolve()
  assert kw.get('attn_implementation')=='sdpa' and kw.get('device_map')=='cuda:0'
  return loaded
 builder.load_pretrained_model=reuse_model
 save(A/'recovery_state.json',dict(stage='generating_only_remaining_466',pid=os.getppid(),child_pid=os.getpid(),gpu=gpu,preserved_samples=34,continuous_cuda_context=True))
 random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 sys.argv=['paper_driver','--images',str(C/'paper_images500.json'),'--length','128','--steps','128','--block','32','--mode','baseline','--offset','34','--out',str(A/'remaining466')]
 try:
  with (A/'remaining.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
   runpy.run_path(str(C/'paper_driver.py'),run_name='__main__')
 finally:builder.load_pretrained_model=original_load
 assert guard.numel()==1024*1024

def monitored_child(args,env,log,gpu):
 proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
 try:
  while proc.poll() is None:
   time.sleep(2)
   if proc.poll() is not None:break
   foreign=gpu_pids(gpu)-{proc.pid}
   if foreign:
    save(A/'resource_conflict.json',dict(time=time.time(),gpu=gpu,our_child=proc.pid,foreign_pids=sorted(foreign),action='terminate only own recovery child, preserve all outputs'))
    proc.terminate()
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
    return 75
  return proc.returncode
 finally:
  if proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=20)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)

def recover():
 A.mkdir(parents=True,exist_ok=True)
 single=(C/'baseline_recovery_v1.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (A/'complete.json').exists(),'Recovery already completed'
 jobs=json.loads((C/'baseline_jobs.json').read_text());job=next(j for j in jobs if j['id']==JOB)
 assert job['status']=='failed' and job['config']==dict(mode='baseline',length=128,steps=128,block=32)
 old=readrows(Path(job['out'])/'outputs.jsonl');images=json.loads((C/'paper_images500.json').read_text())['files']
 assert len(old)==34 and [r['image'] for r in old]==images[:34]
 assert json.loads((R/'models/LLaDA-V/download_verified.json').read_text())['complete']
 save(C/'baseline_recovery_active.json',dict(attempt_path=str(A),pid=os.getpid(),version=2))
 save(A/'recovery_state.json',dict(stage='waiting_idle_gpu',pid=os.getpid(),preserved_samples=34,new_samples=466,stable_idle_seconds=60))
 lock=None;chosen=None;idle_since={}
 while chosen is None:
  for gpu in [1,2,3,0]:
   f=(P/f'outputs/p3/attention_diagnostics/gpu{gpu}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:
    stable_idle_ready(idle_since,gpu,time.monotonic(),True);f.close();continue
   busy=bool(gpu_pids(gpu))
   if stable_idle_ready(idle_since,gpu,time.monotonic(),busy):chosen=gpu;lock=f;break
   fcntl.flock(f,fcntl.LOCK_UN);f.close()
  if chosen is None:time.sleep(10)
 assert not gpu_pids(chosen),'GPU changed owner after stable admission; preserve and stop'
 uid=subprocess.check_output(['nvidia-smi','-i',str(chosen),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=f'{C}/paper_runtime/train:{P}/eval:{P}/experiments/p2p3',LLADA_CONF_GEN_ONLY='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
 save(A/'recovery_state.json',dict(stage='native_replay_validation',pid=os.getpid(),gpu=chosen,preserved_samples=34,stable_idle_seconds=60))
 with (A/'validation.log').open('x') as log:
  rc=monitored_child([str(C/'env/bin/python'),'-u',__file__,'--resume-child','--gpu',str(chosen)],env,log,chosen)
 assert rc==0 and (A/'native_replay_passed.json').exists(),'Recovery child failed; preserve resource/ID evidence and stop'
 tail=readrows(A/'remaining466/outputs.jsonl');rows=join_rows(old,tail,images)
 full=A/'combined500';full.mkdir(exist_ok=False)
 (full/'outputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
 sys.path.insert(0,str(P/'eval'));import repeat_metrics as RM
 summary=json.loads((A/'remaining466/summary.json').read_text());summary['aggregate']=RM.aggregate(rows)
 summary['recovery_provenance']=dict(preserved_34_path=job['out'],remaining_466_path=str(A/'remaining466'),native_replay=str(A/'native_replay_passed.json'),old_rows_unchanged=True,new_attempt=True,continuous_cuda_context=True)
 summary['config']['images_spec'].update(n=500,offset=0,limit=0)
 summary['timing_note']='wall_seconds is remaining466 only; per-sample gen_seconds retained from original34/new466, potentially different GPU/load'
 save(full/'summary.json',summary);save(full/'run_meta.json',summary['config'])
 with (C/'baseline_manifest.lock').open('a') as m:
  fcntl.flock(m,fcntl.LOCK_EX);jobs=json.loads((C/'baseline_jobs.json').read_text());j=next(j for j in jobs if j['id']==JOB)
  assert j['status']=='failed' and j['out']==job['out']
  previous={k:v for k,v in j.items() if k!='previous_attempts'}
  j.setdefault('previous_attempts',[]).append(previous);j.update(status='complete',out=str(full),rc=0,gpu=chosen,recovery='v2 preserved34+remaining466',finished=time.time())
  save(C/'baseline_jobs.json',jobs)
 save(A/'complete.json',dict(n=500,unique_images=500,preserved34=True,generated_remaining466=True,validation3_not_formal=True))
 save(A/'recovery_state.json',dict(stage='completed',gpu=chosen,pid=os.getpid()))
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
 with (C/f'logs/baseline_recovery_v2_gpu{chosen}_continue.log').open('ab') as log:
  proc=subprocess.Popen([str(C/'env/bin/python'),'-u',str(C/'baseline_queue_v2.py'),'--gpu',str(chosen)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('Recovery complete; baseline queue child',proc.pid,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--resume-child',action='store_true');ap.add_argument('--validate',action='store_true');ap.add_argument('--gpu',type=int,choices=range(4));a=ap.parse_args()
 try:
  if a.resume_child:resume_child(a.gpu)
  elif a.validate:
   guard=reserve_context(a.gpu);validate(a.gpu)
  else:recover()
 except BlockingIOError:raise SystemExit('Recovery worker already exists')
 except Exception as e:
  save(A/'recovery_error.json',dict(error=repr(e),time=time.time()))
  state=json.loads((A/'recovery_state.json').read_text()) if (A/'recovery_state.json').exists() else {}
  state.update(stage='failed_preserved',error=repr(e),time=time.time());save(A/'recovery_state.json',state);raise
