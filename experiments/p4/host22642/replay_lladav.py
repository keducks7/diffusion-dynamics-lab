"""Fixed original P2 replay gate only. Never launches P4 formal or baseline jobs."""
import argparse,fcntl,gzip,json,os,runpy,subprocess,sys,time
from pathlib import Path
B=Path('/root/likeda/p2p3-22642');R=B/'p4/lladav_replay';PY=B/'lladav_snapshot_env/bin/python'

def save(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2,allow_nan=False));q.replace(p)
def flags(method):
 if method=='Vanilla':return ['--mode','baseline']
 if method=='Cache':return ['--mode','dllm_cache']
 if method=='CoTA++':return ['--mode','dllm_cache','--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--dar_r','4','--dar_mode','legacy','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5']
 raise ValueError(method)
def pids(gpu):
 return {int(s) for s in subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).splitlines() if s.strip().isdigit()}
def replay_equal(reference,ids,nfe,traced_nfe,has_trace):
 return ids==reference['ids'] and nfe==traced_nfe==reference['nfe'] and has_trace

def child(method,gpu):
 import torch
 assert json.loads((B/'lladav_snapshot_env/snapshot_verified.json').read_text())['torch']=='2.4.1+cu121'
 assert not pids(gpu), 'GPU acquired by another process; stop before model loading'
 guard=torch.empty(1024*1024,dtype=torch.uint8,device='cuda:0');torch.cuda.synchronize()
 assert not pids(gpu)-{os.getpid()},'Foreign GPU owner after context admission'
 sys.path[:0]=[str(B/'lladav_runview/runtime/train'),str(B/'lladav_runtime_source/eval'),str(B/'lladav_runtime_source/p2p3'),str(B/'p4')]
 from llava.model import builder
 from common import seed,metrics
 from lladav_observer import LLaDAVObserver
 spec=json.loads((B/'p2_replay_reference.json').read_text());refs=spec['conditions'][method]
 out=R/(method+'_S32_B128');attempt=out/'attempt1';attempt.mkdir(parents=True,exist_ok=False)
 import hashlib,socket
 execution=dict(time=time.time(),host=socket.gethostname(),pid=os.getpid(),parent_pid=os.getppid(),gpu_physical_index=gpu,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),device_name=torch.cuda.get_device_name(0),python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,child_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),observer_sha256=hashlib.sha256((B/'p4/lladav_observer.py').read_bytes()).hexdigest(),runview_prepared_sha256=hashlib.sha256((B/'lladav_runview/prepared.json').read_bytes()).hexdigest())
 save(out/'execution.json',execution)

 original=builder.load_pretrained_model;seen=[]
 def loader(*args,**kw):
  result=original(*args,**kw);tok,model=result[:2];native=model.generate
  execution.update(model_dtype=str(next(model.parameters()).dtype),model_class=type(model).__name__,requested_attn_implementation=kw.get('attn_implementation'));save(out/'execution.json',execution)
  def observed(*args,**kw):
   assert not pids(gpu)-{os.getpid()},'Foreign GPU owner; preserve and stop own replay'
   count={'n':0};h=model.model.register_forward_pre_hook(lambda m,a:count.__setitem__('n',count['n']+1))
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   try:ref=native(*args,**kw);torch.cuda.synchronize()
   finally:h.remove()
   reference_seconds=time.perf_counter()-start;reference_ids=ref[0].detach().cpu().tolist()
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   with LLaDAVObserver(model) as observer:answer=native(*args,**kw)
   torch.cuda.synchronize();seconds=time.perf_counter()-start;ids=answer[0].detach().cpu().tolist();data=observer.result();expected=refs[len(seen)]
   score=metrics(ids,tok,{tok.convert_tokens_to_ids('<|eot_id|>')},126336)
   passed=reference_ids==ids and replay_equal(expected,ids,count['n'],data['nfe'],bool(data['trace'])) and score['termination']['unresolved_masks']==0
   record=dict(method=method,image=expected['image'],passed=passed,old_reference=expected,native_ids=reference_ids,observed_ids=ids,native_nfe=count['n'],observed_nfe=data['nfe'],actual_executed_nfe=count['n']+data['nfe'],reference_seconds=reference_seconds,observer_seconds=seconds,metrics=score,observations=data,formal_counted=False,timing_note='Driver timing includes native and observer runs; no controlled speed claim')
   with gzip.open(attempt/(f'{len(seen):03d}.json.gz'),'xt',compresslevel=1,encoding='utf8') as stream:json.dump(record,stream,allow_nan=False)
   assert passed,'Restored native/observer/old P2 IDs or NFE mismatch; preserve, no formal release'
   seen.append(record);print('REPLAY_PASSED',method,expected['image'],count['n'],flush=True);return answer
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 sys.argv=['paper_driver','--images',str(B/'lladav_runview/images100.json'),'--length','128','--block','128','--steps','32','--limit','3','--out',str(attempt/'native'),*flags(method)]
 try:runpy.run_path(str(B/'lladav_runview/paper_driver.py'),run_name='__main__')
 finally:builder.load_pretrained_model=original
 rows=[json.loads(l) for l in (attempt/'native/outputs.jsonl').read_text().splitlines() if l.strip()]
 assert len(seen)==len(rows)==3 and [x['image'] for x in rows]==[x['image'] for x in refs]
 save(out/'complete.json',dict(samples=3,method=method,block=128,length=128,steps_total=32,seed=0,native_observer_and_saved_P2_ids_nfe_equal=True,formal_counted=False,scope='Recovered model IO and read-only observer replay only; P4-C and B32-specific gates remain required'))
 assert guard.numel()==1024*1024

def parent():
 R.mkdir(parents=True,exist_ok=True);single=(R/'waiter.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert (B/'lladav_runview/prepared.json').exists() and (B/'lladav_snapshot_env/snapshot_verified.json').exists()
 for method in ['Vanilla','Cache','CoTA++']:
  out=R/(method+'_S32_B128')
  if (out/'complete.json').exists():continue
  assert not (out/'failed.json').exists() and not (out/'attempt1').exists(),'Preserved failed/partial replay; manual diagnosis required'
  idle={};selected=None;gpu_lock=None
  save(R/'state.json',dict(stage='waiting_stable_idle_gpu',pid=os.getpid(),method=method,stable_seconds=60,formal_started=False))
  while selected is None:
   for gpu in range(4):
    f=(B/'p4'/f'gpu{gpu}.lock').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:idle.pop(gpu,None);f.close();continue
    if pids(gpu):idle.pop(gpu,None)
    elif time.monotonic()-idle.setdefault(gpu,time.monotonic())>=60:selected=gpu;gpu_lock=f;break
    fcntl.flock(f,fcntl.LOCK_UN);f.close()
   if selected is None:time.sleep(10)
  assert not pids(selected),'GPU admission race; preserve and stop'
  uid=subprocess.check_output(['nvidia-smi','-i',str(selected),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  out.mkdir(exist_ok=True);env=dict(os.environ,**json.loads((B/'lladav_runview/runtime_environment.json').read_text()),CUDA_VISIBLE_DEVICES=uid,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
  proc=None
  try:
   with (out/'worker.log').open('xb') as log:
    proc=subprocess.Popen([str(PY),'-u',__file__,'--child','--method',method,'--gpu',str(selected)],env=env,stdout=log,stderr=subprocess.STDOUT)
    save(R/'state.json',dict(stage='native_observer_replay',pid=os.getpid(),child_pid=proc.pid,gpu=selected,method=method,formal_started=False))
    while proc.poll() is None:
     time.sleep(3)
     if proc.poll() is not None:break
     foreign=pids(selected)-{proc.pid}
     if foreign:
      save(out/'resource_conflict.json',dict(time=time.time(),foreign_pids=sorted(foreign),own_child=proc.pid,action='stop only this newly launched replay child; preserve all outputs'))
      proc.terminate()
      try:proc.wait(timeout=20)
      except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
      break
   assert proc.returncode==0 and (out/'complete.json').exists(),'Replay failed; preserve evidence, no automatic retry'
  except Exception as exc:
   save(out/'failed.json',dict(error=repr(exc),time=time.time()));raise
  finally:
   if proc is not None and proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
   fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close()
 save(R/'complete.json',dict(methods=['Vanilla','Cache','CoTA++'],samples_per_method=3,all_native_observer_and_old_P2_ids_nfe_equal=True,formal_counted=False,P4_C_gate_bypassed=False))
 save(R/'state.json',dict(stage='replay_complete_no_formal_started',pid=os.getpid()))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--child',action='store_true');ap.add_argument('--method',choices=['Vanilla','Cache','CoTA++']);ap.add_argument('--gpu',type=int,choices=range(4));args=ap.parse_args()
 try:
  if args.child:child(args.method,args.gpu)
  else:parent()
 except BlockingIOError:raise SystemExit('Existing replay waiter owns lock')
 except Exception as exc:save(R/'state.json',dict(stage='failed_preserved',error=repr(exc),pid=os.getpid(),time=time.time()));raise
