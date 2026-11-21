"""One idle GPU per independent P4-A condition. Immutable P2 endpoints are reused."""
import argparse,collections,fcntl,gzip,json,os,runpy,subprocess,sys,time
from pathlib import Path
from replay_lladav import flags,pids,save
B=Path('/root/likeda/p2p3-22642');P=Path('/root/likeda/dLLM-dVLM-Phenomena');R=P/'outputs/p4/a';PY=B/'lladav_snapshot_env/bin/python'
CELLS=[(m,s) for s in [32,128] for m in ['Vanilla','Cache','CoTA++']]
def label(method,steps):return f'{method}_B32_S{steps}'
def target(phase,method,steps):return R/phase/label(method,steps)
def c_gate(data):return data.get('conditions')==12 and data.get('samples_per_condition')==164 and data.get('native_ID_NFE_audit') is True and data.get('fixed_ID_audit') is True and data.get('raw_and_content_metrics') is True
def ready():
 c=P/'outputs/p4/c/complete.json';replay=B/'p4/lladav_replay/complete.json'
 return c.exists() and replay.exists() and c_gate(json.loads(c.read_text())) and json.loads(replay.read_text()).get('all_native_observer_and_old_P2_ids_nfe_equal') is True and (B/'lladav_snapshot_env/snapshot_verified.json').exists()
def done(phase,method,steps,root=R):
 folder=root/phase/label(method,steps);marker=folder/'complete.json';native=folder/'attempt1/native/outputs.jsonl'
 if not marker.exists() or not native.exists():return False
 data=json.loads(marker.read_text());n=3 if phase=='validation3' else 100
 if not (data.get('n')==n and data.get('method')==method and data.get('steps_total')==steps and data.get('length')==128 and data.get('block_length')==32 and data.get('seed')==0 and data.get('all_native_observer_ids_nfe_equal') is True and data.get('commit_scope_and_full_input_extent_audited') is True and data.get('cross_block_observed') is True and data.get('formal_counted')==(phase=='n100')):return False
 rows=[json.loads(line) for line in native.read_text().splitlines() if line.strip()]
 return len(rows)==len({r['image'] for r in rows})==n and all(isinstance(r.get('ids'),list) and r['ids'] for r in rows)
def phase_needed(root=R):
 if not all(done('validation3',m,s,root) for m,s in CELLS):return 'validation3'
 return 'n100'
def commit_positions(step,mask=126336):
 return [p for p in step['positions'] if 0<=p<min(len(step['before']),len(step['after'])) and step['before'][p]==mask and step['after'][p]!=mask]

def child(phase,method,steps,gpu):
 assert ready(),'C/model/observer replay gates incomplete'
 if phase=='n100':assert all(done('validation3',m,s) for m,s in CELLS),'All six B32 pilot conditions required first'
 import torch
 assert not pids(gpu),'Foreign GPU owner; stop before model loading'
 guard=torch.empty(1024*1024,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize();assert not pids(gpu)-{os.getpid()}
 sys.path[:0]=[str(B/'lladav_runview/runtime/train'),str(B/'lladav_runtime_source/eval'),str(B/'lladav_runtime_source/p2p3'),str(B/'p4')]
 from llava.model import builder
 from common import metrics,seed
 from analyze_editing import content_metrics
 from lladav_observer import LLaDAVObserver
 out=target(phase,method,steps);attempt=out/'attempt1';attempt.mkdir(parents=True,exist_ok=False)
 import hashlib,socket
 execution=dict(time=time.time(),host=socket.gethostname(),pid=os.getpid(),parent_pid=os.getppid(),gpu_physical_index=gpu,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),device_name=torch.cuda.get_device_name(0),python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,child_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),observer_sha256=hashlib.sha256((B/'p4/lladav_observer.py').read_bytes()).hexdigest(),runview_prepared_sha256=hashlib.sha256((B/'lladav_runview/prepared.json').read_bytes()).hexdigest())
 save(out/'execution.json',execution)

 limit=3 if phase=='validation3' else 100;images=json.loads((B/'lladav_runview/images100.json').read_text())['files'][:limit]
 original=builder.load_pretrained_model;seen=[]
 def loader(*args,**kw):
  result=original(*args,**kw);tok,model=result[:2];native=model.generate
  execution.update(model_dtype=str(next(model.parameters()).dtype),model_class=type(model).__name__,requested_attn_implementation=kw.get('attn_implementation'));save(out/'execution.json',execution)
  def observed(*args,**kw):
   assert not pids(gpu)-{os.getpid()},'Foreign GPU owner; preserve this attempt'
   count={'n':0};handle=model.model.register_forward_pre_hook(lambda m,a:count.__setitem__('n',count['n']+1))
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   try:reference=native(*args,**kw);torch.cuda.synchronize()
   finally:handle.remove()
   ref_seconds=time.perf_counter()-start;ref_ids=reference[0].detach().cpu().tolist()
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   with LLaDAVObserver(model) as observer:answer=native(*args,**kw)
   torch.cuda.synchronize();trace_seconds=time.perf_counter()-start;ids=answer[0].detach().cpu().tolist();data=observer.result()
   score=metrics(ids,tok,{tok.convert_tokens_to_ids('<|eot_id|>')},126336);content=content_metrics(score['text'])
   passed=ids==ref_ids and count['n']==data['nfe'] and bool(data['trace']) and score['termination']['unresolved_masks']==0
   ctx={r['forward']:r['context'] for r in data['forwards']};commits=[]
   for step in data['trace']:
    positions=commit_positions(step);lo,hi=ctx[step['forward']]['active_generated']
    passed=passed and all(lo<=p<hi for p in positions)
    commits.append(dict(forward=step['forward'],block=step['block'],positions=positions,count=len(positions)))
   costs=dict(qkv_projection_input_tokens={name:sum(r['input_tokens'] for r in data['projections'] if r['projection']==name) for name in ['q','k','v']},
       kv_partition_write_events=dict(collections.Counter(r['partition'] for r in data['cache_events'] if r['action']=='set' and r.get('feature')=='kv_cache')),
       kv_full_partition_write_events=dict(collections.Counter(r['partition'] for r in data['cache_events'] if r['action']=='set' and r.get('feature')=='kv_cache' and r.get('write_scope_basis')=='full_partition_refresh')),
       adaptive_selected_token_layer_events=sum(sum(len(z) for z in r['generated_positions']) for r in data['refresh']))
   covered=set(score['R1_positions'])|{i for span in score['R2_spans'] for i in range(span['start'],span['end'])}
   summary=dict(image=images[len(seen)],method=method,steps_total=steps,block_length=32,passed=passed,ids_equal=ids==ref_ids,native_nfe=count['n'],observed_nfe=data['nfe'],actual_executed_nfe=count['n']+data['nfe'],native_seconds=ref_seconds,observer_seconds=trace_seconds,metrics=score,content_metrics=content,token_repeat_coverage_R1_R2=len(covered)/len(score['ids']) if score['ids'] else None,commit_counts=commits,costs=costs,cross_block_observed=any(r['context']['block_index']>0 for r in data['forwards']),context_lengths_match=all(r['context']['sequence_length']==r['context']['prompt_length']+128 and r['context']['block_length']==32 for r in data['forwards']))
   passed=passed and summary['context_lengths_match'];summary['passed']=passed
   record=dict(**summary,native_ids=ref_ids,observed_ids=ids,observations=data,phase=phase,seed=0,temperature=0,formal_counted=phase=='n100',timing_note='Native and observer each execute the original sampler; driver elapsed includes both and logging. Algorithm NFE and extra observation NFE reported separately; projection counts are input tokens, not FLOPs.')
   with gzip.open(attempt/(f'{len(seen):03d}.json.gz'),'xt',compresslevel=1,encoding='utf8') as stream:json.dump(record,stream,ensure_ascii=False,allow_nan=False)
   assert passed,'Native/observer IDs,NFE,commit scope or context mismatch; preserve and stop'
   seen.append(summary);print('P4A_ROW',phase,method,steps,summary['image'],count['n'],flush=True);return answer
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 sys.argv=['paper_driver','--images',str(B/'lladav_runview/images100.json'),'--length','128','--block','32','--steps',str(steps),'--limit',str(limit),'--out',str(attempt/'native'),*flags(method)]
 try:runpy.run_path(str(B/'lladav_runview/paper_driver.py'),run_name='__main__')
 finally:builder.load_pretrained_model=original
 rows=[json.loads(l) for l in (attempt/'native/outputs.jsonl').read_text().splitlines() if l.strip()]
 assert len(rows)==len(seen)==len(set(r['image'] for r in rows))==limit and [r['image'] for r in rows]==images
 assert any(s['cross_block_observed'] for s in seen),'Pilot lacked a cross-block input; retain evidence and diagnose coverage before release'
 save(out/'observed_summary.json',dict(samples=seen,scope='Original dLLM-Cache; no Block KV Cache substitution',cost_units='Native model forwards, extra observer forwards, per-layer KV partition writes, adaptive selected token-layer events, Q/K/V projection input-token counts including selection overhead'))
 save(out/'complete.json',dict(n=limit,method=method,steps_total=steps,length=128,block_length=32,seed=0,temperature=0,all_native_observer_ids_nfe_equal=True,commit_scope_and_full_input_extent_audited=True,cross_block_observed=True,formal_counted=phase=='n100'))
 assert guard.numel()==1024*1024

def worker(gpu):
 R.mkdir(parents=True,exist_ok=True);(R/'locks').mkdir(exist_ok=True)
 single=(R/'locks'/f'worker_gpu{gpu}.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=R/f'gpu{gpu}_state.json';idle=None
 while True:
  if list(R.glob('validation3/*/failed.json')) or list(R.glob('n100/*/failed.json')):raise RuntimeError('Preserved failed condition blocks further claims')
  if not ready():
   save(state,dict(stage='waiting_C_and_restored_model_observer_gates',pid=os.getpid(),gpu=gpu,formal_started=False));time.sleep(20);continue
  if all(done('n100',m,s) for m,s in CELLS):save(state,dict(stage='six_new_conditions_complete',pid=os.getpid()));return
  lock=(B/'p4'/f'gpu{gpu}.lock').open('a')
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:lock.close();idle=None;time.sleep(10);continue
  if pids(gpu):idle=None
  elif idle is None:idle=time.monotonic()
  if idle is None or time.monotonic()-idle<60:
   fcntl.flock(lock,fcntl.LOCK_UN);lock.close();save(state,dict(stage='waiting_stable_idle_gpu',pid=os.getpid(),gpu=gpu));time.sleep(10);continue
  phase=phase_needed();chosen=None;claim=None
  for method,steps in CELLS:
   out=target(phase,method,steps)
   if done(phase,method,steps):continue
   candidate=(R/'locks'/f'{phase}_{label(method,steps)}.lock').open('a')
   try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:candidate.close();continue
   if done(phase,method,steps):candidate.close();continue
   assert not (out/'attempt1').exists() and not (out/'worker.log').exists(),'Unfinished attempt retained; inspect before rerun'
   chosen=(method,steps);claim=candidate;break
  if chosen is None:fcntl.flock(lock,fcntl.LOCK_UN);lock.close();time.sleep(10);continue
  method,steps=chosen;out=target(phase,method,steps);out.mkdir(parents=True,exist_ok=True)
  uid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  env=dict(os.environ,**json.loads((B/'lladav_runview/runtime_environment.json').read_text()),CUDA_VISIBLE_DEVICES=uid,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');proc=None
  try:
   assert not pids(gpu),'GPU admission race'
   with (out/'worker.log').open('xb') as log:
    proc=subprocess.Popen([str(PY),'-u',__file__,'--child','--gpu',str(gpu),'--phase',phase,'--method',method,'--steps',str(steps)],env=env,stdout=log,stderr=subprocess.STDOUT)
    save(state,dict(stage='running',pid=os.getpid(),child_pid=proc.pid,gpu=gpu,phase=phase,condition=label(method,steps)))
    while proc.poll() is None:
     time.sleep(3)
     if proc.poll() is not None:break
     foreign=pids(gpu)-{proc.pid}
     if foreign:
      save(out/'resource_conflict.json',dict(foreign_pids=sorted(foreign),own_child=proc.pid,time=time.time()));proc.terminate();break
    if proc.poll() is None:
     try:proc.wait(timeout=20)
     except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
   assert proc.returncode==0 and done(phase,method,steps),'Condition failed; preserve all outputs'
  except Exception as exc:save(out/'failed.json',dict(error=repr(exc),time=time.time()));raise
  finally:
   if proc is not None and proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
   fcntl.flock(claim,fcntl.LOCK_UN);claim.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close();idle=None
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,choices=range(4),required=True);ap.add_argument('--child',action='store_true');ap.add_argument('--phase',choices=['validation3','n100']);ap.add_argument('--method',choices=['Vanilla','Cache','CoTA++']);ap.add_argument('--steps',type=int,choices=[32,128]);a=ap.parse_args()
 try:
  if a.child:child(a.phase,a.method,a.steps,a.gpu)
  else:worker(a.gpu)
 except BlockingIOError:raise SystemExit('Existing GPU condition worker owns lock')
 except Exception as exc:save(R/f'gpu{a.gpu}_state.json',dict(stage='failed_preserved',error=repr(exc),pid=os.getpid(),time=time.time()));raise
