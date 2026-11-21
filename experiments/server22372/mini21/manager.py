"""User-authorized Mini21-first dispatch on22372, no allocator cap."""
from pathlib import Path
import os,json,time,subprocess,fcntl,hashlib,traceback,socket
R=Path('/root/likeda');W=R/'dispatch_20261111_mini21';B=R/'runtime_20261108';P=R/'study_20261108/dLLM-dVLM-Phenomena';O=P/'outputs/p5l';W.mkdir(exist_ok=True)
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2));q.replace(p)
def sh(args):return subprocess.check_output(args,text=True)
def gpu_rows():
 return [dict(index=int(a),uuid=b.strip(),free_MiB=int(c)) for a,b,c in [line.split(',') for line in sh(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits']).splitlines() if line.strip()]]
def compute():return sh(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
lock=(W/'manager.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
condition=(B/'p5l/22372_fixed24.lock').open('a');fcntl.flock(condition,fcntl.LOCK_EX|fcntl.LOCK_NB)
state=dict(pid=os.getpid(),host=socket.gethostname(),started=time.time(),stage='preparing',running=None,fatal=None,allocator_cap_MiB=None,quality_pending=True,user_order='Mini21 first on22372; A800500 unchanged')
def status(**kw):state.update(kw,time=time.time());save(W/'state.json',state)
proc=None;gpu_lock=None;low_since=None
try:
 assert not (W/'failed.json').exists() and not (W/'acceptance/failed.json').exists(),'Preserve previous failure'
 assert not (O/'b2/attempt1').exists(),'Preserve existing diagnostic attempt'
 panel=json.loads((O/'b2_fixed_states.json').read_text());canonical=hashlib.sha256(json.dumps(panel,ensure_ascii=False,sort_keys=True).encode()).hexdigest();assert canonical=='e39f9a59ac90c6cc80a119e886867d446432029771c681398ca8407b484c814e' and len(panel['states'])==24
 idle={};chosen=None;(B/'p4').mkdir(exist_ok=True)
 while chosen is None:
  cards=gpu_rows();status(stage='waiting_stable_free40000_MiB',cards=cards,compute_list=compute())
  for g in sorted(cards,key=lambda x:[2,3,0,1].index(x['index'])):
   i=g['index'];f=(B/'p4'/f'gpu{i}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:idle.pop(i,None);f.close();continue
   if g['free_MiB']<40000:idle.pop(i,None)
   elif time.monotonic()-idle.setdefault(i,time.monotonic())>=60:chosen=g;gpu_lock=f;break
   fcntl.flock(f,fcntl.LOCK_UN);f.close()
  if chosen is None:time.sleep(5)
 save(W/'admission.json',dict(time=time.time(),gpu=chosen,stable_seconds=time.monotonic()-idle[chosen['index']],compute_list=compute(),allocator_cap_MiB=None,shared_GPU_admission=True,full_compute_empty=not bool(compute().strip()),panel_canonical_sha256=canonical))
 env=dict(os.environ,PYTHONHOME=str(R/'portable_python310'),CUDA_VISIBLE_DEVICES=chosen['uuid'],PHYSICAL_GPU=str(chosen['index']),MINI21_DISPATCH_LOCK_HELD='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(R/'cache/huggingface'),HF_MODULES_CACHE=str(R/'cache/huggingface/modules'),XDG_CACHE_HOME=str(R/'cache'),TORCH_HOME=str(R/'cache/torch'),TMPDIR=str(R/'tmp'),PYTHONPYCACHEPREFIX=str(R/'cache/pycache'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false')
 for p in ['cache/huggingface/modules','cache/torch','tmp','cache/pycache']:(R/p).mkdir(parents=True,exist_ok=True)
 for phase,script,args in [('acceptance','verify_host.py',[]),('fixed24','counterfactual.py',['--child','--gpu',str(chosen['index'])])]:
  if phase=='fixed24':
   gate=json.loads((W/'acceptance/complete.json').read_text());assert gate['samples']==3 and gate['all_native_traced_and_cross_host_ids_nfe_equal']
   ref=json.loads((B/'reference.json').read_text())
   for sample in ref['samples']:
    d=json.loads((W/'acceptance'/(sample['id']+'.json')).read_text());assert d['passed'] and len(d['runs'])==2
    assert all(x['ids']==sample['raw_ids'] and x['nfe']==sample['nfe'] for x in d['runs'])
  with (W/(phase+'.log')).open('xb') as log:
   proc=subprocess.Popen([str(R/'.envs/mini21/bin/python'),'-B','-u',str(W/script),*args],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(gpu_lock.fileno(),condition.fileno()))
   status(stage=phase,running=dict(pid=proc.pid,gpu=chosen['index'],script=script),compute_list=compute())
   while proc.poll() is None:
    time.sleep(3)
    if proc.poll() is not None:break
    cards=gpu_rows();free=next(g['free_MiB'] for g in cards if g['index']==chosen['index']);status(cards=cards,compute_list=compute())
    if free<4096 or time.time()-state['started']>7*86400:
     save(W/(phase+'_resource_abort.json'),dict(time=time.time(),free_MiB=free,own_child=proc.pid,reason='free_below4096_or_seven_day_limit'));proc.terminate()
     try:proc.wait(timeout=20)
     except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
     raise RuntimeError('Own child stopped by low-memory protection; preserve, no automatic retry')
   assert proc.returncode==0,f'{phase} child failed rc={proc.returncode}'
   status(stage=phase+'_done',running=None)
 assert (O/'b2/complete.json').exists()
 records=[json.loads((O/'b2/attempt1'/f'{i:03d}.json').read_text()) for i in range(24)]
 for case,d in zip(panel['states'],records):
  assert d['case']==case and d['native_proposed_confidence_and_next_state_equal'] and d['total_executed_nfe']==21 and len(d['results'])==5
  assert all(x['extra_nfe']==4 and len(x['trace'])==4 and x['state_restoration_passed'] for x in d['results'])
 save(W/'B3_analysis_required.json',dict(n=24,total_executed_nfe=504,all_fixed_states_and_budgets_audited=True,quality_pending=True,overall_complete=False))
 status(stage='B2_compute_complete_B3_quality_pending',running=None)
except Exception as exc:
 save(W/'failed.json',dict(time=time.time(),error=repr(exc),traceback=traceback.format_exc(),no_auto_retry=True));status(stage='failed_preserved',fatal=repr(exc),running=None);raise
finally:
 if proc is not None and proc.poll() is None:
  proc.terminate()
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
 if gpu_lock is not None:fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close()
