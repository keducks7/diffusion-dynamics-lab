from pathlib import Path
import os,json,time,subprocess,fcntl,hashlib,traceback
R=Path('/root/lkd');S=R/'resume_20261109';D=S/'cotapp500_20261109';P=R/'study_20261108/dLLM-dVLM-Phenomena';B=R/'runtime_20261108'
single=(D/'manager.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (D/'state.json').exists():
 old=json.loads((D/'state.json').read_text())
 for x in old.get('running',[]):
  p=Path('/proc')/str(x['pid'])/'cmdline'
  assert not (p.exists() and str(D/'child.py').encode() in p.read_bytes()),'Previous real child retained; no duplicate manager'
tasks=json.loads((D/'tasks.json').read_text());running={};since={};fatal=None
assert json.loads((D/'cpu_readiness.json').read_text())['passed']
def save(p,x):
 p=Path(p);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def hold_new_claims(reason):
 evidence=dict(reason=reason,source='cotapp500_failure',time=time.time(),release_requires_diagnosis=True)
 save(D/'failure_hold.json',evidence)
 # Existing P5/baseline controllers already honor this shared new-claim hold.
 try:
  with (S/'P4B_priority_hold.json').open('x') as f:json.dump(evidence,f,indent=2)
 except FileExistsError:pass
def done(t):
 try:
  d=json.loads((Path(t['out'])/'complete.json').read_text())
  if t['phase']=='pilot3':return d['n']==3 and d['all_native_trace_ID_NFE_equal'] and not d['formal_counted']
  rows=[json.loads(l) for l in Path(d['output']).read_text().splitlines() if l.strip()];images=json.loads((D/'images500.json').read_text())['files']
  return d['n']==500 and d['fixed_order_IDs_audited'] and len(rows)==len({x['image'] for x in rows})==500 and [x['image'] for x in rows]==images
 except (OSError,KeyError,ValueError):return False
def priority():
 try:
  s=json.loads((S/'state.json').read_text())
  if s.get('fatal'):return False,'waiting_existing_P4_failure_resolution'
  parent_cmd=Path('/proc')/str(s['pid'])/'cmdline'
  main_alive=parent_cmd.exists() and str(S/'manager.py').encode() in parent_cmd.read_bytes()
  finished_cleanly=not s.get('running') and not s.get('remaining_tasks')
  if not main_alive and not finished_cleanly:return False,'waiting_actual_main_controller'
  for x in s.get('running',[]):
   child_cmd=Path('/proc')/str(x['pid'])/'cmdline'
   if not child_cmd.exists() or str(S/'run_child.py').encode() not in child_cmd.read_bytes():return False,'waiting_main_child_state_refresh'
  if (S/'P4B_priority_hold.json').exists():return False,'waiting_P4B_priority'
  if json.loads((S/'baseline/state.json').read_text()).get('fatal'):return False,'waiting_existing_baseline_failure_resolution'
  for m in ['Vanilla','Cache','CoTA++']:
   for steps in [32,128]:
    pilot=json.loads((P/'outputs/p4/a/validation3'/f'{m}_B32_S{steps}/complete.json').read_text())
    if not pilot.get('all_native_observer_ids_nfe_equal'):return False,'waiting_P4_pilots'
    f=P/'outputs/p4/a/n100'/f'{m}_B32_S{steps}'
    if not (f/'complete.json').exists() and not (f/'attempt1').exists():return False,'waiting_unclaimed_P4_A_tasks'
  if not json.loads((B/'p4/lladav_replay/complete.json').read_text()).get('all_native_observer_and_old_P2_ids_nfe_equal'):return False,'waiting_model_IO'
  return True,'waiting_sufficient_shared_memory'
 except (OSError,KeyError,ValueError):return False,'waiting_P4_dependencies'
def scan():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True,timeout=20)
 co=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True,timeout=20)
 return [dict(gpu=int(a[0]),uuid=a[1].strip(),free=int(a[2])) for a in [l.split(',') for l in raw.splitlines()]],co
try:
 while True:
  for gpu,x in list(running.items()):
   rc=x['proc'].poll()
   if rc is None:continue
   if rc!=0 or not done(x['task']):fatal='Preserved failure '+x['task']['id'];save(Path(x['task']['out'])/'parent_failed.json',dict(error=fatal,rc=rc,resource_abort=x.get('abort'),time=time.time()));hold_new_claims(fatal)
   x['log'].close();x['condition_lock'].close();x['lock'].close();del running[gpu]
  can,stage=priority();cards,compute=scan();policy=json.loads((S/'policy.json').read_text());now=time.monotonic()
  if list((P/'outputs/cotapp500').rglob('failed.json')) or list((P/'outputs/cotapp500').rglob('parent_failed.json')):fatal=fatal or 'Preserved suite failure; no retry'
  for c in cards:
   g=c['gpu']
   if g not in policy['allowed_gpus']:continue
   if g in running:
    x=running[g]
    if (c['free']<4096 or time.time()-x['started']>7*86400) and not x.get('abort'):x['abort']='Own task low-memory or seven-day limit';x['abort_time']=time.time();x['proc'].terminate()
    if x.get('abort') and x['proc'].poll() is None and time.time()-x['abort_time']>20:x['proc'].kill()
    continue
   if c['free']<32000:since.pop(g,None)
   else:since.setdefault(g,now)
   if fatal or not can or now-since.get(g,now)<60:continue
   pilots_complete=all(done(t) for t in tasks if t['phase']=='pilot3')
   pending=[t for t in tasks if not done(t) and not any(x['task']['id']==t['id'] for x in running.values()) and (t['phase']=='pilot3' or pilots_complete)]
   if not pending:continue
   lock=(B/'p4'/f'gpu{g}.lock').open('a')
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lock.close();continue
   t=pending[0];(D/'locks').mkdir(exist_ok=True);condition_lock=(D/'locks'/(hashlib.sha256(t['id'].encode()).hexdigest()+'.lock')).open('a')
   try:fcntl.flock(condition_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:condition_lock.close();lock.close();continue
   out=Path(t['out']);out.mkdir(parents=True,exist_ok=True)
   assert not (out/'attempt1').exists() and not (out/'worker.log').exists(),'Partial retained; no new attempt'
   fresh,co=scan();c=next(q for q in fresh if q['gpu']==g)
   if c['free']<32000:condition_lock.close();lock.close();since.pop(g,None);continue
   cap=min(policy['allocator_cap_max_MiB']['lladav'],c['free']-6144);log=(out/'worker.log').open('x')
   cache=dict(TMPDIR=str(R/'tmp'),XDG_CACHE_HOME=str(R/'.cache'),HF_HOME=str(R/'.cache/huggingface'),HF_MODULES_CACHE=str(R/'.cache/huggingface/modules'),TORCH_HOME=str(R/'.cache/torch'),TRITON_CACHE_DIR=str(R/'.cache/triton'),TORCH_EXTENSIONS_DIR=str(R/'.cache/torch_extensions'),CUDA_CACHE_PATH=str(R/'.cache/cuda'),MPLCONFIGDIR=str(R/'.cache/matplotlib'),PYTHONDONTWRITEBYTECODE='1')
   env=dict(os.environ,**json.loads((B/'lladav_runview/runtime_environment.json').read_text()),**cache,CUDA_VISIBLE_DEVICES=c['uuid'],PHYSICAL_GPU=str(g),ALLOCATOR_CAP_MIB=str(cap),COTAPP500_TASK=json.dumps(t),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
   proc=subprocess.Popen([str(R/'.envs/lladav/bin/python'),'-u',str(D/'child.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=(lock.fileno(),condition_lock.fileno()))
   save(out/'admission.json',dict(task=t,gpu=g,uuid=c['uuid'],free_MiB=c['free'],cap_MiB=cap,stable_seconds=now-since[g],compute_list=co,child_pid=proc.pid,shared_GPU=True,time=time.time()))
   running[g]=dict(task=t,proc=proc,log=log,lock=lock,condition_lock=condition_lock,started=time.time());since.pop(g,None);print('START',t['id'],g,proc.pid,flush=True)
  save(D/'state.json',dict(time=time.time(),pid=os.getpid(),stage='blocked_preserved_suite_failure' if fatal else stage,fatal=fatal,completed=[t['id'] for t in tasks if done(t)],running=[dict(gpu=g,pid=x['proc'].pid,task=x['task']['id']) for g,x in running.items()],tasks=len(tasks),formal_conditions=15,quality_pending=True,compute_list=compute))
  if all(done(t) for t in tasks):save(D/'analysis_required.json',dict(all15_formal_complete=True,quality_pending=True,overall_complete=False));break
  if fatal and not running:break
  time.sleep(10)
except Exception as exc:
 save(D/'controller_error.json',dict(error=repr(exc),traceback=traceback.format_exc(),time=time.time(),running=[dict(gpu=g,pid=x['proc'].pid) for g,x in running.items()]));hold_new_claims(repr(exc));raise
