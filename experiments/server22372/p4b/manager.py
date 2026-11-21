"""P4B three component pilots then whole-condition100, shared resource admission."""
from pathlib import Path
import os,sys,json,time,subprocess,fcntl,hashlib,traceback
R=Path('/root/likeda');B=R/'runtime_20261108';W=R/'dispatch_20261111_p4b';P=R/'study_20261108/dLLM-dVLM-Phenomena';A=P/'outputs/p4/b/ablations';W.mkdir(exist_ok=True)
from worker import METHODS,done,target,ready

def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2));q.replace(p)
def sh(a):return subprocess.check_output(a,text=True)
def cards():return [dict(index=int(a),uuid=b.strip(),free_MiB=int(c)) for a,b,c in [x.split(',') for x in sh(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits']).splitlines()]]
def compute():return sh(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
lock=(W/'singleton.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(W/'locks').mkdir(exist_ok=True)
for t in [(phase,m) for phase in ['validation3','n100'] for m in METHODS]:assert not (target(t[0],t[1],32)/'attempt1').exists(),'Preserve earlier attempt'
running={};finished=set();idle={};fatal=None;started=time.time()
env0=dict(os.environ,**json.loads((B/'lladav_runview/runtime_environment.json').read_text()));env0.update(PYTHONHOME=str(R/'portable_python310'),HF_HOME=str(R/'cache/huggingface'),HF_MODULES_CACHE=str(R/'cache/huggingface/modules'),XDG_CACHE_HOME=str(R/'cache'),TORCH_HOME=str(R/'cache/torch'),TMPDIR=str(R/'tmp'),PYTHONPYCACHEPREFIX=str(R/'cache/pycache'),P4B_DISPATCH_LOCK_HELD='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false')
def status(stage,cs):save(W/'state.json',dict(time=time.time(),pid=os.getpid(),stage=stage,fatal=fatal,running=[dict(gpu=g,pid=x['p'].pid,phase=x['phase'],method=x['method']) for g,x in running.items()],finished=sorted(finished),cards=cs,compute_list=compute(),allocator_cap_MiB=None,P4B_complete=False,counterfactual_phase='not_yet_deployed_full_KV_hidden_hook_counter_RNG_required'))
def audit(phase,method):
 import gzip
 out=target(phase,method,32);expected=json.loads((B/'lladav_runview/images100.json').read_text())['files'][:3 if phase=='validation3' else 100];rows=[json.loads(l) for l in (out/'attempt1/native/outputs.jsonl').read_text().splitlines() if l.strip()];assert [x['image'] for x in rows]==expected and len(set(expected))==len(rows)
 for i,row in enumerate(rows):
  x=json.loads(gzip.decompress((out/'attempt1'/f'{i:03d}.json.gz').read_bytes()));assert x['passed'] and x['native_intermediate_states_equal'] and x['native_ids']==x['observed_ids']==row['ids'] and x['native_nfe']==x['observed_nfe']==32 and x['metrics']['termination']['unresolved_masks']==0
  for f in x['observations']['forwards']:assert f['full_input_shape'][1]==f['context']['prompt_length']+128 and f['context']['block_length']==128
 save(out/'independent_integrity_audit.json',dict(n=len(rows),all_fixed_IDs_NFE_intermediate_states_and_full_input_passed=True,formal=phase=='n100',counterfactual_full_state_not_claimed=True))
try:
 assert ready(),'New22372 IO gate incomplete'
 # Frozen endpoint metadata must already be copied and individually checked.
 ep=json.loads((W/'reused_endpoints/manifest.json').read_text());images=json.loads((B/'lladav_runview/images100.json').read_text())['files']
 for x in ep['files']:
  p=W/'reused_endpoints'/x['name'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'];rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()];assert len(rows)==100 and [r['image'] for r in rows]==images
 while True:
  cs=cards()
  for gpu,x in list(running.items()):
   rc=x['p'].poll()
   if rc is None:
    free=next(g['free_MiB'] for g in cs if g['index']==gpu)
    if free<4096 or time.time()-started>7*86400:
     save(x['out']/'resource_abort.json',dict(time=time.time(),free_MiB=free,own_child=x['p'].pid));x['p'].terminate();x['abort']=True
    continue
   if rc!=0:
    save(x['out']/'parent_failed.json',dict(time=time.time(),rc=rc,resource_abort=x.get('abort',False)));fatal=f'{x["phase"]}/{x["method"]} rc={rc}'
   else:
    try:audit(x['phase'],x['method']);finished.add(x['phase']+'/'+x['method'])
    except Exception as e:save(x['out']/'audit_failed.json',dict(error=repr(e)));fatal=repr(e)
   x['log'].close();x['gpu_lock'].close();x['task_lock'].close();del running[gpu];idle.pop(gpu,None)
  if fatal:
   status('blocked_preserved_failure',cs)
   if not running:break
   time.sleep(3);continue
  if all('n100/'+m in finished for m in METHODS):
   save(W/'ablation_analysis_required.json',dict(formal_conditions=3,n_per_condition=100,Cache_and_CoTApp_endpoints_reused=True,P4B_whole_complete=False,full_state_interventions_pending=True));status('three_ablation_compute_complete_counterfactual_required',cs);break
  phase='n100' if all('validation3/'+m in finished for m in METHODS) else 'validation3'
  for g in sorted(cs,key=lambda x:[2,3,0,1].index(x['index'])):
   gpu=g['index']
   if gpu in running:continue
   f=(B/'p4'/f'gpu{gpu}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:idle.pop(gpu,None);f.close();continue
   if g['free_MiB']<32000:idle.pop(gpu,None);f.close();continue
   if time.monotonic()-idle.setdefault(gpu,time.monotonic())<60:f.close();continue
   method=next((m for m in METHODS if phase+'/'+m not in finished and all(x['method']!=m or x['phase']!=phase for x in running.values())),None)
   if method is None:f.close();continue
   t=(W/'locks'/(phase+'_'+method+'.lock')).open('a');fcntl.flock(t,fcntl.LOCK_EX|fcntl.LOCK_NB);out=target(phase,method,32);out.mkdir(exist_ok=True,parents=True);assert not (out/'attempt1').exists() and not (out/'worker.log').exists()
   save(out/'admission.json',dict(time=time.time(),gpu=g,stable_seconds=time.monotonic()-idle[gpu],compute_list=compute(),allocator_cap_MiB=None))
   log=(out/'worker.log').open('xb');p=subprocess.Popen([str(R/'.envs/lladav/bin/python'),'-B','-u',str(W/'worker.py'),'--phase',phase,'--method',method,'--gpu',str(gpu)],env=dict(env0,CUDA_VISIBLE_DEVICES=g['uuid']),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(f.fileno(),t.fileno()));running[gpu]=dict(p=p,phase=phase,method=method,out=out,gpu_lock=f,task_lock=t,log=log);idle.pop(gpu,None)
  status('running_or_waiting',cs);time.sleep(3)
except Exception as exc:
 fatal=repr(exc);save(W/'controller_error.json',dict(time=time.time(),error=repr(exc),traceback=traceback.format_exc()));status('controller_error_preserved',cards());raise
