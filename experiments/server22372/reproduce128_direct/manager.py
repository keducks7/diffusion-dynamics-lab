"""FreshL512 fixedfinal500, five original arms, no A800 output reuse."""
from pathlib import Path
import os,json,time,subprocess,fcntl,hashlib,gzip,traceback
R=Path('/root/likeda');D=R/'reproduce512_20261111';W=D/'L128_direct_formal_20261111';B=R/'runtime_20261108';P=R/'study_20261108/dLLM-dVLM-Phenomena';OUT=P/'outputs/cotapp500_L128_fresh_22372_20261111/direct_formal';ARMS=['Vanilla','Cache','CoTA','CoTA++','Cache_AdjacentBan']
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2));q.replace(p)
def load(p):return json.loads(p.read_text())
def sh(a):return subprocess.check_output(a,text=True)
def cards():return [dict(index=int(a),uuid=b.strip(),free_MiB=int(c)) for a,b,c in [x.split(',') for x in sh(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits']).splitlines()]]
def compute():return sh(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
W.mkdir(exist_ok=True);(W/'locks').mkdir(exist_ok=True);single=(W/'singleton.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
TASKS=[dict(id=phase+'_'+arm,phase=phase,arm=arm,length=128,out=str(OUT/phase/arm),carried_sha256=hashlib.sha256((W/'carried'/f'{arm}.jsonl').read_bytes()).hexdigest()) for phase in ['formal500'] for arm in ARMS];save(W/'tasks.json',TASKS)
images=load(D/'images500.json')['files'];assert len(images)==len(set(images))==500
running={};finished=set();idle={};fatal=None;started=time.time()
env0=dict(os.environ,**load(B/'lladav_runview/runtime_environment.json'));env0.update(PYTHONHOME=str(R/'portable_python310'),PYTHONPATH=str(D/'train')+':'+str(D)+':'+str(P/'eval')+':'+str(P/'experiments/p2p3')+':'+str(P/'experiments/p4'),HF_HOME=str(R/'cache/huggingface'),HF_MODULES_CACHE=str(R/'cache/huggingface/modules'),XDG_CACHE_HOME=str(R/'cache'),TORCH_HOME=str(R/'cache/torch'),TMPDIR=str(R/'tmp'),PYTHONPYCACHEPREFIX=str(R/'cache/pycache'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
def status(stage,cs):save(W/'state.json',dict(time=time.time(),pid=os.getpid(),stage=stage,fatal=fatal,running=[dict(gpu=g,pid=x['p'].pid,task=x['t']['id'],phase=x['t']['phase'],arm=x['t']['arm'],out=x['t']['out']) for g,x in running.items()],finished=sorted(finished),cards=cs,compute_list=compute(),allocator_cap_MiB=None,output_root=str(OUT),formal_target_conditions=5,formal_target_rows=2500,A800_outputs_used=False,quality_pending=True))
def audit(t):
 out=Path(t['out']);m=load(out/'complete.json');assert m['n']==500 and m['extra_GPU_validation'] is False
 carried=[json.loads(l) for l in (W/'carried'/f"{t['arm']}.jsonl").read_text().splitlines() if l.strip()];seen={r['image'] for r in carried};selected=[x for x in images if x not in seen];files=sorted((out/'attempt1').glob('*.json.gz'));assert len(files)==len(selected)
 for i,p in enumerate(files):
  z=json.loads(gzip.decompress(p.read_bytes()));r=z['row'];assert r['image']==selected[i] and r['nfe']==128 and r['extra_validation_nfe']==0 and len(z['trace'])==128
 combined=[json.loads(l) for l in Path(m['output']).read_text().splitlines() if l.strip()];assert len(combined)==500 and [r['image'] for r in combined]==images and all(r['nfe']==128 for r in combined) and m['reused']==0
 save(out/'saved_output_integrity.json',dict(n=500,fixed_order_ID_NFE_checked_CPU_only=True,extra_GPU_validation=False,A800_outputs_used=False))

try:
 assert not list(OUT.glob('*/*/attempt1')),'Preserve previous attempts; no automatic retry'
 while not (D/'direct_formal_user_20261111/analysis_required.json').exists():
  q=load(D/'direct_formal_user_20261111/state.json')
  if q.get('fatal'):
   fatal='L512 preserved failure; L128 will not claim';status('waiting_L512_failure_resolution',cards());time.sleep(15);continue
  status('waiting_all_five_L512_formal_conditions',cards());time.sleep(10)

 for name,rev in [('LLaDA-V','a10ba1790083e10e07cfcab6e7be93e1823f5792'),('siglip2-so400m-patch14-384','e8e487298228002f3d8a82e0cd5c8ea9c567f57f')]:assert load(R/'Models'/name/'download_verified.json')['revision']==rev
 while True:
  cs=cards()
  for gpu,x in list(running.items()):
   rc=x['p'].poll()
   if rc is None:
    free=next(g['free_MiB'] for g in cs if g['index']==gpu)
    if free<4096 or time.time()-started>7*86400:
     save(Path(x['t']['out'])/'resource_abort.json',dict(time=time.time(),free_MiB=free,own_child=x['p'].pid));x['p'].terminate();x['abort']=True
    continue
   if rc!=0:save(Path(x['t']['out'])/'parent_failed.json',dict(time=time.time(),rc=rc,resource_abort=x.get('abort',False)));fatal=x['t']['id']+f' rc={rc}'
   else:
    try:audit(x['t']);finished.add(x['t']['id'])
    except Exception as exc:save(Path(x['t']['out'])/'audit_failed.json',dict(error=repr(exc)));fatal=repr(exc)
   x['log'].close();x['gpu_lock'].close();x['condition_lock'].close();del running[gpu];idle.pop(gpu,None)
  if fatal:
   status('blocked_preserved_failure',cs)
   if not running:break
   time.sleep(3);continue
  if all('formal500_'+a in finished for a in ARMS):save(W/'analysis_required.json',dict(formal_complete_conditions=5,rows=2500,length=128,A800_outputs_used=False,quality_pending=True,overall_complete=False));status('L512_compute_complete_analysis_quality_pending',cs);break
  phase='formal500'
  for g in sorted(cs,key=lambda x:[2,3,0,1].index(x['index'])):
   gpu=g['index']
   if gpu in running:continue
   f=(B/'p4'/f'gpu{gpu}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:idle.pop(gpu,None);f.close();continue
   if g['free_MiB']<32000:idle.pop(gpu,None);f.close();continue
   if time.monotonic()-idle.setdefault(gpu,time.monotonic())<60:f.close();continue
   task=next((t for t in TASKS if t['phase']==phase and t['id'] not in finished and all(x['t']['id']!=t['id'] for x in running.values())),None)
   if task is None:f.close();continue
   c=(W/'locks'/(task['id']+'.lock')).open('a');fcntl.flock(c,fcntl.LOCK_EX|fcntl.LOCK_NB);out=Path(task['out']);out.mkdir(parents=True,exist_ok=True);assert not (out/'attempt1').exists() and not (out/'worker.log').exists()
   save(out/'admission.json',dict(time=time.time(),gpu=g,stable_seconds=time.monotonic()-idle[gpu],compute_list=compute(),allocator_cap_MiB=None,A800_outputs_used=False))
   log=(out/'worker.log').open('xb');env=dict(env0,CUDA_VISIBLE_DEVICES=g['uuid'],PHYSICAL_GPU=str(gpu),COTAPP500_TASK=json.dumps(task));p=subprocess.Popen([str(R/'.envs/lladav/bin/python'),'-B','-u',str(W/'child.py')],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(f.fileno(),c.fileno()));running[gpu]=dict(p=p,t=task,log=log,gpu_lock=f,condition_lock=c);idle.pop(gpu,None)
  status('direct_formal_generation',cs);time.sleep(3)
except Exception as exc:
 fatal=repr(exc);save(W/'controller_error.json',dict(time=time.time(),error=repr(exc),traceback=traceback.format_exc()));status('controller_error_preserved',cards());raise
