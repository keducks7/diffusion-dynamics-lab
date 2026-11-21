from pathlib import Path
import os,json,time,subprocess,fcntl,gzip,traceback
R=Path('/root/likeda');W=R/'word_adjacent_20261116';B=R/'runtime_20261108';D=R/'reproduce512_20261111';P=R/'study_20261108/dLLM-dVLM-Phenomena';OUT=P/'outputs/word_adjacent_20261116'
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2));q.replace(p)
def load(p):return json.loads(p.read_text())
def cmd(a):return subprocess.check_output(a,text=True)
def cards():return [dict(index=int(a),uuid=b.strip(),free_MiB=int(c)) for a,b,c in [r.split(',') for r in cmd(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits']).splitlines()]]
def compute():return cmd(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'])
single=(W/'singleton.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB);(W/'locks').mkdir(exist_ok=True)
tasks=[dict(id=f'WordBan_L{L}',phase='formal500',arm='Cache_WordAdjacentBan',length=L,out=str(OUT/f'L{L}')) for L in [512,128,64]];save(W/'tasks.json',tasks);images=load(D/'images500.json')['files'];assert len(set(images))==500
running={};done=set();stable={};fatal=None
env0=dict(os.environ,**load(B/'lladav_runview/runtime_environment.json'));env0.update(PYTHONHOME=str(R/'portable_python310'),PYTHONPATH=str(W/'train')+':'+str(W)+':'+str(P/'eval'),HF_HOME=str(R/'cache/huggingface'),HF_MODULES_CACHE=str(R/'cache/huggingface/modules'),XDG_CACHE_HOME=str(R/'cache'),TORCH_HOME=str(R/'cache/torch'),TMPDIR=str(R/'tmp'),PYTHONPYCACHEPREFIX=str(R/'cache/pycache'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false',TRANSFORMERS_OFFLINE='1')
def audit(t):
 m=load(Path(t['out'])/'complete.json');rs=[json.loads(x) for x in Path(m['output']).read_text().splitlines()];assert len(rs)==500 and [r['image'] for r in rs]==images
 fs=sorted((Path(t['out'])/'attempt1').glob('*.json.gz'));assert len(fs)==500
 for i,f in enumerate(fs):
  z=json.loads(gzip.decompress(f.read_bytes()));r=z['row'];assert r['image']==images[i] and 0<r['nfe']<=t['length'] and len(z['trace'])==r['nfe'] and not r['content_metrics']['R1'] and r['extra_validation_nfe']==0
 save(Path(t['out'])/'integrity.json',dict(n=500,R1_positive=0,fixed_order_NFE_trace_checked=True,CPU_only=True))
for t in tasks:
 o=Path(t['out'])
 if (o/'complete.json').exists():audit(t);done.add(t['id'])
 elif (o/'attempt1').exists() or (o/'parent_failed.json').exists():fatal='Preserved preexisting attempt '+t['id']
while True:
 try:
  cs=cards()
  for gpu,x in list(running.items()):
   rc=x['p'].poll()
   if rc is None:
    if next(g['free_MiB'] for g in cs if g['index']==gpu)<4096 and not x.get('abort'):
     save(Path(x['t']['out'])/'resource_abort.json',dict(reason='free_below4096',pid=x['p'].pid));x['p'].terminate();x['abort']=True
    continue
   if rc:
    fatal=f"{x['t']['id']} rc={rc}";save(Path(x['t']['out'])/'parent_failed.json',dict(rc=rc,resource_abort=x.get('abort',False)))
   else:
    try:audit(x['t']);done.add(x['t']['id'])
    except Exception as e:fatal=repr(e);save(Path(x['t']['out'])/'audit_failed.json',dict(error=repr(e)))
   for key in ['log','lock','condition']:x[key].close()
   del running[gpu]
  assignment=load(W/'assignment.json') if (W/'assignment.json').exists() else dict(lengths=[512,128,64],gpus=[0,1])
  if not fatal:
   for g in cs:
    gpu=g['index']
    if gpu not in assignment['gpus'] or gpu in running:continue
    if g['free_MiB']<32000:stable.pop(gpu,None);continue
    if time.monotonic()-stable.setdefault(gpu,time.monotonic())<60:continue
    t=next((t for t in tasks if t['length'] in assignment['lengths'] and t['id'] not in done and all(x['t']['id']!=t['id'] for x in running.values())),None)
    if t is None:continue
    lock=(B/'p4'/f'gpu{gpu}.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();stable.pop(gpu,None);continue
    condition=(W/'locks'/f"{t['id']}.lock").open('a');fcntl.flock(condition,fcntl.LOCK_EX|fcntl.LOCK_NB)
    o=Path(t['out']);o.mkdir(parents=True,exist_ok=True);assert not (o/'attempt1').exists();save(o/'admission.json',dict(gpu=g,stable_seconds=time.monotonic()-stable[gpu],compute_list=compute(),allocator_cap=None))
    log=(o/'worker.log').open('xb');env=dict(env0,CUDA_VISIBLE_DEVICES=g['uuid'],PHYSICAL_GPU=str(gpu),COTAPP500_TASK=json.dumps(t));p=subprocess.Popen([str(R/'.envs/lladav/bin/python'),'-B','-u',str(W/'child.py')],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=(lock.fileno(),condition.fileno()));running[gpu]=dict(p=p,t=t,log=log,lock=lock,condition=condition);stable.pop(gpu,None)
  stage='failed_preserved' if fatal else ('compute_complete' if len(done)==3 else 'running_or_waiting_stable_memory')
  save(W/'state.json',dict(time=time.time(),pid=os.getpid(),stage=stage,fatal=fatal,finished=sorted(done),assignment=assignment,running=[dict(gpu=g,pid=x['p'].pid,task=x['t']) for g,x in running.items()],cards=cs,compute_list=compute()))
  if not running and (fatal or len(done)==3):
   if not fatal:save(W/'analysis_required.json',dict(conditions=3,rows=1500,compute_complete=True,analysis_pending=True))
   break
 except Exception as e:
  fatal=repr(e);save(W/'controller_error.json',dict(error=repr(e),traceback=traceback.format_exc()))
  if not running:raise
 time.sleep(3)
