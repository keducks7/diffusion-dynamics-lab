"""One independent P5-V condition per idle GPU, using immutable original P2 outputs."""
import argparse,fcntl,gzip,hashlib,json,os,runpy,subprocess,sys,time
from pathlib import Path
B=Path('/root/likeda/p2p3-22642');P=Path('/root/likeda/dLLM-dVLM-Phenomena');R=P/'outputs/p5v';PY=B/'lladav_snapshot_env/bin/python'
sys.path[:0]=[str(B),str(B/'p5v')]
from replay_lladav import flags,pids,save
from repair_core import ARMS,run_branch
CELLS=[(m,s) for s in [64,32,128] for m in ['Vanilla','CoTA++']]
def label(m,s):return f'{m}_S{s}'
def complete(phase,m,s):
 p=R/phase/label(m,s)/'complete.json'
 if not p.exists():return False
 d=json.loads(p.read_text());return d.get('n')==(10 if phase=='smoke10' else 100) and d.get('state_eos_mask_KV_checks_passed') is True and d.get('original_outputs_reused') is True

def priority_ready():
 # Restore/observer acceptance has first claim; P4 pilots and pending formal tasks precede P5.
 if not (B/'p4/lladav_replay/complete.json').exists():return False
 a=P/'outputs/p4/a'
 for s in [32,128]:
  for m in ['Vanilla','Cache','CoTA++']:
   if not (a/'validation3'/f'{m}_B32_S{s}'/'complete.json').exists():return False
   folder=a/'n100'/f'{m}_B32_S{s}'
   if not (folder/'complete.json').exists() and not (folder/'attempt1').exists():return False
 if list(a.glob('validation3/*/failed.json')) or list(a.glob('n100/*/failed.json')):return False
 return True

def child(phase,method,steps,gpu):
 assert priority_ready(),'P4 resources and admission take priority'
 if phase=='n100':assert all(complete('smoke10',m,s) for m,s in CELLS)
 import torch
 assert not pids(gpu)
 guard=torch.empty(1024*1024,dtype=torch.uint8,device='cuda:0');torch.cuda.synchronize();assert not pids(gpu)-{os.getpid()}
 sys.path[:0]=[str(B/'lladav_runview/runtime/train'),str(B/'lladav_runtime_source/eval'),str(B/'lladav_runtime_source/p2p3'),str(B/'p4')]
 from llava.model import builder
 from llava.mm_utils import process_images
 from PIL import Image
 refs=json.loads((R/'p2_fixed_references.json').read_text());records=refs['conditions'][label(method,steps)];limit=10 if phase=='smoke10' else 100
 out=R/phase/label(method,steps);attempt=out/'attempt1';attempt.mkdir(parents=True,exist_ok=False)
 spec=json.loads((B/'lladav_runview/images100.json').read_text());assert [r['image'] for r in records]==spec['files']
 import socket
 save(out/'execution.json',dict(pid=os.getpid(),host=socket.gethostname(),physical_gpu=gpu,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,cuda=torch.version.cuda,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core_sha256=hashlib.sha256((B/'p5v/repair_core.py').read_bytes()).hexdigest(),references_sha256=hashlib.sha256((R/'p2_fixed_references.json').read_bytes()).hexdigest(),formal_counted=phase=='n100',generation_replayed=False))
 original=builder.load_pretrained_model;seen=[]
 def loader(*args,**kwargs):
  result=original(*args,**kwargs);tok,model,processor=result[:3];native=model.generate
  def diagnose(input_ids,images=None,image_sizes=None,**generation_kwargs):
   assert not pids(gpu)-{os.getpid()},'Foreign GPU process; preserve attempt'
   i=len(seen);ref=records[i];raw=ref['raw_ids'];assert len(raw)==128
   assert raw[:raw.index(126348) if 126348 in raw else 128]==ref['effective_ids']
   image_file=Path(spec['src'])/ref['image'];picture=Image.open(image_file).convert('RGB')
   # Fixed cyclic derangement across all100, not across the success subset or first10.
   mismatch_file=Path(spec['src'])/spec['files'][(i+1)%100]
   mismatch=Image.open(mismatch_file).convert('RGB').resize(picture.size)
   variants={'Real Image':(images,image_sizes),'Blank Image':(None,[picture.size]),'Mismatched Image':(None,[picture.size])}
   def encode(view):
    tensors,sizes=variants[view]
    if tensors is None:
     image=Image.new('RGB',picture.size,(0,0,0)) if view=='Blank Image' else mismatch
     tensors=[t.to(dtype=torch.float16,device=input_ids.device) for t in process_images([image],processor,model.config)]
    with torch.inference_mode():
     prepared=model.prepare_inputs_labels_for_multimodal(input_ids,None,None,None,None,tensors,['image'],image_sizes=sizes)
    embeds=prepared[4].detach();text_count=int(input_ids.numel()-(input_ids==-200).sum())
    return embeds,dict(expanded_prompt_tokens=int(embeds.shape[1]),visual_tokens=int(embeds.shape[1])-text_count,text_tokens_without_image_placeholder=text_count,vision_preparations=1,geometry=list(picture.size),image=str(image_file if view=='Real Image' else mismatch_file) if view!='Blank Image' else 'black RGB at real image geometry',mismatched_resize_to_real_geometry=view=='Mismatched Image')
   prompt,real_meta=encode('Real Image');outputs=[];selection_by_budget={}
   for budget in [4,8]:
    for arm in ARMS:
     row=run_branch(model,prompt,raw,arm,budget,None,tok,ref['original_nfe'],selection_seed=i)
     row.update(stage='A1',visual_condition='Real Image',vision=real_meta,image=ref['image'],method=method,steps_total=steps,phase=phase)
     outputs.append(row)
     if arm==ARMS[-1]:selection_by_budget[budget]=row['positions']
   del prompt
   for view in ['Blank Image','Mismatched Image']:
    prompt,meta=encode(view);assert meta['visual_tokens']==real_meta['visual_tokens'],'A2 visual geometry/token count confound'
    for budget in [4,8]:
     row=run_branch(model,prompt,raw,ARMS[-1],budget,selection_by_budget[budget],tok,ref['original_nfe'],selection_seed=i)
     row.update(stage='A2',visual_condition=view,vision=meta,image=ref['image'],method=method,steps_total=steps,phase=phase,selection_source='same positions from paired A1 Real Image arm, not reselected')
     outputs.append(row)
    del prompt
   expected=sum(x['extra_nfe'] for x in outputs);assert expected==84 and len(outputs)==14
   rec=dict(image=ref['image'],index=i,method=method,steps_total=steps,phase=phase,original=ref,original_generation_reused=True,zero_extra_no_repair=dict(raw_ids=raw,total_nfe=ref['original_nfe']),records=outputs,actual_repair_forward_calls=expected,vision_preparations=3,quality_assessment='pending blind image-grounding review; lexical metrics are not caption quality',native_generation_kwargs={k:v for k,v in generation_kwargs.items() if isinstance(v,(str,int,float,bool,list,type(None))) and k not in ['case_trace']})
   with gzip.open(attempt/f'{i:03d}.json.gz','xt',encoding='utf8',compresslevel=1) as f:json.dump(rec,f,ensure_ascii=False,allow_nan=False)
   seen.append(ref['image']);print('P5V_SAMPLE',phase,method,steps,i,ref['image'],'repairNFE',expected,flush=True)
   # The driver writes only to this P5 attempt; no original generation is run or replaced.
   return torch.tensor([ref['effective_ids']],dtype=torch.long,device=input_ids.device)
  model.generate=diagnose;return result
 builder.load_pretrained_model=loader
 sys.argv=['paper_driver','--images',str(B/'lladav_runview/images100.json'),'--length','128','--block','128','--steps',str(steps),'--limit',str(limit),'--out',str(attempt/'source_view'),*flags(method)]
 try:runpy.run_path(str(B/'lladav_runview/paper_driver.py'),run_name='__main__')
 finally:builder.load_pretrained_model=original
 assert seen==spec['files'][:limit] and len(list(attempt.glob('*.json.gz')))==limit
 save(out/'complete.json',dict(n=limit,method=method,steps_total=steps,original_outputs_reused=True,state_eos_mask_KV_checks_passed=True,arms=ARMS,extra_nfe=[4,8],formal_counted=phase=='n100',A2_conditions=['Real Image','Blank Image','Mismatched Image'],quality_assessment_pending=True))
 assert guard.numel()==1024*1024

def worker(gpu):
 R.mkdir(parents=True,exist_ok=True);(R/'locks').mkdir(exist_ok=True)
 singleton=(R/'locks'/f'worker{gpu}.lock').open('a');fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=R/f'gpu{gpu}_state.json';idle=None
 while True:
  assert not list(R.glob('smoke10/*/failed.json'))+list(R.glob('n100/*/failed.json')),'Preserved P5 failure blocks new claims'
  if not priority_ready():save(state,dict(stage='waiting_P4_priority_and_model_IO',pid=os.getpid(),gpu=gpu,formal_started=False));time.sleep(20);continue
  if all(complete('n100',m,s) for m,s in CELLS):save(state,dict(stage='generation_complete_report_and_quality_pending',pid=os.getpid()));return
  lock=(B/'p4'/f'gpu{gpu}.lock').open('a')
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:lock.close();idle=None;time.sleep(10);continue
  if pids(gpu):idle=None
  elif idle is None:idle=time.monotonic()
  if idle is None or time.monotonic()-idle<60:fcntl.flock(lock,fcntl.LOCK_UN);lock.close();time.sleep(10);continue
  phase='n100' if all(complete('smoke10',m,s) for m,s in CELLS) else 'smoke10';claim=None;cell=None
  for m,s in CELLS:
   if complete(phase,m,s):continue
   f=(R/'locks'/f'{phase}_{label(m,s)}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   if complete(phase,m,s):f.close();continue
   out=R/phase/label(m,s);assert not out.exists(),'Partial task preserved; inspect, do not retry'
   claim=f;cell=(m,s);out.mkdir(parents=True);break
  if cell is None:fcntl.flock(lock,fcntl.LOCK_UN);lock.close();time.sleep(15);continue
  m,s=cell;proc=None
  try:
   uid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
   env=dict(os.environ,**json.loads((B/'lladav_runview/runtime_environment.json').read_text()),CUDA_VISIBLE_DEVICES=uid,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
   with (out/'worker.log').open('xb') as f:
    proc=subprocess.Popen([str(PY),'-u',__file__,'--child','--gpu',str(gpu),'--phase',phase,'--method',m,'--steps',str(s)],env=env,stdout=f,stderr=subprocess.STDOUT)
    save(state,dict(stage='running',pid=os.getpid(),child_pid=proc.pid,gpu=gpu,method=m,steps=s,phase=phase))
    while proc.poll() is None:
     time.sleep(3)
     if proc.poll() is not None:break
     if pids(gpu)-{proc.pid}:raise RuntimeError('resource_conflict; stop own child only')
   assert proc.returncode==0 and complete(phase,m,s),'Child failed; preserve attempt'
  except Exception as exc:save(out/'failed.json',dict(error=repr(exc),time=time.time()));raise
  finally:
   if proc is not None and proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=20)
    except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
   fcntl.flock(claim,fcntl.LOCK_UN);claim.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close();idle=None
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,choices=range(4),required=True);ap.add_argument('--child',action='store_true');ap.add_argument('--phase',choices=['smoke10','n100']);ap.add_argument('--method',choices=['Vanilla','CoTA++']);ap.add_argument('--steps',type=int,choices=[32,64,128]);a=ap.parse_args()
 if a.child:child(a.phase,a.method,a.steps,a.gpu)
 else:worker(a.gpu)
