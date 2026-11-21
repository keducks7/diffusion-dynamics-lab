"""Fixed-window Mini21 diagnostics; no generate override, no threshold scan."""
import argparse,fcntl,json,os,sys,time,subprocess,hashlib,inspect,random
from pathlib import Path
B=Path('/root/likeda/runtime_20261108');P=Path('/root/likeda/study_20261108/dLLM-dVLM-Phenomena');R=P/'outputs/p5l'
MASK=156895;EOS=156892
ARMS=['No Edit','Native T2T','Force first position','Force later position','Local T2M']
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)
def updates(ids,prompt_length,proposed,confidence,threshold,editing_threshold,arm,first,later):
 W=len(ids);lo=W-32;old=ids[lo:];masked=[i for i,t in enumerate(old) if t==MASK]
 editable=[i for i in range(32) if old[i]!=MASK and lo+i>=prompt_length]
 fill=[i for i in masked if confidence[i]>threshold]
 if masked and not fill:fill=[max(masked,key=lambda i:(confidence[i],-i))]
 edit=[i for i in editable if confidence[i]>editing_threshold and proposed[i]!=old[i]]
 if arm in ['No Edit','Local T2M']:edit=[]
 elif arm in ['Force first position','Force later position']:
  p=prompt_length+(first if arm=='Force first position' else later)-lo;edit=[p] if p in edit else []
 changed={lo+i:proposed[i] for i in fill+edit}
 result=list(ids)
 for i,v in changed.items():result[i]=v
 return result,dict(mask_positions=[lo+i-prompt_length for i in fill],edit_positions=[lo+i-prompt_length for i in edit],native_would_stop=not masked and not edit)

def child(gpu):
 import torch,numpy as np,transformers
 from transformers import AutoModelForCausalLM,AutoTokenizer
 from transformers.dynamic_module_utils import get_class_from_dynamic_module
 sys.path[:0]=[str(B),str(B/'p5l')]
 from mini21_attention_diagnostic import binary_allow_mask
 from content_spans import detect
 from replay_lladav import pids
 assert (B/'acceptance/complete.json').exists() and not pids(gpu)
 guard=torch.empty(1048576,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize();assert not pids(gpu)-{os.getpid()}
 cp=Path('/root/likeda/Models/LLaDA2.1-mini_pinned');conf=transformers.AutoConfig.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
 raw=json.loads((cp/'config.json').read_text());conf.rope_parameters={**conf.rope_parameters,'rope_theta':raw['rope_theta'],'partial_rotary_factor':raw['partial_rotary_factor']}
 cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(cp),local_files_only=True);module=sys.modules[cls.__module__];maskfn=module.create_bidirectional_mask;params=inspect.signature(maskfn).parameters
 def compatible(*args,**kw):
  if 'inputs_embeds' in kw and 'input_embeds' in params:kw['input_embeds']=kw.pop('inputs_embeds')
  if kw.get('attention_mask') is not None:kw['attention_mask']=binary_allow_mask(kw['attention_mask'])
  return maskfn(*args,**kw)
 module.create_bidirectional_mask=compatible
 model=AutoModelForCausalLM.from_pretrained(str(cp),config=conf,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'});model.eval();model.config.use_cache=False
 tok=AutoTokenizer.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
 panel_path=R/'b2_fixed_states.json';panel=json.loads(panel_path.read_text());assert len(panel['states'])==24
 attempt=R/'b2/attempt1';attempt.mkdir(parents=True,exist_ok=False);weights=[(id(p),p._version) for p in model.parameters()];hooks={n:(tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for n,m in model.named_modules()}
 save(attempt/'execution.json',dict(pid=os.getpid(),gpu=gpu,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,transformers=transformers.__version__,dtype=str(next(model.parameters()).dtype),model_revision='20e64e2ad21644d0e5248586ed9c942cdd45de0f',panel_sha256=hashlib.sha256(panel_path.read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),native_variant='checkpoint_rope600000_partial.5_bool_SDPA',extra_forward_budget_per_arm=4,acceptance_forward_charged_separately=True))
 for index,case in enumerate(panel['states']):
  assert not pids(gpu)-{os.getpid()}
  g=len(case['prompt_ids']);base=case['prompt_ids']+case['before_ids'];W=len(base);assert W==(case['block']+1)*32
  chat=tok.apply_chat_template([{'role':'user','content':case['prompt']}],add_generation_prompt=True,tokenize=True)
  if hasattr(chat,'keys'):chat=chat['input_ids']
  assert chat==case['prompt_ids'],'Prompt tokenization mismatch'
  allow=(torch.arange(W,device=model.device)[:,None]//32>=torch.arange(W,device=model.device)[None,:]//32)[None,None]
  pos=torch.arange(W,device=model.device)[None]
  calls={'n':0}
  def forward(ids):
   calls['n']+=1
   with torch.inference_mode():out=model.forward(torch.tensor([ids],device=model.device),attention_mask=allow,position_ids=pos,output_attentions=True,use_cache=False)
   assert getattr(out,'past_key_values',None) is None,'Unexpected native KV state'
   logits=out.logits[:,-32:,:];pred,prob=model._sample_with_temperature_topk_topp(logits,temperature=0.,top_k=None,top_p=None)
   old=torch.tensor([ids[-32:]],device=model.device);oldprob=torch.log_softmax(logits[0],-1).gather(-1,old[0,:,None]).squeeze(-1).exp()
   return pred[0].tolist(),prob[0].tolist(),oldprob.tolist()
  pred,prob,oldprob=forward(base)
  after,change=updates(base,g,pred,prob,case['generation']['threshold'],case['generation']['editing_threshold'],'Native T2T',case['target_first_position'],case['target_later_position'])
  assert pred==case['expected_native_proposed'],'Native state candidate mismatch'
  assert after[g:]==case['expected_native_after_ids'],'Native next-state mismatch'
  assert max(abs(a-b) for a,b in zip(prob,case['expected_native_confidence']))<1e-5,'Native confidence mismatch'
  assert max(abs(a-b) for a,b in zip(oldprob,case['expected_old_token_confidence']))<1e-5,'Old-token probability mismatch'
  support={}
  for arm,target in [('Force first position',case['target_first_position']),('Force later position',case['target_later_position'])]:
   local=g+target-(W-32);editable=target in case['editable_positions'];candidate=0<=local<32 and prob[local]>case['generation']['editing_threshold'] and pred[local]!=base[W-32+local]
   support[arm]=dict(native_editable=editable,changed_high_confidence_candidate=bool(candidate),supported=editable and candidate,position=target,interpretation='Native policy support, not proof of semantic correctness; no below-threshold forced nonmask argmax')
  targets=sorted({case['target_first_position'],case['target_later_position']});valid_targets=[p for p in targets if p in case['editable_positions']]
  support['Local T2M']=dict(supported=bool(valid_targets),positions=valid_targets,scope='At most2 committed tokens in current native active block')
  rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());results=[]
  for arm in ARMS:
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
   ids=list(base);supported=support.get(arm,dict(supported=True))['supported'];remasked=[]
   if arm=='Local T2M' and supported:
    for p in valid_targets:ids[g+p]=MASK;remasked.append(p)
   trace=[];start=calls['n']
   for step in range(4):
    pred,prob,oldprob=forward(ids);before=list(ids)
    policy=arm if supported else 'No Edit'
    ids,change=updates(ids,g,pred,prob,case['generation']['threshold'],case['generation']['editing_threshold'],policy,case['target_first_position'],case['target_later_position'])
    trace.append(dict(step=step+1,before_ids=before[g:],after_ids=ids[g:],proposed=pred,proposed_probability=prob,old_token_probability=oldprob,**change))
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
   assert calls['n']-start==4 and ids[:g]==base[:g]
   assert weights==[(id(p),p._version) for p in model.parameters()] and hooks=={n:(tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for n,m in model.named_modules()}
   before_view=detect(case['before_ids'],tok);after_view=detect(ids[g:],tok);eos_truncated=after_view['effective_end']<before_view['effective_end'];unresolved=[p for p in remasked if ids[g+p]==MASK]
   results.append(dict(arm=arm,supported=supported,support=support.get(arm),extra_nfe=4,prior_native_nfe=case['forward']-1,total_nfe_without_separate_acceptance=case['forward']-1+4,before=before_view,after=after_view,final_ids=ids[g:],trace=trace,EOS_truncation=eos_truncated,unresolved_remasked_positions=unresolved,valid_repair_outcome=supported and not eos_truncated and not unresolved,state_restoration_passed=True,quality='pending contextual review; active-window output may be an incomplete story/code/summary',native_stop_note='Fixed4-Forward same-window diagnostic, native transition rule; records would-stop, does not claim full native generate continuation'))
  assert calls['n']==21
  save(attempt/f'{index:03d}.json',dict(case=case,acceptance_nfe=1,native_proposed_confidence_and_next_state_equal=True,results=results,total_executed_nfe=21,context_scope='Same exact current native window, no access to future blocks, no original generation rerun'))
  print('P5L_STATE_COMPLETE',index,case['id'],case['condition'],case['forward'],flush=True)
 save(R/'b2/complete.json',dict(n=24,budget=4,arms=ARMS,all_native_state_replay_gates_passed=True,model_weights_unchanged=True,quality_pending=True,scope='B2 diagnostic computation done; B3 analysis and quality review required'))
 assert guard.numel()==1048576

def parent():
 sys.path[:0]=[str(B),str(B/'p5v')]
 from replay_lladav import pids
 from run_p5v import priority_ready
 R.mkdir(exist_ok=True,parents=True);single=(R/'b2_waiter.lock').open('a');fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert (R/'b2_fixed_states.json').exists() and (B/'acceptance/complete.json').exists()
 assert not (R/'b2/attempt1').exists(),'Preserve any prior attempt; no automatic retry'
 idle={};chosen=None;lock=None
 while chosen is None:
  if not priority_ready():save(R/'b2_state.json',dict(stage='waiting_P4_resource_priority',pid=os.getpid(),GPU_started=False));time.sleep(20);continue
  for gpu in range(4):
   f=(B/'p4'/f'gpu{gpu}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:idle.pop(gpu,None);f.close();continue
   if pids(gpu):idle.pop(gpu,None)
   elif time.monotonic()-idle.setdefault(gpu,time.monotonic())>=60:chosen=gpu;lock=f;break
   fcntl.flock(f,fcntl.LOCK_UN);f.close()
  if chosen is None:time.sleep(10)
 uid=subprocess.check_output(['nvidia-smi','-i',str(chosen),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip();proc=None
 try:
  with (R/'b2_worker.log').open('xb') as log:
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
   proc=subprocess.Popen([str(B/'env/bin/python'),'-u',__file__,'--child','--gpu',str(chosen)],stdout=log,stderr=subprocess.STDOUT,env=env)
   save(R/'b2_state.json',dict(stage='running_native_support_gate_then_counterfactual',pid=os.getpid(),child_pid=proc.pid,gpu=chosen))
   while proc.poll() is None:
    time.sleep(3)
    if proc.poll() is not None:break
    if pids(chosen)-{proc.pid}:raise RuntimeError('Foreign resource conflict; preserve own diagnostic')
  assert proc.returncode==0 and (R/'b2/complete.json').exists()
  save(R/'b2_state.json',dict(stage='counterfactual_complete_analysis_quality_pending',pid=os.getpid()))
 except Exception as e:save(R/'b2_failed.json',dict(error=repr(e),time=time.time()));raise
 finally:
  if proc is not None and proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=20)
   except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
  fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--child',action='store_true');ap.add_argument('--gpu',type=int,choices=range(4));a=ap.parse_args()
 if a.child:child(a.gpu)
 else:parent()
