"""P4B component ablations, immutable Cache/CoTA++ endpoints reused separately."""
import argparse,collections,gzip,json,os,runpy,sys,time
from pathlib import Path
B=Path('/root/likeda/runtime_20261108');P=Path('/root/likeda/study_20261108/dLLM-dVLM-Phenomena');R=P/'outputs/p4/b/ablations';W=Path('/root/likeda/dispatch_20261111_p4b')
METHODS=['Cache_CTAR','Cache_DAR','Cache_CTEV']
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)
def target(phase,method,steps):return R/phase/method

def flags(method):
 base=['--mode','dllm_cache']
 if method=='Cache_CTAR':return base+['--ctae_mode','reroute_q','--stitch_lo','24','--stitch_hi','31','--ctar_theta','1','--ctar_w','5','--dar_r','0','--ctev_mode','off']
 if method=='Cache_DAR':return base+['--ctae_mode','off','--dar_r','4','--dar_mode','legacy','--ctev_mode','off']
 if method=='Cache_CTEV':return base+['--ctae_mode','off','--dar_r','0','--ctev_mode','ctx','--ctev_lambda','0.25','--ctev_window','5']
 raise ValueError(method)
def ready():
 f=Path('/root/likeda/dispatch_20261111_lladav/complete.json')
 return f.exists() and json.loads(f.read_text())['new_host_native_observer_saved_IDs_NFE_equal']
def done(phase,method,steps):
 p=target(phase,method,steps)/'complete.json'
 if not p.exists():return False
 d=json.loads(p.read_text());return d['n']==(3 if phase=='validation3' else 100) and d['block_length']==128 and d['all_native_observer_ids_nfe_equal'] and d['commit_scope_and_full_input_extent_audited']

def commit_positions(step,mask=126336):
 return [p for p in step['positions'] if 0<=p<min(len(step['before']),len(step['after'])) and step['before'][p]==mask and step['after'][p]!=mask]

def child(phase,method,steps,gpu):
 assert ready(),'C/model/observer replay gates incomplete'
 if phase=='n100':assert all(done('validation3',m,32) for m in METHODS),'All three component pilot conditions required first'
 import torch
 assert os.environ.get('P4B_DISPATCH_LOCK_HELD')=='1'
 guard=torch.empty(1024*1024,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize()
 sys.path[:0]=[str(B/'lladav_runview/runtime/train'),str(B/'lladav_runtime_source/eval'),str(B/'lladav_runtime_source/p2p3'),str(B/'p4')]
 from llava.model import builder
 from common import metrics,seed,NativeTrace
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
   assert os.environ.get('P4B_DISPATCH_LOCK_HELD')=='1'
   count={'n':0};native_trace=NativeTrace('p2')
   def counted(m,a):count['n']+=1;native_trace.forward()
   handle=model.model.register_forward_pre_hook(counted)
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   try:
    with native_trace:reference=native(*args,**kw)
    torch.cuda.synchronize()
   finally:handle.remove()
   ref_seconds=time.perf_counter()-start;ref_ids=reference[0].detach().cpu().tolist()
   seed(0);torch.cuda.synchronize();start=time.perf_counter()
   with LLaDAVObserver(model) as observer:answer=native(*args,**kw)
   torch.cuda.synchronize();trace_seconds=time.perf_counter()-start;ids=answer[0].detach().cpu().tolist();data=observer.result()
   score=metrics(ids,tok,{tok.convert_tokens_to_ids('<|eot_id|>')},126336);content=content_metrics(score['text'])
   state_keys=['before','after','positions','proposed','block','step','forward'];native_states=[{k:x[k] for k in state_keys} for x in native_trace.rows];observed_states=[{k:x[k] for k in state_keys} for x in data['trace']];states_equal=native_states==observed_states
   passed=states_equal and ids==ref_ids and count['n']==data['nfe'] and bool(data['trace']) and score['termination']['unresolved_masks']==0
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
   summary=dict(image=images[len(seen)],method=method,steps_total=steps,block_length=128,passed=passed,ids_equal=ids==ref_ids,native_nfe=count['n'],observed_nfe=data['nfe'],actual_executed_nfe=count['n']+data['nfe'],native_seconds=ref_seconds,observer_seconds=trace_seconds,metrics=score,content_metrics=content,token_repeat_coverage_R1_R2=len(covered)/len(score['ids']) if score['ids'] else None,commit_counts=commits,costs=costs,cross_block_observed=any(r['context']['block_index']>0 for r in data['forwards']),context_lengths_match=all(r['context']['sequence_length']==r['context']['prompt_length']+128 and r['context']['block_length']==128 for r in data['forwards']))
   passed=passed and summary['context_lengths_match'];summary['passed']=passed
   record=dict(**summary,native_ids=ref_ids,observed_ids=ids,native_commit_trace=native_trace.rows,native_intermediate_states_equal=states_equal,counterfactual_full_KV_hidden_state_saved=False,observations=data,phase=phase,seed=0,temperature=0,formal_counted=phase=='n100',timing_note='Native and observer each execute the original sampler; driver elapsed includes both and logging. Algorithm NFE and extra observation NFE reported separately; projection counts are input tokens, not FLOPs.')
   with gzip.open(attempt/(f'{len(seen):03d}.json.gz'),'xt',compresslevel=1,encoding='utf8') as stream:json.dump(record,stream,ensure_ascii=False,allow_nan=False)
   if phase=='n100' and len(seen)<3:
    p=target('validation3',method,steps)/'attempt1'/f'{len(seen):03d}.json.gz';old=json.loads(gzip.decompress(p.read_bytes()));passed=passed and ids==old['native_ids'] and count['n']==old['native_nfe'];assert passed,'Formal fixed3 IDs/NFE differ from successful pilot'
   assert passed,'Native/observer IDs,NFE,commit scope or context mismatch; preserve and stop'
   seen.append(summary);print('P4B_ROW',phase,method,steps,summary['image'],count['n'],flush=True);return answer
  model.generate=observed;return result
 builder.load_pretrained_model=loader
 sys.argv=['paper_driver','--images',str(B/'lladav_runview/images100.json'),'--length','128','--block','128','--steps',str(steps),'--limit',str(limit),'--out',str(attempt/'native'),*flags(method)]
 try:runpy.run_path(str(B/'lladav_runview/paper_driver.py'),run_name='__main__')
 finally:builder.load_pretrained_model=original
 rows=[json.loads(l) for l in (attempt/'native/outputs.jsonl').read_text().splitlines() if l.strip()]
 assert len(rows)==len(seen)==len(set(r['image'] for r in rows))==limit and [r['image'] for r in rows]==images
 save(out/'observed_summary.json',dict(samples=seen,scope='Original dLLM-Cache; no Block KV Cache substitution',cost_units='Native model forwards, extra observer forwards, per-layer KV partition writes, adaptive selected token-layer events, Q/K/V projection input-token counts including selection overhead'))
 save(out/'complete.json',dict(n=limit,method=method,steps_total=steps,length=128,block_length=128,seed=0,temperature=0,all_native_observer_ids_nfe_equal=True,commit_scope_and_full_input_extent_audited=True,cross_block_observed=False,formal_counted=phase=='n100'))
 assert guard.numel()==1024*1024

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['validation3','n100'],required=True);ap.add_argument('--method',choices=METHODS,required=True);ap.add_argument('--gpu',type=int,required=True);a=ap.parse_args()
 try:child(a.phase,a.method,32,a.gpu)
 except Exception as exc:
  import traceback;save(target(a.phase,a.method,32)/'failed.json',dict(time=time.time(),error=repr(exc),traceback=traceback.format_exc(),no_auto_retry=True));raise
