"""Independent cross-host acceptance; no formal outputs or sampler changes."""
from pathlib import Path
import fcntl,hashlib,inspect,json,os,subprocess,sys,time,importlib.metadata as md
B=Path('/root/likeda/runtime_20261108');M=Path('/root/likeda/Models/LLaDA2.1-mini_pinned');O=Path('/root/likeda/dispatch_20261111_mini21/acceptance');O.mkdir(exist_ok=True)
sys.path.insert(0,str(B))
from common import NativeTrace,seed,write
from mini21_attention_diagnostic import binary_allow_mask

def main():
 assert os.environ.get('MINI21_DISPATCH_LOCK_HELD')=='1','Parent GPU lock must be inherited'
 ref=json.loads((B/'reference.json').read_text());rev=ref['pin']['revision'];checks={}
 for name,expected in ref['source_hashes'].items():
  actual=hashlib.sha256((M/name).read_bytes()).hexdigest();checks[name]=actual;assert actual==expected,name
 spec=json.loads(Path('/root/likeda/migration_22372_20261111/model_preparation/model_sha_manifest.json').read_text())
 for x in spec['files']:
  if x['model']!='LLaDA2.1-mini_pinned' or x['name']=='download_verified.json':continue
  file=M/x['name'];assert file.stat().st_size==x['size']
  h=hashlib.sha256()
  with file.open('rb') as stream:
   for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
  checks[file.name]=h.hexdigest();assert checks[file.name]==x['sha256'],file.name
 assert rev=='20e64e2ad21644d0e5248586ed9c942cdd45de0f'
 write(O/'model_verified.json',dict(revision=rev,sha256=checks,reference_source='A800 and server22938 fixed pinned file SHA256',weights_verified_against_pinned_SHA256=True))
 print('MODEL_VERIFIED',flush=True)
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
 assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from transformers.dynamic_module_utils import get_class_from_dynamic_module
 guard=torch.empty(1024*1024,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize()
 write(O/'environment.json',dict(python=sys.version,versions={n:md.version(n) for n in ['torch','transformers','accelerate','safetensors','huggingface_hub','tokenizers','numpy']},cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),physical_gpu=int(os.environ['PHYSICAL_GPU']),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],allocator_cap_MiB=None,scope='cross-host native/traced acceptance only; no formal output merging'))
 conf=transformers.AutoConfig.from_pretrained(str(M),trust_remote_code=True,local_files_only=True)
 raw=json.loads((M/'config.json').read_text());conf.rope_parameters={**conf.rope_parameters,'rope_theta':raw['rope_theta'],'partial_rotary_factor':raw['partial_rotary_factor']}
 cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(M),local_files_only=True);module=sys.modules[cls.__module__]
 maskfn=module.create_bidirectional_mask;params=inspect.signature(maskfn).parameters
 if 'inputs_embeds' not in params and 'input_embeds' in params:
  def alias(*args,**kw):
   if 'inputs_embeds' in kw:kw['input_embeds']=kw.pop('inputs_embeds')
   return maskfn(*args,**kw)
  module.create_bidirectional_mask=alias
 base=module.create_bidirectional_mask
 def binary_mask(*args,**kw):
  if kw.get('attention_mask') is not None:kw['attention_mask']=binary_allow_mask(kw['attention_mask'])
  return base(*args,**kw)
 module.create_bidirectional_mask=binary_mask
 tok=AutoTokenizer.from_pretrained(str(M),trust_remote_code=True,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(str(M),config=conf,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'});model.eval();model.config.use_cache=False
 for sample in ref['samples']:
  inputs=tok.apply_chat_template([{'role':'user','content':sample['prompt']}],add_generation_prompt=True,tokenize=True,return_tensors='pt');inputs=(inputs['input_ids'] if hasattr(inputs,'keys') else inputs).to(model.device)
  assert inputs[0].tolist()==sample['prompt_ids']
  result=[]
  for traced in [False,True]:
   state=NativeTrace('p3');native_forward=model.forward
   def counted(*args,**kw):state.forward();return native_forward(*args,**kw)
   model.forward=counted;seed(0);t=time.time()
   try:
    with torch.no_grad():
     if traced:
      with state:out=model.generate(inputs=inputs,**sample['generation'])
     else:out=model.generate(inputs=inputs,**sample['generation'])
    torch.cuda.synchronize()
   finally:model.forward=native_forward
   ids=out[0].detach().cpu().tolist();result.append(dict(traced=traced,ids=ids,nfe=state.nfe,seconds=time.time()-t,trace=state.rows))
   print('CASE',sample['id'],'traced',traced,'nfe',state.nfe,flush=True)
  record=dict(id=sample['id'],task=sample['task'],generation=sample['generation'],reference_ids=sample['raw_ids'],reference_nfe=sample['nfe'],runs=result)
  record['passed']=all(x['ids']==sample['raw_ids'] and x['nfe']==sample['nfe'] for x in result) and bool(result[1]['trace'])
  write(O/(sample['id']+'.json'),record);assert record['passed'],'Cross-host IDs/NFE mismatch; preserve and isolate'
 write(O/'complete.json',dict(samples=3,all_native_traced_and_cross_host_ids_nfe_equal=True,formal_counted=False,model_revision=rev))
 print('ACCEPTANCE_COMPLETE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:write(O/'failed.json',dict(error=repr(exc),time=time.time()));raise
