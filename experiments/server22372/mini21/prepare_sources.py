from pathlib import Path
import ast,hashlib,json
w=Path(__file__).resolve().parent
s=(w/'verify_host_source.py').read_text()
s=s.replace("B=Path(__file__).resolve().parent;M=Path('/root/likeda/Models/LLaDA2.1-mini_pinned');O=B/'acceptance';O.mkdir(exist_ok=True)","B=Path('/root/likeda/runtime_20261108');M=Path('/root/likeda/Models/LLaDA2.1-mini_pinned');O=Path('/root/likeda/dispatch_20261111_mini21/acceptance');O.mkdir(exist_ok=True)")
s=s.replace(" lock=(B/'gpu0.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)"," assert os.environ.get('MINI21_DISPATCH_LOCK_HELD')=='1','Parent GPU lock must be inherited'")
a=s.index(" for file in sorted(M.glob('*.safetensors')):");b=s.index(" print('MODEL_VERIFIED'",a)
s=s[:a]+''' spec=json.loads(Path('/root/likeda/migration_22372_20261111/model_preparation/model_sha_manifest.json').read_text())
 for x in spec['files']:
  if x['model']!='LLaDA2.1-mini_pinned' or x['name']=='download_verified.json':continue
  file=M/x['name'];assert file.stat().st_size==x['size']
  h=hashlib.sha256()
  with file.open('rb') as stream:
   for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
  checks[file.name]=h.hexdigest();assert checks[file.name]==x['sha256'],file.name
 assert rev=='20e64e2ad21644d0e5248586ed9c942cdd45de0f'
 write(O/'model_verified.json',dict(revision=rev,sha256=checks,reference_source='A800 and server22938 fixed pinned file SHA256',weights_verified_against_pinned_SHA256=True))
'''+s[b:]
a=s.index(" pids=subprocess.check_output(");b=s.index(" import torch,transformers",a)
s=s[:a]+" os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'\n assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')\n"+s[b:]
s=s.replace("cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),", "cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),physical_gpu=int(os.environ['PHYSICAL_GPU']),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],allocator_cap_MiB=None,")
(w/'verify_host.py').write_text(s)
s=(w/'counterfactual_source.py').read_text()
s=s.replace(" assert (B/'acceptance/complete.json').exists() and not pids(gpu)"," assert Path('/root/likeda/dispatch_20261111_mini21/acceptance/complete.json').exists() and os.environ.get('MINI21_DISPATCH_LOCK_HELD')=='1'")
s=s.replace("guard=torch.empty(1048576,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize();assert not pids(gpu)-{os.getpid()}","guard=torch.empty(1048576,device='cuda:0',dtype=torch.uint8);torch.cuda.synchronize()")
s=s.replace("  assert not pids(gpu)-{os.getpid()}","  assert os.environ.get('MINI21_DISPATCH_LOCK_HELD')=='1'")
# Only the child is used: remove retired empty-card/P4-priority parent, retaining sampler and forward code verbatim.
s=s[:s.index('\ndef parent():')]+'''\nif __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--child',action='store_true',required=True);ap.add_argument('--gpu',type=int,choices=range(4),required=True);a=ap.parse_args();child(a.gpu)
'''
(w/'counterfactual.py').write_text(s)
for p in [w/'verify_host.py',w/'counterfactual.py']:ast.parse(p.read_text())
changes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in w.glob('*.py')}
(w/'source_changes.json').write_text(json.dumps(dict(files=changes,scope='Host paths, hash evidence for reused weights, shared GPU admission only; native generation/state transition/budgets unchanged',authorization='User: now22372hasmemory; runLLaDA2.1first',formal_budget=504,validation_three_samples_separate=True),indent=2))
print('PREPARED',changes)
