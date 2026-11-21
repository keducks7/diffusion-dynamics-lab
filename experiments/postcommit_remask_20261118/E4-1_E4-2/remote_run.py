"""Deploy and collect the isolated E4-1/E4-2 run on 22372."""
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[1]
HOST = os.environ.get('DIFFUSION_LAB_SSH_HOST')
PHASE = 'e42' if 'e42' in sys.argv[1:] else 'e41'
ROOT = '/root/likeda/postcommit_remask_'+PHASE+'_20261120'
SNAPSHOT = HERE/PHASE
SSH = ['ssh','-4','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ClearAllForwardings=yes',
       '-o','ProxyCommand=none','-o','ControlMaster=no','-o','ControlPath=none','-o','ConnectTimeout=15']


def missing_host():
    raise RuntimeError('Set DIFFUSION_LAB_SSH_HOST to your own SSH alias or destination')


def remote(code, payload=None):
    for attempt in range(1,4):
        try:
            proc = subprocess.run([*SSH, HOST or missing_host(), 'python3 -E -c '+shlex.quote(code)],input=payload,
                                  capture_output=True,timeout=90)
        except subprocess.TimeoutExpired:
            print(f'SSH attempt {attempt} timed out',file=sys.stderr)
            continue
        if proc.returncode == 0:
            return proc.stdout
        (HERE/f'ssh_error_{attempt}.log').write_bytes(proc.stderr)
        if proc.returncode != 255:
            raise RuntimeError(proc.stderr.decode(errors='replace'))
    raise RuntimeError('Three bounded connections failed')


DEPLOY = r"""
import hashlib,io,json,os,socket,subprocess,sys,tarfile
from pathlib import Path
r=Path('/root/likeda')
w=Path('__PATH__')
raw=sys.stdin.buffer.read()
payload_sha=hashlib.sha256(raw).hexdigest()
receipt=w/'deployment.json'
if receipt.exists():
 old=json.loads(receipt.read_bytes())
 assert old['bundle_sha256']==payload_sha
 print(receipt.read_text())
 sys.exit(0)
w.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
 for m in archive:
  assert m.isfile() and '/' not in m.name
  dst=w/m.name
  data=archive.extractfile(m).read()
  if dst.exists():assert dst.read_bytes()==data
  else:dst.write_bytes(data)
lock=json.loads((w/'source_lock.json').read_text())
runtime=r/'runtime_20261108'
source=runtime/'lladav_runview/runtime/train/llava/model/language_model'
for name,key in [('modeling_llada.py','live_original_sampler_sha256'),('llava_llada.py','live_original_forward_sha256')]:
 assert hashlib.sha256((source/name).read_bytes()).hexdigest()==lock[key]
env=dict(os.environ,PYTHONHOME=str(r/'portable_python310'),CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
for name in ('TMPDIR','PYTHONPYCACHEPREFIX','HF_HOME','HF_MODULES_CACHE','XDG_CACHE_HOME','TORCH_HOME'):
 d=w/'cache'/name.lower();d.mkdir(parents=True,exist_ok=True);env[name]=str(d)
python=str(r/'.envs/lladav/bin/python')
check=("import json,torch,transformers,worker; from PIL import Image; "
       "from llava.model.builder import load_pretrained_model; "
       "print(json.dumps(dict(torch=torch.__version__,transformers=transformers.__version__,"
       "cuda=torch.version.cuda,CUDA_VISIBLE_DEVICES='')))")
with (w/'cpu_import_check.log').open('wb') as f:
 subprocess.run([python,'-c',check],cwd=w,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
with (w/'launcher.log').open('xb') as f:
 p=subprocess.Popen([python,'-u',str(w/'launch.py')],cwd=w,env=env,start_new_session=True,
     stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
d=dict(launcher_pid=p.pid,root=str(w),host=socket.gethostname(),ssh_host='configured deployment host',
       bundle_sha256=payload_sha,cpu_import=True,original_sampler_source_sha_verified=True,
       source_sha256={name:hashlib.sha256((w/name).read_bytes()).hexdigest() for name in
        ('worker.py','launch.py','verify_weights.py','e1.py','judgment.py','analyze_editing.py',
         'repair_core_executed.py','audit_trajectory.py','content_spans.py','phase_runner.py','source_lock.json')})
tmp=receipt.with_suffix('.tmp')
tmp.write_text(json.dumps(d,indent=2))
tmp.replace(receipt)
print(receipt.read_text())
"""

COLLECT = r"""
import hashlib,io,json,sys,tarfile
from pathlib import Path
w=Path('__PATH__')
receipt=json.loads((w/'deployment.json').read_bytes())
s=w/'launcher_state.json'
status=json.loads(s.read_bytes()) if s.exists() else dict(stage='startup',launcher_pid=receipt['launcher_pid'])
def cmdline(pid):
 try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes([0]))
 except FileNotFoundError:return []
status['launcher_cmdline_matches']=str(w/'launch.py').encode() in cmdline(status['launcher_pid'])
if 'child_pid' in status:
 status['child_cmdline_matches']=str(w/'worker.py').encode() in cmdline(status['child_pid'])
if status['stage'] in ('startup','running','checking_pinned_weights','waiting_stable_free_memory') and not status['launcher_cmdline_matches']:
 if s.exists() and json.loads(s.read_bytes())['stage']!=status['stage']:
  status=json.loads(s.read_bytes())
 else:
  status.update(last_reported_stage=status['stage'],stage='launcher_disappeared')
members={'launcher_state.json':json.dumps(status,indent=2).encode()}
for name in ('cpu_import_check.log','deployment.json','worker.log','launcher.log','gate0.log','weight_verification.json'):
 p=w/name
 if p.is_file():members[name]=p.read_bytes()
for p in (w/'run').rglob('*.json'):
 data=p.read_bytes()
 json.loads(data)
 members[str(p.relative_to(w))]=data
members['remote_hashes.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in members.items()},indent=2).encode()
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
 for n,b in members.items():
  info=tarfile.TarInfo(n);info.size=len(b);archive.addfile(info,io.BytesIO(b))
"""


def deploy():
    files = [HERE/name for name in ('input.json','gate0.json','reuse.json','source_lock.json',
                                     'weight_spec.json','worker.py','launch.py','verify_weights.py','phase_runner.py')]
    if PHASE=='e42':
        files.append(HERE/'online_request.json')
    files += [BASE/name for name in ('e1.py','e3/audit_trajectory.py','e2b/judgment.py',
                                     'sources/p5v/repair_core_executed.py')]
    files += [PROJECT/name for name in ('experiments/p5l/content_spans.py','experiments/p4/analyze_editing.py')]
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as archive:
        for p in files:
            archive.add(p,arcname=p.name)
    data=remote(DEPLOY.replace('__PATH__',ROOT),buf.getvalue())
    SNAPSHOT.mkdir(exist_ok=True)
    (SNAPSHOT/'deployment.json').write_bytes(data)
    print(data.decode(),flush=True)


def collect():
    raw=remote(COLLECT.replace('__PATH__',ROOT))
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        hashes=json.load(archive.extractfile('remote_hashes.json'))
        assert set(hashes)==set(archive.getnames())-{'remote_hashes.json'}
        for name,expected in hashes.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==expected
        SNAPSHOT.mkdir(exist_ok=True)
        archive.extractall(SNAPSHOT,filter='data')
    status=json.loads((SNAPSHOT/'launcher_state.json').read_bytes())
    stage=status['stage']
    if stage in ('complete','failed_preserved','failed_gate0','launcher_disappeared'):
        (SNAPSHOT/'server_evidence.tar.gz').write_bytes(raw)
    print(json.dumps(status),flush=True)
    return stage


if __name__=='__main__':
    if 'deploy' in sys.argv[1:]:
        deploy()
    elif 'wait' in sys.argv[1:]:
        for _ in range(90):
            if collect() in ('complete','failed_preserved','failed_gate0','launcher_disappeared'):
                break
            time.sleep(12)
    else:
        collect()
