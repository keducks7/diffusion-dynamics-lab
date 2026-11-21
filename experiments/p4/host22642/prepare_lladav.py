"""Prepare pinned LLaDA-V and vision files; never starts inference or changes source models."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,time,traceback,urllib.parse
import requests
R=Path('/root/likeda');B=R/'p2p3-22642';M=R/'models';M.mkdir(exist_ok=True)
STATE=B/'lladav_preparation_state.json'
def save(**kw):
 kw.update(pid=os.getpid(),time=time.time());tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(kw,indent=2));tmp.replace(STATE)
def digest(path,expected):
 size=path.stat().st_size;h=hashlib.sha1() if len(expected)==40 else hashlib.sha256()
 if len(expected)==40:h.update(f'blob {size}\0'.encode())
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
 return h.hexdigest()
def verified(path,record):
 return path.exists() and path.stat().st_size==record['size'] and digest(path,record['hash'])==record['hash']
def download(path,repo,revision,record):
 part=path.with_suffix(path.suffix+'.partial');url='https://hf-mirror.com/'+repo+'/resolve/'+revision+'/'+urllib.parse.quote(record['name'])
 for attempt in range(5):
  offset=part.stat().st_size if part.exists() else 0
  if offset==record['size']:break
  assert offset<record['size'],'Oversized partial preserved'
  save(stage='downloading',repo=repo,revision=revision,file=record['name'],offset=offset,attempt=attempt+1)
  response=None
  try:
   response=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(20,90))
   response.raise_for_status()
   if offset:
    assert response.status_code==206,'Range refused; partial preserved'
    assert response.headers.get('Content-Range','').startswith(f'bytes {offset}-'),'Wrong range response'
   with part.open('ab' if offset else 'xb') as stream:
    last=time.monotonic()
    for block in response.iter_content(8*1024*1024):
     if block:stream.write(block)
     if time.monotonic()-last>20:
      stream.flush();save(stage='downloading',repo=repo,revision=revision,file=record['name'],offset=stream.tell(),attempt=attempt+1);last=time.monotonic()
    stream.flush();os.fsync(stream.fileno())
   if part.stat().st_size!=record['size']:raise requests.RequestException('Incomplete body')
   break
  except requests.RequestException as exc:
   print('RETRY',record['name'],attempt+1,repr(exc),flush=True)
   if attempt==4:raise
   time.sleep(min(10*2**attempt,60))
  finally:
   if response is not None:response.close()
 assert verified(part,record),'Download size/hash mismatch; preserve partial'
 assert not path.exists(),'Destination unexpectedly exists; refuse overwrite'
 part.replace(path)
def main():
 lock=(B/'lladav_preparation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 spec=json.loads((B/'model_manifests.json').read_text())
 assert shutil.disk_usage(R).free>15*1024**3,'Need 15GiB available before preparation'
 jobs=[('GSAI-ML/LLaDA-V',spec['lladav']['revision'],spec['lladav']['files'],M/'LLaDA-V',R/'cota-reproduction/models/LLaDA-V')]
 vm=spec['vision'];revs={v.splitlines()[0] for v in vm['download_metadata'].values()};assert len(revs)==1
 jobs.append((vm['repo'],revs.pop(),[dict(name=x['name'],size=x['size'],hash=x['sha256']) for x in vm['files']],M/'siglip2-so400m-patch14-384',None))
 for repo,revision,records,dst,reuse in jobs:
  dst.mkdir(exist_ok=True);done=[]
  # Verify and reuse existing assets first. Only this task's new directory gets links.
  for record in sorted(records,key=lambda r:r['size']):
   path=dst/record['name'];save(stage='checking_existing',repo=repo,file=record['name'])
   if path.exists():assert verified(path,record),'Existing destination mismatch; isolate rather than overwrite'
   elif reuse is not None and verified(reuse/record['name'],record):path.symlink_to(reuse/record['name']);print('REUSED',record['name'],flush=True)
   else:download(path,repo,revision,record)
   assert verified(path,record);done.append(record);print('VERIFIED',repo,record['name'],flush=True)
  if repo=='GSAI-ML/LLaDA-V':
   index=json.loads((dst/'model.safetensors.index.json').read_text());assert all((dst/n).exists() for n in set(index['weight_map'].values()))
  marker=dst/'download_verified.json';marker.write_text(json.dumps(dict(repo=repo,revision=revision,complete=True,files=done,time=time.time(),scope='Hash-matched to server22938 pinned files; GPU acceptance pending'),indent=2))
 save(stage='models_verified_gpu_acceptance_pending',models=[str(j[3]) for j in jobs],inference_started=False)
if __name__=='__main__':
 try:main()
 except BlockingIOError:raise SystemExit('Existing preparation process owns lock')
 except Exception as exc:save(stage='failed_preserved',error=repr(exc));traceback.print_exc();raise
