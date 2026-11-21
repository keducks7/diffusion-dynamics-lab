"""Freeze inputs and download official revisions through the requested HF mirror."""
import json,os,hashlib,random,shutil
from pathlib import Path
from common import sha,write
P=Path('/root/lkd/dLLM-dVLM-Phenomena');R=P/'outputs/p3'
R.mkdir(parents=True,exist_ok=True)
wp=[json.loads(l) for l in (P/'data/our_study/budget100/writingprompts100.jsonl').read_text().splitlines() if l.strip()][:100]
assert len(wp)==100
for x in wp:x['task']='writing'
multi=[json.loads(l) for l in (P/'data/our_study/mini_multitask/samples.jsonl').read_text().splitlines() if l.strip()]
samples=wp+[x for x in multi if x['task'] in ['code','summary']]
assert sum(x['task']=='code' for x in samples)==32 and sum(x['task']=='summary' for x in samples)==32
assert all(x.get('prompt','').strip() for x in samples)
ids=[x['id'] for x in samples];assert len(set(ids))==164
# Stratified fixed validation:10 writing,5 code,5 summaries. No output-based selection.
gate=wp[:10]+[x for x in samples if x['task']=='code'][:5]+[x for x in samples if x['task']=='summary'][:5]
for name,rows in [('samples164',samples),('validation20',gate)]:
    f=R/(name+'.jsonl');text=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
    if f.exists():assert f.read_text()==text
    else:f.write_text(text)
from huggingface_hub import HfApi,snapshot_download
api=HfApi(endpoint='https://hf-mirror.com')
for name in ['LLaDA2.1-mini','LLaDA2.0-mini']:
    repo='inclusionAI/'+name;record=R/(name+'.download.json')
    if record.exists():continue
    info=api.model_info(repo,files_metadata=True)
    weights=sum((s.size or 0) for s in info.siblings if s.rfilename.endswith('.safetensors'))
    assert shutil.disk_usage(P).free>weights+20*1024**3,'Insufficient disk reserve'
    dest=P/'Models'/name
    pin=R/(name+'.pin.json')
    if pin.exists():rev=json.loads(pin.read_text())['revision']
    else:rev=info.sha;write(pin,dict(repo=repo,revision=rev))
    print('DOWNLOAD',repo,rev,flush=True)
    snapshot_download(repo,revision=rev,endpoint='https://hf-mirror.com',local_dir=str(dest),allow_patterns=['*.json','*.py','*.safetensors','*.model','*.txt','README.md'],max_workers=4)
    index=json.loads((dest/'model.safetensors.index.json').read_text())
    from safetensors import safe_open
    found=set()
    for shard in sorted(set(index['weight_map'].values())):
        with safe_open(str(dest/shard),framework='pt',device='cpu') as f:found.update(f.keys())
    assert found==set(index['weight_map'])
    write(record,dict(repo=repo,revision=rev,path=str(dest),metadata={f.name:sha(f) for f in dest.iterdir() if f.suffix in ['.json','.py']},shards={k:(dest/k).stat().st_size for k in set(index['weight_map'].values())}))
print('P3 ASSETS READY',flush=True)
