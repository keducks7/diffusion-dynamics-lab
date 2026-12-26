"""Freeze only the archived final500 image identities and hash their actual inputs."""
from concurrent.futures import ThreadPoolExecutor
import re
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
R=ROOT/'reports'
H=HERE/'EXP-A-Historical-Audit'
B=HERE/'EXP-B-Frozen-COCO500'
path=B/'sample_manifest.json'
archive=R/'EXP7_EXP10_SEMANTIC/archive/final500_L512.jsonl'
archive_rows=[json.loads(line) for line in archive.open()]
cota=next(x for x in archive_rows if x['marker']['arm']=='CoTA++')
names=[x['image'] for x in sorted(cota['rows'],key=lambda r:r['index'])]
assert len(names)==len(set(names))==500
assert all(set(names)=={x['image'] for x in g['rows']} for g in archive_rows)
history=json.loads((H/'history_coco100_manifest.json').read_text())
legacy={x['image_id']:x for x in history['panel']}
known=set(legacy)
for r in json.loads((R/'EXP23/frozen_expanded.json').read_text()):
    known.add(r['image_id'])
exp8=json.loads((R/'EXP7_EXP10_SEMANTIC/exp8/frozen50.json').read_text())
def gather(o):
    if isinstance(o,str) and re.fullmatch(r"COCO_val2014_\d+\.jpg",o):
        known.add(int(o.rsplit("_",1)[1].split(".")[0]))
    if isinstance(o,dict):
        if isinstance(o.get('image_id'),int):
            known.add(o['image_id'])
        for v in o.values(): gather(v)
    elif isinstance(o,list):
        for v in o: gather(v)
gather(exp8)
for p in [R/'EXP14-P',R/'EXP14-P4',R/'VEGR-v2',R/'EXP19',R/'EXP13-A3',R/'EXP15',R/'EXP16']:
    for f in p.glob('*'):
        if f.is_file() and f.suffix in {'.json','.jsonl'} and any(ch in f.stem for ch in ('froz','freeze','select','test_panel','panel')):
            if f.suffix=='.jsonl':
                for l in f.open(): gather(json.loads(l))
            else: gather(json.loads(f.read_text()))
pool=B/'images';pool.mkdir(exist_ok=True)
roots=[R/'EXP4_EXP6_COCO100/images',ROOT/'experiments/postcommit_remask_20261118/sources/images/images']
origin='https://s3.amazonaws.com/images.cocodataset.org/val2014/'

def prepare(name):
    i=int(name.split('_')[-1].split('.')[0])
    dest=pool/name
    if not dest.exists():
        local=next((d/name for d in roots if (d/name).exists()),None)
        tmp=dest.with_suffix('.partial')
        if local:
            shutil.copyfile(local,tmp)
        else:
            subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','--max-time','35',origin+name,'-o',str(tmp)],check=True)
        assert tmp.read_bytes().startswith(b'\xff\xd8')
        tmp.replace(dest)
    data=dest.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    if i in legacy:
        assert digest==legacy[i]['image_sha256']
    return dict(image_id=i,image=name,image_sha256=digest,image_bytes=len(data),prompt='Please describe the image in detail.',
                conv_template='llava_llada',archived_final500=True,legacy_COCO100=i in legacy,known_review_or_dev=i in known)

with ThreadPoolExecutor(max_workers=8) as pool_threads:
    panel=list(pool_threads.map(prepare,names))
eligible=[r for r in panel if not r['known_review_or_dev']]
order=lambda r:hashlib.sha256(f'240500:{r["image_id"]}'.encode()).digest()
review={r['image_id'] for r in sorted(eligible,key=order)[:100]}
assert len(review)==100
for r in panel:
    r['reserved_semantic100']=r['image_id'] in review
    r['known_exposure_scope']='COCO100_OR_DISCOVERED_HISTORICAL_REVIEW' if r['known_review_or_dev'] else 'OUT_OF_KNOWN_DEVELOPMENT'
d=dict(dataset='MS COCO val2014',history_panel='project final500, archived CoTA++ order',
       paper_identity='UNVERIFIED_WITH_PUBLIC_PAPER_PANEL',native_seed=0,review_seed='240500',
       selection='Archive order; reserve 100 by SHA256 order outside detected historical development/review; before EXP24 outputs',
       archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),panel=panel)
if path.exists():
    assert json.loads(path.read_text())==d,'Frozen panel changed'
else:
    path.write_text(json.dumps(d,indent=2)+'\n')
print(len(panel),sum(x['legacy_COCO100'] for x in panel),len(review),sum(r['image_bytes'] for r in panel))
