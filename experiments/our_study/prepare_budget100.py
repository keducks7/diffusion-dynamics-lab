"""Freeze outcome-independent text/image samples before any budget sweep."""
import hashlib
import json
from pathlib import Path
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/our_study/budget100'
SEED=20261030
REV='35f0aa359452ba8147b34d925684fccee26679cc'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    import pyarrow.parquet as pq
    from PIL import Image
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/'manifest.json').exists():raise RuntimeError('Frozen manifest already exists; do not resample')
    src=DATA/'source';textfile=src/'writingprompts_test.parquet';metafile=src/'captions_val2014.json'
    table=pq.read_table(textfile,columns=['prompt']).to_pylist()
    unique={}
    for idx,row in enumerate(table):
        raw=row['prompt'];normalized=re.sub(r'^\s*\[\s*[A-Za-z]+\s*\]\s*','',raw).strip()
        if normalized and normalized not in unique:unique[normalized]={'source_row':idx,'raw_prompt':raw,'normalized_prompt':normalized}
    population=sorted(unique.values(),key=lambda r:r['source_row'])
    text=random.Random(SEED).sample(population,100)
    text_lines=[]
    for i,r in enumerate(text):
        r['id']=f'wp-{i:03d}'
        text_lines.append(json.dumps({'id':r['id'],'prompt':'Write a story based on the following prompt:\n\n'+r['normalized_prompt']},ensure_ascii=False)+'\n')
    payload=''.join(text_lines);promptfile=DATA/'writingprompts100.jsonl'
    if promptfile.exists():assert promptfile.read_text()==payload,'Never change frozen prompts'
    else:promptfile.write_text(payload)
    annotation=json.loads(metafile.read_text())
    assert sha(metafile)=='ee4c7a657443714cc448e12e6193c4d4616de8ad2382a07b8f702ee5e3c46d2b','COCO metadata differs from earlier verified source'
    images=random.Random(SEED).sample(sorted(annotation['images'],key=lambda r:r['id']),100)
    # Freeze identities before retrieval and never replace missing/problematic images.
    selection={'seed':SEED,'text_source_revision':REV,'text_source_sha256':sha(textfile),
        'text_test_rows':len(table),'text_unique_nonempty_prompts':len(population),'text_samples':text,
        'coco_metadata_sha256':sha(metafile),'image_ids':[r['id'] for r in images],
        'policy':'Independent random.Random(seed).sample from each fixed population; exact prompt dedup and tag stripping before sampling; no outcome filtering; missing images not replaced.'}
    save(DATA/'selection.json',selection)
    imroot=DATA/'coco_images';imroot.mkdir(exist_ok=True)
    old=json.loads((ROOT/'data/our_study/coco16/coco16_manifest.json').read_text())
    def download(row):
        dest=imroot/row['file_name'];oldfile=Path(old['image_root'])/row['file_name']
        if oldfile.exists():dest.write_bytes(oldfile.read_bytes())
        elif not dest.exists():
            for attempt in range(3):
                try:
                    url='https://s3.amazonaws.com/images.cocodataset.org/val2014/'+row['file_name']
                    with urllib.request.urlopen(url,timeout=45) as response:payload=response.read()
                    dest.write_bytes(payload);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2)
        with Image.open(dest) as im:
            assert im.size==(row['width'],row['height']);im.verify()
        return {**row,'download':{'sha256':sha(dest),'bytes':dest.stat().st_size,
            'url':'https://s3.amazonaws.com/images.cocodataset.org/val2014/'+row['file_name']}}
    with ThreadPoolExecutor(max_workers=4) as pool:verified=list(pool.map(download,images))
    save(DATA/'coco100_manifest.json',{'dataset':'COCO val2014','selection_seed':SEED,'image_root':str(imroot),
         'images':verified,'selection_sha256':sha(DATA/'selection.json')})
    save(DATA/'manifest.json',{'selection_seed':SEED,'text_n':100,'image_n':100,'text_source_revision':REV,
         'writingprompts_sha256':sha(DATA/'writingprompts100.jsonl'),'coco_manifest_sha256':sha(DATA/'coco100_manifest.json'),
         'selection_sha256':sha(DATA/'selection.json'),'frozen_before_inference':True})
    print('Frozen 100 text prompts and 100 verified COCO images',flush=True)

if __name__=='__main__':main()
