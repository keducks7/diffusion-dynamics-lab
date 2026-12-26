"""Seal native COCO500 results after both thresholds complete. CPU-only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
    return h.hexdigest()

def project(row,source,historical,summary,config):
    full=summary(row,historical)
    frames=row['frames'] if historical else row['trace']
    mask=126336
    first={}
    for t,f in enumerate(frames,1):
        if f.get('t',f.get('forward'))!=t:
            raise ValueError(f'{source}: Forward order')
        before=f['before']; after=f['after']
        virtual=f.get('virtual')
        if not (len(before)==len(after)==len(virtual or [])==256):
            raise ValueError(f'{source}: incomplete token state at F{t}')
        if any(v!=x for v,x in zip(virtual,before) if x!=mask):
            raise ValueError(f'{source}: Virtual changed committed ID')
        positions=[j for j,_ in f['writes']]
        plan=f.get('plan') if historical else f.get('selected')
        if plan is None or sorted(plan)!=sorted(positions) or len(set(positions))!=len(positions):
            raise ValueError(f'{source}: planned/actual write mismatch')
        for j,token in f['writes']:
            if j in first or virtual[j]!=token:
                raise ValueError(f'{source}: invalid write')
            first[j]=t
    if full['status']!='COMPLETE' or not all(j in first for j in range(len(row['ids']))):
        raise ValueError(f'{source}: incomplete written body')
    return dict(config=config,image_id=row['image_id'],image_sha256=row['image_sha256'],source=source,
                ids=row['ids'],text=row['text'],nfe=row['nfe'],trace_valid=True,
                write_steps=[first[j] for j in range(len(row['ids']))],
                body_length=len(row['ids']),lexical={k:full[k] for k in ('R1','R2','R3','R3_evaluable','R3_pairs','raw_adjacent')},
                historical=historical)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--exp24',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    base=args.exp24.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    ready=out/'ready.json'
    if ready.exists():
        return
    sys.path.insert(0,str(base))
    from threshold500 import summarize_path,read
    sample=base/'sample_manifest.json'
    panel=read(sample)['panel']
    ids={r['image_id'] for r in panel}
    assert len(panel)==len(ids)==500
    seal=sha(sample)
    for c in ('C6','C7'):
        s=read(base/(c+'-results')/'summary.json')
        if not (s['complete']==500 and s['failed_or_incomplete']==0 and s['smoke_pass'] and s['panel_sha256']==seal):
            raise SystemExit(f'WAITING_FOR_{c}_500_VALIDATED')
    pinned=sha(base.parent/'run100/model_revision.json')
    older={r['image_id']:r for r in read(base/'C6_history.json.gz')}
    assert len(older)==48 and older.keys()<=ids
    temporary=out/'native_review_inputs.partial.gz'
    with gzip.open(temporary,'wt',compresslevel=3) as f:
        for cfg,tau in (('C6',.9),('C7',.8)):
            folder=base/'paths'/cfg
            present={int(p.name.split('.')[0]) for p in folder.glob('*.json.gz')}
            expected=ids-older.keys() if cfg=='C6' else ids
            if present!=expected:
                raise ValueError(f'{cfg}: archive membership differs from frozen panel')
            for im in panel:
                i=im['image_id']
                historical=cfg=='C6' and i in older
                path=folder/f'{i}.json.gz'
                row=older[i] if historical else read(path)
                assert row['image_id']==i and row['image_sha256']==im['image_sha256']
                assert (row['L'],row['B'],row['S'],row['tau'])==(256,32,None,tau)
                if historical:
                    assert row['config']=='block32_threshold_090'
                    source=f'EXP24/C6_history.json.gz#image_id={i}'
                    digest=row['original_sha256']
                else:
                    assert row['config']==cfg and row['panel_sha']==seal and row['prompt']==im['prompt']
                    assert row['model_revision_sha']==pinned
                    source=f'EXP24/paths/{cfg}/{i}.json.gz'
                    digest=sha(path)
                recovered=project(row,source,historical,summarize_path,cfg)
                recovered['trace_sha256']=digest
                f.write(json.dumps(recovered,ensure_ascii=False,separators=(',',':'))+'\n')
    path=out/'native_review_inputs.jsonl.gz'
    temporary.replace(path)
    r=dict(status='READY',panel_sha256=seal,n_paths=1000,n_per_group=500,c6_legacy_reuse=48,
           projection_sha256=sha(path),native_model_revision_sha256=pinned,gpu_forward=0)
    receipt=out/'ready.tmp'
    receipt.write_text(json.dumps(r,indent=2)+'\n')
    receipt.replace(ready)
    print(json.dumps(r),flush=True)

if __name__=='__main__':
    main()
