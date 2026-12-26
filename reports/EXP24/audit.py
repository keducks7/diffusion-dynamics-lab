"""Inventory archived paths and calculate the set of valid EXP24 reuse matches."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parent
A=H/'EXP-A-Historical-Audit'
B=H/'EXP-B-Frozen-COCO500'
sys.path.insert(0,str(R/'EXP13-A'))
from build import rows,sha,TOK

SPECS={'C1':(256,256,None),'C2':(256,128,None),'C3':(256,64,None),'C4':(256,32,None),'C5':(256,None,.9),'C6':(32,None,.9)}
KEY={'C1':'full_top1','C2':'full_fixed_s128','C6':'block32_threshold_090'}

def csvout(path, data):
    assert data
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        w.writerows(data)

def read(p):
    return json.loads(p.read_text())

def image_id(name):
    return int(Path(name).stem.split('_')[-1])

def histories():
    end=R/'EXP7_EXP10_SEMANTIC/archive/final500_L512.jsonl'
    l512={x['marker']['arm']:x['rows'] for x in rows(end)}
    old=list(csv.DictReader((R/'EXP7_EXP10_SEMANTIC/exp8/history.csv').open()))
    for m in old:
        if m['panel']=='seed42':
            p=(R.parent/m['raw_source'])
            assert sha(p)==m['source_sha256']
            yield m['config'],m['panel'],list(rows(p)),p,m
        else:
            yield m['config'],m['panel'],l512[m['config'].split('L512_B512_')[-1]],end,m
    p=R/'EXP15-length-audit/sources/final500_64_128.jsonl'
    for x in rows(p):
        yield f"L{x['length']}_B{x['length']}_{x['arm']}",'final500',x['rows'],p,{}
    p=R/'EXP4_EXP6_COCO100/paths.jsonl.gz'
    records=list(rows(p))
    for c in sorted({r['config'] for r in records}):
        yield c,'legacy_COCO100',[r for r in records if r['config']==c],p,{}

def main():
    manifest=read(B/'sample_manifest.json')
    panel={r['image_id']:r for r in manifest['panel']}
    arch=read(A/'history_coco100_manifest.json')
    hm={(r['config'],r['image']['image_id']):r for r in arch['tasks']}
    history=list(histories())
    writes=[]; integrity=[]; historic=[]; missing=[]; missing_traces=[]
    augmented=H/'EXP-D-Native-Traces/history_projected.jsonl.gz'
    traces={}
    if augmented.exists():
        for r in rows(augmented):
            fs=r['frames']
            traces[r['config'],r['image_id']]=dict(virtual=all(x.get('virtual') is not None for x in fs),
                                                  before=all(x.get('before') is not None for x in fs),
                                                  plan=all(x.get('plan') is not None for x in fs),writes=all(x.get('writes') is not None for x in fs),
                                                  confidence=all(bool(x.get('p')) for x in fs),entropy=all(bool(x.get('entropy')) for x in fs),
                                                  attention=bool(r.get('attention_sha256')),ids=r['ids'],text=r['text'],nfe=r['nfe'],
                                                  original_sha256=r['original_sha256'])
    facts={x['image_id'] for x in rows(R/'EXP4_EXP6_COCO100/atomic_mentions.jsonl')}
    coverage={};history_endpoint={}
    for config,panel_tag,rr,src,meta in history:
        seen=set()
        source_digest=meta.get("source_sha256") or sha(src)
        for r in rr:
            i=r['image_id'] if 'image_id' in r else image_id(r['image'])
            assert i not in seen
            seen.add(i)
            if panel_tag=='legacy_COCO100':
                history_endpoint[config,i]=r
            t=traces.get((config,i),{}) if panel_tag=='legacy_COCO100' else {}
            if t:
                assert (t['ids'],t['text'],t['nfe'])==(r['ids'],r['text'],r['nfe'])
            rec=dict(config=config,panel=panel_tag,image_id=i,source=str(src.relative_to(R.parent)),
                     source_path_sha256=source_digest,
                     endpoint_token_ids=bool(r.get('ids')),endpoint_text=bool(r.get('text')),
                     virtual=t.get('virtual',False),before_mask=t.get('before',False),
                     planned_write=t.get('plan',False),commit_time=t.get('writes',bool(r.get('commits'))),
                     confidence=t.get('confidence',bool(r.get('commits'))),
                     entropy=t.get('entropy', bool(r.get('commits'))),
                     attention=t.get('attention',False),actual_nfe=r.get('nfe'),
                     model_revision='PINNED_COCO100' if panel_tag=='legacy_COCO100' else 'HISTORICAL_ONLY',
                     fact_review=panel_tag=='legacy_COCO100' and config=='block32_threshold_090' and i in facts,
                     original_trace_sha=t.get('original_sha256'))
            historic.append(rec)
            if not all(rec[k] for k in ('virtual','before_mask','planned_write','commit_time','confidence','entropy')):
                missing_traces.append(dict(config=config,panel=panel_tag,image_id=i,
                                           absent=[k for k in ('virtual','before_mask','planned_write','commit_time','confidence','entropy','attention') if not rec[k]]))
        group=[x for x in historic if (x['config'],x['panel'])==(config,panel_tag)]
        integrity.append(dict(config=config,panel=panel_tag,n_independent=len(seen),n_outputs=len(rr),**{
            k:sum(bool(x[k]) for x in group) for k in ('endpoint_token_ids','endpoint_text','virtual','before_mask','planned_write','commit_time','confidence','entropy','attention','actual_nfe','fact_review')}))
    reuse={}
    for new,(block,steps,tau) in SPECS.items():
        reuse[new]=[]
        known=KEY.get(new)
        for i,r in panel.items():
            old=history_endpoint.get((known,i))
            task=hm.get((known,i))
            ok=(old is not None and task is not None and task['image']['image_sha256']==r['image_sha256']==old['image_sha256'] and
                task['image']['prompt']==r['prompt'] and task['image']['conv_template']==r['conv_template'] and
                (task['L'],task['B'],task['S'],task['tau'])==(256,block,steps,tau) and TOK.decode(old['ids'],skip_special_tokens=True)==old['text'])
            if ok:
                reuse[new].append(i)
            else:
                missing.append(dict(config=new,image_id=i,reason='OUTPUT_ABSENT_AT_VALID_MATCH'))
        writes.append(dict(config=new,L=256,B=block,steps=steps if steps else '256 nominal',threshold=tau,
                           target=500,verified_reuse=len(reuse[new]),new_paths=500-len(reuse[new]),
                           max_new_forward=(steps or 256)*(500-len(reuse[new]))))
    csvout(A/'history_manifest.csv',historic)
    csvout(A/'configuration_audit.csv',writes)
    csvout(A/'asset_integrity.csv',integrity)
    csvout(A/'missing_outputs.csv',missing)
    csvout(A/'missing_trajectories.csv',missing_traces)
    (A/'reuse_ids.json').write_text(json.dumps(reuse,indent=2)+'\n')
    print(writes)

if __name__=='__main__':
    main()
