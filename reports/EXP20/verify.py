"""Check source SHA, inventory conservation, complete table dimensions and time-order receipts."""
from collections import Counter,defaultdict
import csv
import hashlib
import json

from taxonomy import ARCH,H,R,jl,load,write_csv

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    native={r['image_id']:r for r in jl(R/'EXP13-A/native_projection.jsonl.gz')}
    ds=load()
    rows=jl(H/'EXP-B/offline_outputs.jsonl')
    output={(r['image_id'],r['arm']):r for r in rows}
    assert len(output)==len(rows)==300
    assert {i for i,a in output}==native.keys()
    cmp=[]
    for i,d in ds.items():
        r=native[i]
        image=ARCH/'images'/f'COCO_val2014_{i:012d}.jpg'
        assert image.is_file() and r['image_sha']==sha(image)
        original=output[i,'A']
        assert original['text']==d['text']==r['text'] and original['source_sha']==d['source_sha']
        c=output[i,'C'];m=output[i,'D']
        assert c['unique_correct']==m['unique_correct']==original['unique_correct']
        assert all(not z['lost_correct'] and not z['new_correct'] and not z['new_errors'] for z in (c,m))
        assert m['redundant_determinate']<=c['redundant_determinate']<=original['redundant_determinate']
        types=Counter(r['type'] for r in d['sentences'] if r['repeated_determinate'] or r['necessary'])
        cmp.append(dict(image_id=i,source_sha=d['source_sha'],image_sha=r['image_sha'],type_counts=dict(types),
                        native_repeat=original['redundant_determinate'],remaining_C=c['redundant_determinate'],
                        remaining_D=m['redundant_determinate'],retained_correct=m['preserved_correct'],
                        C_strict=c['strict_faithful_improvement'],D_strict=m['strict_faithful_improvement']))
    write_csv(H/'EXP-A/image_audit.csv',cmp)
    invariant={k:sum(r['redundant_determinate'] for r in rows if r['arm']==k) for k in 'ACD'}
    assert invariant==dict(A=377,C=52,D=23)
    assert sum(r['unique_correct'] for r in rows if r['arm']=='D')==865
    assert sum(r['arm']=='D' and r['strict_faithful_improvement'] for r in rows)==71
    time=list(csv.DictReader((H/'EXP-C/retrospective_stages.csv').open()))
    assert len(time)==80
    for r in time:
        if r['status']=='MEASURED':
            assert r['S2_exact_virtual']==r['history_S2']
            assert int(r['S4_complete'])>=int(r['S2_exact_virtual'])>int(r['reference_complete'])
    reviewed=list(csv.DictReader((H/'EXP-C/reviewed_virtual_events.csv').open()))
    assert len(reviewed)==200
    assert sum(bool(r['joint_commit_window_earliest']) for r in reviewed)==1
    actions=list(csv.DictReader((H/'EXP-C/intervention_stages.csv').open()))
    assert Counter(r['source'] for r in actions)=={'EXP12':21,'EXP13-A2':27,'EXP13-A3':45,'EXP17':4,'VEGR-v0':3}
    print('Verified 100 original image SHA and text joins, 300 offline outputs with inventory conservation, 80 retrospective events 200 direct review rows, and 100 archived intervention records.')

if __name__=='__main__':
    main()
