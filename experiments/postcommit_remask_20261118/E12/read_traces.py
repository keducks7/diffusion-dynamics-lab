"""Read sealed E9-R/E10/E11 traces with their distinct archive schemas."""
from dataclasses import dataclass
from pathlib import Path
import sys
from collections import defaultdict
import hashlib, json

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E10'))
from prepare_e10 import TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read
from audit_trajectory import committed_runs

SPEC=[
 ('022_phrase','E10','Vanilla_S32_022_full_phrase_C.json','C0'),
 ('022_sentence','E10','Vanilla_S32_022_full_sentence_C.json','C0'),
 ('022_sky_phrase','E10','Vanilla_S32_022_full_phrase_C.json','C3'),
 ('022_sky_sentence','E10','Vanilla_S32_022_full_sentence_C.json','C3'),
 ('007_lane','E10','Vanilla_S32_007_full_phrase_C.json','C4'),
 ('066_reference','E11','Vanilla_S32_066_C.json','C3'),
 ('066_ordinary','E11','Vanilla_S32_066_C.json','C4'),
 ('059_hold','E10','Vanilla_S32_059_D.json','full_span_hold_1'),
 ('055_full','E10','Vanilla_S32_055_D.json','full_span'),
 ('069_hold','E10','Vanilla_S32_069_D.json','full_span_hold_1'),
]


def dec(ids):
    # Preserve the positions of holes by rendering contiguous non-MASK runs.
    buf=[]
    parts=[]
    for v in ids:
        if v==MASK:
            if buf:
                parts.append(TK.decode(buf,skip_special_tokens=False))
                buf=[]
            parts.append('□')
        elif v!=EOS:
            buf.append(v)
    if buf:
        parts.append(TK.decode(buf,skip_special_tokens=False))
    return ''.join(parts)


def observed(frame):
    if 'diagnostics' in frame:
        return {r['pos']:dict(top1=r['top1'],top1_probability=r['top1_p'],topk_ids=r['top5_ids'],
                topk_p=r['top5_p'],old_probability=r['original_probability'],old_rank=r['original_rank'],
                margin=r['margin'],entropy_nats=r['entropy']) for r in frame['diagnostics']}
    return {int(p):dict(v,top1_probability=v['topk_p'][v['topk_ids'].index(v['top1'])])
            for p,v in frame['watched'].items()}


def preview(frame,scope):
    pred=observed(frame)
    x=frame['before'].copy()
    for p,v in pred.items():
        assert x[p]==MASK
        x[p]=v['top1']
    return x


def load_traces():
    p10=read(BASE/'E10/plan.json')
    p11=read(BASE/'E11/plan.json')
    result=[]
    for label,directory,name,arm in SPEC:
        case='_'.join(name.split('_')[:3])
        path=BASE/directory/'evidence/run'/name
        root=read(path)
        r=next(t for t in root['arms'] if t['name']==arm)
        if directory=='E11':
            s=next(z for z in p11['states'] if z['case']==case)
            scope=s['B']; source=s['state']; orig=s['orig']
            ref=s['A']; meta=s
        elif name.endswith('_D.json'):
            s=next(z for z in p10['D'] if z['case']==case)
            scope=s['span'];source=s['base_state'];orig=s['original_ids'];ref=s['reference'];meta=s
        else:
            stage=root['stage']
            s=next(z for z in p10['main'] if z['case']==case and z['stage']==stage)
            scope=s['scope'];source=s['base_state'];orig=s['original_ids'];ref=s['reference']
            meta=next(z for z in p10['original_cases'] if z['case']==case)
        frames=r['frames']
        assert frames[0]['forward']+len(frames)-1==r['logical_nfe']
        assert set(scope).isdisjoint(ref) and len(scope)>1
        assert frames[-1]['after']==r['final_ids'] and MASK not in r['final_ids']
        assert r['final_ids'][-1]==EOS and r['final_ids'].count(EOS)==1
        for i,f in enumerate(frames):
            assert i==0 or (f['before']==frames[i-1]['after'] and f['forward']==frames[i-1]['forward']+1)
            assert len(f['positions'])==len(f['ids'])==f['quota']==len(set(f['positions']))
            x=f['before'].copy()
            for pos,id in zip(f['positions'],f['ids'],strict=True):
                assert x[pos]==MASK
                x[pos]=id
            if 'after_model' in f:
                assert x==f['after_model']
            for pos,id in f.get('explicit_restore',[]):
                assert x[pos]==MASK and pos not in f['positions']
                x[pos]=id
            assert x==f['after']
            assert set(observed(f))=={j for j in scope if f['before'][j]==MASK}
        result.append(dict(label=label,case=case,arm_name=arm,scope=scope,reference=ref,
                           source_state=source,native_ids=orig,arm=r,frames=frames,meta=meta,
                           archive=str(path.relative_to(BASE)),archive_sha256=sha(path)))
    return p10,p11,result


if __name__=='__main__':
    _,_,runs=load_traces()
    for a in runs:
        print('\n',a['label'])
        last=None
        for f in a['frames']:
            x=preview(f,a['scope'])
            c=dec([x[j] for j in a['scope']])
            j=[p for p in f['positions'] if p in a['scope']]
            if c!=last or j:
                print(f['forward'],f['quota'],len(observed(f)),j,repr(c))
            last=c
