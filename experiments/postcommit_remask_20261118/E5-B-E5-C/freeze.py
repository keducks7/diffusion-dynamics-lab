"""Freeze B32 trajectories for E5-B before looking at any new logits."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PROJECT=BASE.parents[1]
sys.path[:0]=[str(BASE),str(BASE/'E5-A')]
import e1
from prediction import detect

OLD=BASE/'E5-A-block/evidence'
FULL=BASE/'E5-A-block-full-suffix/evidence'
PANEL=BASE/'E5-A/input.json'
IMAGES=BASE/'sources/images/images'
MASK=126336
EOS=126348


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(path):
    with gzip.open(path,'rt') as stream:
        return json.load(stream)


def check(trace,ids):
    prev=[MASK]*128
    assert len(trace)==32 and len(ids)==128 and MASK not in ids
    for index,row in enumerate(trace):
        assert (row['forward'],row['block'])==(index+1,index//8) and row['before']==prev
        assert len(row['positions'])==len(set(row['positions']))==4
        prev=prev.copy()
        for p,t in zip(row['positions'],row['proposed'],strict=True):
            assert p//32==row['block'] and prev[p]==MASK
            prev[p]=t
        assert prev==row['after']
    assert prev==ids


def eos_record(method,case,trace,ids,path):
    eos=[(row['forward'],p,score) for row in trace
         for p,token,score in zip(row['positions'],row['proposed'],row['confidence'],strict=True) if token==EOS]
    final=ids.index(EOS) if EOS in ids else None
    assert final==min((p for _,p,_ in eos),default=None)
    first_commit=next((row for row in eos if row[1]==final),None)
    return dict(method=method,case=case,position=final+1 if final is not None else None,
                forward=first_commit[0] if first_commit else None,
                argmax_probability=first_commit[2] if first_commit else None,
                rank=1 if first_commit else None,raw_logit=None,
                first_eos_committed_forward=min((row[0] for row in eos),default=None),
                forwards_after_first_eos=32-min((row[0] for row in eos),default=32),
                source=str(path.relative_to(PROJECT)),source_sha256=sha(path))


def main():
    tok=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    special={i for i,t in tok.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,126081,126080,126346,126347}
    sealed=json.loads(PANEL.read_bytes())
    states={}
    classifications=[]
    eos=[]
    roots=[OLD/'run',*(p/'run' for p in FULL.iterdir() if p.is_dir())]
    for root in roots:
        evidence=root.parent
        hashes=json.loads((evidence/'remote_hashes.json').read_bytes())
        for path in sorted(root.glob('*/*.json.gz')):
            assert sha(path)==hashes[str(path.relative_to(evidence))]
            d=archive(path)
            ids,trace=d['ids'],d['trace']
            method,case=d['method'],d['case']
            check(trace,ids)
            eos.append(eos_record(method,case,trace,ids,path))
            if method=='vanilla_b32':
                source=sealed['states'][case]
                assert sha(IMAGES/source['image'])==source['image_sha256']
                states[case]=dict(case_id=case,image=source['image'],image_sha256=source['image_sha256'],
                                  conv_template=source['conv_template'],prompt=source['prompt'],
                                  g0=source['expanded_prompt_tokens'],trace=trace,ids=ids,
                                  stratum='original_panel',source=str(path.relative_to(PROJECT)),source_sha256=sha(path))
                if 'source_vision' in source:
                    states[case]['source_vision']=source['source_vision']
                events,rejected=detect(tok,ids,special)
                classifications.append(dict(case=case,image=source['image'],split='original_panel',
                    event_counts=dict(Counter(e['kind'] for e in events)),unmapped_chunks=rejected))
    assert len(eos)==35 and len(states)==7
    images={d['image'] for d in states.values()}
    pool=PROJECT/'reports/resource_changes/A800_20261109/heartbeats/20261109_1404'
    candidates=[]
    for path in sorted(pool.glob('**/Vanilla_B32_S32/attempt1/*.json.gz')):
        d=archive(path)
        assert d['passed'] and d['ids_equal'] and d['observed_nfe']==32 and d['seed']==0
        trace=d['observations']['trace']
        ids=trace[-1]['after']
        check(trace,ids)
        events,rejected=detect(tok,ids,special)
        counts=dict(Counter(e['kind'] for e in events))
        case='P4_B32_'+d['image'].removesuffix('.jpg').split('_')[-1]
        classifications.append(dict(case=case,image=d['image'],split='archive_pool',
            event_counts=counts,unmapped_chunks=rejected))
        if d['image'] not in images and (IMAGES/d['image']).is_file():
            rank=hashlib.sha256(('E5B-fixed-v1:'+d['image']).encode()).hexdigest()
            candidates.append((rank,case,d['image'],counts,path,trace,ids))
    for label,predicate in (
        ('partial_repeat',lambda counts:bool(counts.get('Partial_R3'))),
        ('clean_control',lambda counts:not counts),
    ):
        eligible=[c for c in sorted(candidates) if predicate(c[3])]
        assert len(eligible)>=4
        for _,case,image,counts,path,trace,ids in eligible[:4]:
            states[case]=dict(case_id=case,image=image,image_sha256=sha(IMAGES/image),
                prompt='Please describe the image in detail.',conv_template='llava_llada',
                g0=trace[0]['g0'],trace=trace,ids=ids,stratum=label,
                source=str(path.relative_to(PROJECT)),source_sha256=sha(path))
    assert len(states)==15 and len({r['image'] for r in states.values()})==15
    policy=dict(dataset='existing B32 COCO archives', config=dict(L=128,B=32,S=32,temperature=0,seed=0),
        supplement='SHA256(E5B-fixed-v1:+image); first four independent Partial_R3 positives and first four independent clean controls; reused only archived states',
        sampled_block_steps=[1,8],layers=[0,8,16,24,31],
        positions='the four legal V0 planned commits per selected Forward; all active masked predictions for D1',
        ranking='risk+JS uses risk first and JS descending; risk-only uses risk then absolute position; low confidence uses V0 p_top1 ascending; random sha256(E5B-fixed-v1 + case + forward + position)',
        gate2='Whole-sentence R3 is primary. Require at least four independent positive and four independent negative requests in the frozen panel and a strictly positive per-image paired improvement over risk-only and low-confidence with an exact sign test p<0.05. Exploratory R1/R2/Partial_R3 cannot turn on B3.',
        high_sensitivity='rank top half of four planned candidates within state, breaking ties by absolute position. No threshold search.')
    payload=dict(policy=policy,source_lock=sealed['source_lock'],states=states,eos=eos,classifications=classifications)
    path=HERE/'input.json'
    value=json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if path.exists():
        assert path.read_text()==value
    else:
        path.write_text(value)
    print(json.dumps(dict(images=len(states),eos_rows=len(eos),input_sha256=sha(path),
         by_source={split:dict(Counter(k for row in classifications if row['split']==split for k in row['event_counts']))
                    for split in ('original_panel','archive_pool')}),ensure_ascii=False))


if __name__=='__main__':main()
