"""Seal minimal panels using only existing trajectories and labels."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE),str(BASE/'E5-A')]
from e1 import EOS, MASK, TOKENIZER, Tokenizer
from prediction import detect, signature

KINDS=('R1','R2','Partial_R3','Sentence_R3')
FAILED='P4_B32_000000022718'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def csv_out(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def freeze(b32,b128,tk,special):
    categories={}
    for case,row in b32.items():
        hits,unmapped=detect(tk,row['ids'],special)
        categories[case]={k:sum(x['kind']==k for x in hits) for k in KINDS}
    positive=[FAILED,next(name for name,counts in categories.items()
                          if name!=FAILED and counts['Partial_R3'])]
    clean=[name for name,counts in categories.items()
           if not any(counts.values()) and b32[name]['stratum']=='clean_control'][:2]
    assert len(set(positive+clean))==4
    selected=[]
    for yes,no in zip(positive,clean,strict=True):
        def key(frame):
            old,_=detect(tk,frame['before'],special)
            new,_=detect(tk,frame['after'],special)
            before={signature(e) for e in old}
            return -sum(e['kind'] in KINDS[:3] and signature(e) not in before for e in new),frame['forward']
        early=min(b32[yes]['trace'][:24],key=key)['forward']
        for group,name in (('repetition_archive',yes),('negative_archive',no)):
            for role,index in (('with_future',early),('no_future',32)):
                selected.append(dict(case=name,group=group,role=role,forward=index,block_size=32))
    matrix=[]
    for row in selected:
        s=b32[row['case']]
        f=s['trace'][row['forward']-1]
        matrix.append(dict(**row,image=s['image'],image_sha256=s['image_sha256'],prompt=s['prompt'],
                  conv_template=s['conv_template'],g0=s['g0'],before=f['before'],archive_positions=f['positions'],
                  archive_ids=f['proposed'],archive_confidence=f['confidence'],block=f['block'],
                  source=s['source'],source_sha256=s['source_sha256'],source_vision=s.get('source_vision')))
    locked_a=[]
    hist=read(BASE/'e3/e3_native_replay.json')['rows']
    for case in ('Vanilla_S32_007','Vanilla_S32_022'):
        s=b128[case]
        assert hist[case+'_T1']['passed']
        spans=[set(range(*pair)) for pair in s['copy_ranges']]
        atypical=set(s['anomalous_positions'])
        options=[]
        for f in s['trace']:
            before=f['before']
            stop=before.index(EOS) if EOS in before else len(before)
            for target,other in (spans,spans[::-1]):
                for q in sorted(target.intersection(f['positions'])):
                    if q>=stop or before[q]!=MASK:
                        continue
                    pairs=[]
                    for p in sorted(other):
                        ordinary=2*q-p
                        if (0<=p<stop and 0<=ordinary<stop and ordinary not in atypical|spans[0]|spans[1]
                              and before[p] not in special and before[ordinary] not in special):
                            pairs.append((p,ordinary))
                    if len(pairs)>=2:
                        options.append((f['forward'],q,pairs))
        if not options:
            continue
        fidx,q,pairs=min(options)
        f=s['trace'][fidx-1]
        locked_a.append(dict(case=case,group='sentence_repeat',role='matched_cross_copy',
            forward=fidx,block_size=128,block=0,image=s['image'],image_sha256=s['image_sha256'],
            prompt=s['prompt'],conv_template=s['conv_template'],g0=s['expanded_prompt_tokens'],before=f['before'],
            archive_positions=f['positions'],archive_ids=f['proposed'],archive_confidence=f['confidence'],
            source=s['source_trace_path'],source_sha256=s['trace_sha256'],source_vision=s['source_vision'],
            query=q,copy_keys=[p for p,_ in pairs],normal_keys=[n for _,n in pairs]))
    assert len(locked_a)==2
    for row in matrix+locked_a:
        row['state_sha256']=digest(row['before'])
        assert len(row['before'])==128
        assert all(row['before'][p]==MASK for p in row['archive_positions'])
        assert sha(BASE/'sources/images/images'/row['image'])==row['image_sha256']
    return matrix,locked_a,categories


def main():
    old=read(BASE/'E5-B-E5-C/input.json')
    e5a=read(BASE/'E5-A/input.json')
    tk=Tokenizer.from_file(str(TOKENIZER))
    special={i for i,t in tk.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,126081,126080,126346,126347}
    matrix,locked_a,categories=freeze(old['states'],e5a['states'],tk,special)
    failed=old['states'][FAILED]
    f=failed['trace'][0]
    gate=dict(case=FAILED,group='archive_mismatch',role='strict_pair_gate',forward=1,block_size=32,block=0,
        image=failed['image'],image_sha256=failed['image_sha256'],prompt=failed['prompt'],conv_template=failed['conv_template'],
        g0=failed['g0'],before=f['before'],archive_positions=f['positions'],archive_ids=f['proposed'],
        archive_confidence=f['confidence'],state_sha256=digest(f['before']),
        source=failed['source'],source_sha256=failed['source_sha256'],source_vision=None)
    archive=BASE.parents[1]/gate['source']
    assert sha(archive)==gate['source_sha256']
    with gzip.open(archive,'rt') as f:
        d=json.load(f)
    assert d['observations']['trace'][0]['confidence']==gate['archive_confidence']
    assert len({r['image'] for r in matrix})==4
    assert {r['role'] for r in matrix}=={'with_future','no_future'}
    # This gate authorizes no intervention in this run. A later experiment requires a frozen
    # already-committed candidate set and its own native continuation check.
    policy=dict(seed=0,archive_abs_tolerance=.003,paired_abs_logit_tolerance=0.,
        b32_selection='Retain failed-image positive, then first distinct Partial R3 positive in frozen B32 names. First two clean_control names. Match early frames by index: maximize archived D2 events in first 24 forwards, earliest tie. Forward 32 identity for each.',
        b128_selection='Two E3 validated complete-sentence cases. Earliest native-planned target with at least two committed other-copy keys and committed normal keys mirrored around the same query. Earliest target by position on tie. Freeze all available mirrored pairs.',
        b128_scope='Remove only distance-matched subset of other-copy keys for one target query; retrospective, no T2M.',
        repair_gate='Target positions studied in B-R1 are MASK at prediction time; no committed-candidate selector panel or matched native continuation is part of this sealed run. No repair until committed-state evidence also meets all user gates.',
        primary_aggregation='Independent images, then fixed queries. Repeat flag means current V0 D1 or D2. Final spans are offline labels only. Compare early states; no-future identities are controls.')
    payload=dict(gate=gate,b32=matrix,b128=locked_a,policy=policy,source_lock=old['source_lock'],
                 specials=sorted(special),tokenizer_sha256=sha(TOKENIZER),prior_plan_sha256=sha(BASE/'E5-B-E5-C/input.json'))
    p=HERE/'plan.json'
    raw=json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if p.exists():
        assert raw==p.read_text()
    else:
        p.write_text(raw)
    (HERE/'seal.json').write_text(json.dumps({'plan_sha256':sha(p)})+'\n')
    c32=[]
    for case,row in old['states'].items():
        c32.append(dict(case=case,image=row['image'],stratum=row['stratum'],**categories[case],
            gpu_panel=case in {s['case'] for s in matrix},source_sha256=row['source_sha256']))
    csv_out('ebr_b32_block_panel.csv',c32)
    allrows=list(csv.DictReader((BASE/'e1_taxonomy.csv').open()))
    pos=[r for r in allrows if r['Sentence']=='True']
    available={c['case'] for c in locked_a}
    controls=[]
    used={r['image_id'] for r in pos}
    for row in pos:
        matched=min((r for r in allrows if r['condition']==row['condition'] and r['Sentence']=='False' and
                      int(r['mapping_legal_count'])>0 and r['image_id'] not in used),
                     key=lambda r:digest(('EBR-matched',row['case_id'],r['image_id'])))
        used.add(matched['image_id'])
        controls.append((matched,row['case_id']))
    c128=[]
    for r,pair in [(r,r['case_id']) for r in pos]+controls:
        c128.append(dict(case=r['case_id'],image_id=r['image_id'],image=r['image'],condition=r['condition'],
            sentence_positive=r['Sentence']=='True',matched_positive=pair,trace_sha256=r['trace_sha256'],
            mapped_legal_tokens=r['mapping_legal_count'],e3_native_continuation_verified=r['case_id'] in available,
            gpu_cross_copy_probe=r['case_id'] in available))
    csv_out('ebr_b128_sentence_panel.csv',c128)
    print('frozen',sha(p),[(r['case'],r['forward']) for r in matrix+locked_a])


if __name__=='__main__':
    main()
