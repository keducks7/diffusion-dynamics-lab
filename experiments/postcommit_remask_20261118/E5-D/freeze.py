"""Freeze E5-D states and matching rules without looking at new logits."""
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
import e1

EOS=e1.EOS
MASK=e1.MASK


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_trace(trace,n):
    assert len(trace)==n and all(len(f['positions'])==128//n for f in trace)
    old=[MASK]*128
    commits={}
    for step,row in enumerate(trace,1):
        assert row['forward']==step and row['before']==old
        current=old.copy()
        for p,token,conf in zip(row['positions'],row['proposed'],row['confidence'],strict=True):
            assert p not in commits and old[p]==MASK
            commits[p]=dict(forward=step,id=token,confidence=conf)
            current[p]=token
        assert row['after']==current
        old=current
    return commits


def pack(case,row,anchors,lexical,events,trace,ref,scope):
    t,i,j=anchors
    f=trace[t-1]
    commits=check_trace(trace,len(trace))
    assert commits[i]['forward']==t and commits[j]['forward']<t
    assert f['before'][i]==MASK and f['before'][j]==commits[j]['id']
    assert i in lexical and j in lexical
    finish=trace[-1]['after']
    assert finish==row['raw_ids'] and finish.index(EOS)==127
    groups=[e for e in events if e['type']=='S' and e['mapped'] and
            any(i in a and j in b for a,b in [(e['first_legal_positions'],e['later_legal_positions']),
                                              (e['later_legal_positions'],e['first_legal_positions'])])]
    assert groups
    group=groups[0]
    copy_a=group['first_legal_positions']
    copy_b=group['later_legal_positions']
    other=copy_b if i in copy_a else copy_a
    exceptional={p for e in events for k in ('first_legal_positions','later_legal_positions') for p in e[k]}
    ordinary=[p for p in f['positions'] if p!=i and p in lexical and p not in exceptional
              and lexical[p]['type']=='word' and commits[p]['id'] not in (MASK,EOS)]
    normal=min(ordinary,key=lambda p:(abs(commits[p]['confidence']-commits[i]['confidence']),p),default=None)
    return dict(case=case,scope=scope,image=row['image'],image_id=row['image_id'],image_sha256=row['image_sha256'],
        forward=t,steps=len(trace),block_size=128,g0=f['g0'],prompt=row['prompt'],conv_template=row['conv_template'],
        source_vision=row.get('source_vision'),before=f['before'],state_sha256=state_sha(f['before']),
        archive_positions=f['positions'],archive_ids=f['proposed'],archive_confidence=f['confidence'],
        i=i,j=j,anchor_commit=commits[j],query_commit=commits[i],commits=commits,other=other,
        target_words=group['words'],copy_ranges=[copy_a,copy_b],lexical=lexical,exceptional=sorted(exceptional),
        normal=normal if scope=='primary' else None,trace=trace[t-2:] if t>1 else trace,
        source=ref['source'],source_sha256=ref['sha256'])


def lexical_map(tk,display,ids):
    meta=e1.align(tk,display,ids,True)
    assert meta['roundtrip_exact']
    vocab={}
    for p in meta['legal_positions']:
        a,b=meta['layout_offsets'][p]
        text=display[a:b]
        if text.strip():
            vocab[p]=dict(text=text,type='word' if any(c.isalnum() for c in text) else 'punctuation')
    events=e1.spans(display)
    e1.map_events(events,meta)
    return vocab,events


def main():
    prior=BASE/'E5-B-R'
    plan=read(prior/'plan.json')
    assert sha(prior/'plan.json')==read(prior/'seal.json')['plan_sha256']
    val=read(prior/'ebr_validation.json')
    assert val['paired_gate_passed'] and val['identity_controls_passed']==4
    ebr=prior/'evidence_retry2'
    hashes=read(ebr/'remote_hashes.json')
    d0=[]
    for row in plan['b32']:
        file=f'run/B32-{row["case"]}-{row["forward"]}.json'
        assert sha(ebr/file)==hashes[file]
        saved=read(ebr/file)
        assert saved['control']['archive_plan_match'] and saved['control']['same_view_exact']
        d0.append(dict(**row,ebr_effects=saved['effects'],ebr_embedding=saved['control']['image_embedding_sha256'],
                       ebr_sha256=hashes[file]))
    source=read(BASE/'E5-A/input.json')
    readiness=read(BASE/'e3/e3_native_replay.json')['rows']
    tk=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    states=[]
    inventory=[]
    for case,t,i,j,cf in [('Vanilla_S32_022',24,84,118,5),('Vanilla_S32_007',17,36,14,7)]:
        row=source['states'][case]
        assert readiness[case+'_T1']['passed']
        assert sha(ROOT/row['source_trace_path'])==row['trace_sha256']
        archive=read(ROOT/row['source_trace_path'])
        assert archive['trace']==row['trace']
        vocab,events=lexical_map(tk,row['original_text'],row['effective_ids'])
        rec=pack(case,row,(t,i,j),vocab,events,row['trace'],
                 dict(source=row['source_trace_path'],sha256=row['trace_sha256']),'primary')
        assert rec['anchor_commit']['forward']==cf and rec['normal'] is not None
        assert rec['i']==i and rec['j']==j and rec['query_commit']['forward']==t
        states.append(rec)
        inventory.append(dict(case=case,image=row['image'],mapped='yes',status='frozen_primary'))
    refs=read(BASE/'sources/p5v/p2_fixed_references.json')
    rows=csv.DictReader((prior/'ebr_b128_sentence_panel.csv').open())
    for r in rows:
        case=r['case']
        if r['sentence_positive']!='True' or case in {s['case'] for s in states}:continue
        inv=dict(case=case,image=r['image'],mapped='no',status='no_legal_token_mapping')
        inventory.append(inv)
        if int(r['mapped_legal_tokens'])==0:continue
        cond,idx=case.rsplit('_',1)
        reference=refs['conditions'][cond][int(idx)]
        assert reference['image']==r['image']
        path=e1.P2/cond/'traces'/f'{idx}.json'
        if not path.is_file():
            inv.update(mapped='yes',status='trace_missing')
            continue
        assert sha(path)==r['trace_sha256']
        data=read(path)
        assert data['ids_equal'] and data['nfe']==data['nfe_reference']
        trace=data['trace']
        commits=check_trace(trace,data['nfe'])
        raw=reference['raw_ids']
        ids=reference['effective_ids']
        assert trace[-1]['after']==raw and ids==data['metrics']['ids']
        display=tk.decode(ids,skip_special_tokens=True)
        vocab,events=lexical_map(tk,display,ids)
        options=[]
        for e in events:
            if e['type']!='S' or not e['mapped']:continue
            a,b=e['first_legal_positions'],e['later_legal_positions']
            for target,other in ((a,b),(b,a)):
                for i in target:
                    for j in other:
                        if (i in vocab and j in vocab and vocab[i]['type']=='word' and
                            commits[j]['id']==commits[i]['id'] and commits[j]['forward']<commits[i]['forward'] and
                            trace[commits[i]['forward']-1]['before'][127]==EOS):
                            options.append((commits[i]['forward'],i,j))
        if not options:
            inv.update(mapped='yes',status='no_eligible_matching_order')
            continue
        image=BASE/'sources/images/images'/r['image']
        if not image.is_file():
            inv.update(mapped='yes',status='image_missing')
            continue
        row=dict(raw_ids=raw,image=r['image'],image_id=int(r['image_id']),image_sha256=sha(image),
                 prompt='Please describe the image in detail.',conv_template='llava_llada')
        rec=pack(case,row,min(options),vocab,events,trace,
                 dict(source=str(path.relative_to(ROOT)),sha256=sha(path)),'supplement')
        states.append(rec)
        inv.update(mapped='yes',status='frozen_supplement_pending_live_validation')
    assert len(inventory)==7
    policy=dict(seed=0,attention_layers=[16,24,31],shallow_attention_layer=0,
        attention='unweighted mean post-RoPE attention across all 32 heads equally in three fixed deep layers',
        candidate='At most 3 each of cross-copy, local (nearest), high attention, and controls. Primary known copy anchor retained. Shared candidate count and input set for both targets in a primary state; same additional MASK. Ranking and region are frozen before support. Ordinary control target is the mapped word outside annotated repetition nearest in historical confidence among current native committed plans.',
        matched_gate='Equal lexical class, same side of target, absolute distance gap <= max(8,0.5 * treated absolute distance), native commit confidence gap <= .25; preserve every mismatch. Controls drawn outside archived repeated regions. Include a bottom-quartile attention control.',
        d2=dict(support_nats=.1,control_gap_nats=.1,minimum_probability_drop_pp=1.,
            require_support_without_EOS_nats=.1,require_two_primary_with_positive=.00001,
            promotion='Only primary states that contain a qualifying matched candidate, after panel-wide gate with positive support on both primary images. K=1. All comparators use the same frozen pool including controls.'),
        supplementary='Archived mapped sentence copy pairs, earliest captured MASK target with earlier committed same ID in other copy and EOS at 127. No new native generation.')
    payload=dict(policy=policy,source_lock=plan['source_lock'],tokenizer_sha256=plan['tokenizer_sha256'],
        specials=plan['specials'],d0=d0,states=states,inventory=inventory,previous_manifest_sha256=sha(prior/'ebr_manifest.json'))
    out=HERE/'plan.json'
    contents=json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if out.exists(): assert out.read_text()==contents
    else: out.write_text(contents)
    (HERE/'seal.json').write_text(json.dumps({'plan_sha256':sha(out)})+'\n')
    print(sha(out),[(r['case'],r['forward'],r['i'],r['j'],r['normal']) for r in states],inventory)


if __name__=='__main__':
    main()
