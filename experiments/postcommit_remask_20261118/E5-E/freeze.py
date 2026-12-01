"""Freeze E5-E candidate and reuse policy before any continuations are generated."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
import e1

MASK, EOS=e1.MASK,e1.EOS


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def replay_history(trace,final):
    old=[MASK]*128
    committed={}
    for n,frame in enumerate(trace,1):
        assert frame['forward']==n and frame['before']==old and len(frame['positions'])==4
        now=old.copy()
        for p,y in zip(frame['positions'],frame['proposed'],strict=True):
            assert now[p]==MASK and p not in committed
            now[p]=y
            committed[p]=n
        assert now==frame['after']
        old=now
    assert len(trace)==32 and old==final
    return committed


def word_boundary(text,align,p):
    a,b=align['layout_offsets'][p]
    overlaps=[m.span() for m in re.finditer(e1.WORD,text) if a<m.end() and b>m.start()]
    contained=bool(overlaps) and all(a<=u and v<=b for u,v in overlaps)
    return dict(span=[a,b],word_spans=overlaps,complete_word=contained,
                status='complete_word' if contained else ('partial_word' if overlaps else 'non_word'),
                text=text[a:b])


def audit_old(state,allowed):
    """Inspect native/repair branches in E2, E3 and E4 for exact scope and positions."""
    scans=[]
    after={}
    before={}
    for exp in ('e2a','e2b','e3','E4-0','E4-1_E4-2/e41'):
        root=BASE/exp
        manifests=[root/'remote_hashes.json',root/'remote_artifacts_sha256.json']
        hashes=next((read(p) for p in manifests if p.exists()),{})
        for f in sorted((root/'run').rglob('*.json')):
            if state['case'] not in f.name:continue
            row=read(f)
            pos=row.get('positions')
            if not isinstance(pos,list) or len(pos)!=1 or pos[0] not in allowed:continue
            j=pos[0]
            init=row.get('initial_ids_before_remask')
            if init is None:
                init=row.get('raw_ids_before')
            timing=None
            for kind in ('before','after'):
                if init==state[kind]:timing=kind
            reason='different_state_or_starting_snapshot'
            expected=33-state['forward']-int(timing=='after')
            if timing:
                proposed=state[timing].copy()
                proposed[j]=MASK
                h=sha(f)
                original=row.get('initial_ids_after_remask')
                trace=row.get('trace',[])
                quota=row.get('quota',[])
                final=row.get('raw_ids_after')
                valid_hash=hashes.get(str(f.relative_to(root)))==h
                if (exp in ('e3','E4-0') and valid_hash and row.get('valid_completion') is True and
                    row.get('extra_forward')==0 and row.get('actual_total_trajectory_forward')==32 and
                    row.get('actual_remaining_forward')==expected and trace and trace[0]['before']==proposed and
                    original==proposed and quota==[5]+[4]*(expected-1) and len(trace)==expected and
                    trace[0]['forward']==state['forward']+int(timing=='after') and
                    row['eos_position']==127 and isinstance(final,list) and MASK not in final and final.index(EOS)==127):
                    reason='exact_protocol_reuse'
                    target=before if timing=='before' else after
                    record=dict(path=str(f.relative_to(BASE)),sha256=h,result=row)
                    if str(j) in target:
                        assert target[str(j)]['result']['raw_ids_after']==final
                    else:
                        target[str(j)]=record
                else:
                    reason='different_quota_eos_policy_or_unverified_source'
            scans.append(dict(path=str(f.relative_to(BASE)),j=j,timing=timing,reason=reason))
    return dict(before=before,after=after,scans=scans)


def main():
    d=BASE/'E5-D'
    manifest=read(d/'e5d_manifest.json')
    for name,h in manifest['local_output_sha256'].items():
        assert sha(d/name)==h
    dplan=read(d/'plan.json')
    dgate=read(d/'e5d_repair_gate.json')
    assert dgate['status']=='NOT_RUN'
    ds=d/'evidence/run/D1_support.json'
    assert sha(ds)==dgate['d1_sha256']
    support=read(ds)['rows']
    tok=e1.Tokenizer.from_file(str(e1.TOKENIZER))
    old=read(BASE/'E5-A/input.json')
    r3=read(BASE/'e3/e3_native_replay.json')['rows']
    thresholds=dplan['policy']['d2']
    states=[]
    for case,forward,i,anchor,at,roles in (
        ('Vanilla_S32_022',24,84,118,5,[(85,'high_support'),(83,'second_high_support'),(86,'near_low_control'),(89,'low_support_control'),(118,'cross_copy')]),
        ('Vanilla_S32_007',17,36,14,7,[(37,'high_support'),(35,'equal_distance_low_control'),(14,'cross_copy_negative')]),
    ):
        saved=old['states'][case]
        source=ROOT/saved['source_trace_path']
        assert sha(source)==saved['trace_sha256']
        trace=read(source)['trace']
        assert trace==saved['trace']
        commits=replay_history(trace,saved['raw_ids'])
        assert r3[case+'_T1']['passed']
        f=trace[forward-1]
        before=f['before']
        assert before[i]==MASK and i in f['positions'] and commits[i]==forward
        assert before[anchor]!=MASK and commits[anchor]==at
        source_state=next(x for x in dplan['states'] if x['case']==case)
        assert source_state['before']==before and source_state['i']==i
        assert sha(BASE/'sources/images/images'/saved['image'])==saved['image_sha256']
        rows=[r for r in support if r['case']==case and r['condition']=='repeat']
        assert len(rows)==12
        if case.endswith('007'):
            ordinary=[r for r in rows if r['selection_category']=='C4_matched_control']
            match=min(ordinary,key=lambda r:(abs(r['absolute_distance']-1),r['j']))
            roles.append((match['j'],'ordinary_control'))
        indexed={r['j']:r for r in rows}
        alignment=e1.align(tok,saved['original_text'],saved['effective_ids'],True)
        assert alignment['roundtrip_exact']
        annotated=e1.spans(saved['original_text'])
        e1.map_events(annotated,alignment)
        is_target=[e for e in annotated if e['type']=='S' and e['words']==saved['target_signature'] and
                   any(i in t and anchor in b for t,b in
                       [(e['first_legal_positions'],e['later_legal_positions']),
                        (e['later_legal_positions'],e['first_legal_positions'])])]
        assert len(is_target)==1
        selected=[]
        for j,role in roles:
            row=indexed[j]
            assert j in alignment['legal_positions'] and before[j]==row['token_id'] and row['commit_forward']==commits[j]<forward
            nearby=[p for p in range(max(0,j-4),min(127,j+5)) if p!=j]
            definition=word_boundary(saved['original_text'],alignment,j)
            selected.append(dict(role=role,j=j,token_id=row['token_id'],token_text=row['token_text'],
                  token_type=row['token_type'],absolute_pos=f['g0']+j,rel_distance=j-i,commit_forward=commits[j],
                  history_probability=row['commit_confidence'],attention=row['deep_attention'],attention_by_layer=row['attention_by_layer'],
                  support=row['support_logprob'],support_pp=row['delta_p_repeat_pp'],p_repeat_before=row['p_repeat_before'],
                  p_repeat_after=row['p_repeat_after'],local_mask_num=sum(before[p]==MASK for p in nearby),
                  local_mask_den=len(nearby),local_mask_ratio=sum(before[p]==MASK for p in nearby)/len(nearby),
                  word_boundary=definition,archived_control=row['matched_control'],archived_match_error=row['matched_error']))
        data=dict(case=case,gpu=0 if case.endswith('022') else 1,image=saved['image'],
           image_sha256=saved['image_sha256'],g0=f['g0'],prompt=saved['prompt'],
           conv_template=saved['conv_template'],source_vision=saved['source_vision'],forward=forward,i=i,
           before=before,after=f['after'],before_sha256=canonical_sha(before),after_sha256=canonical_sha(f['after']),
           archived_step={k:f[k] for k in ('positions','proposed','confidence')},trace=trace[forward-1:],
           original_text=saved['original_text'],original_ids=saved['raw_ids'],events=annotated,target=is_target[0],
           candidates=selected,prior_probe_count=len(rows),source_trace_path=saved['source_trace_path'],
           source_trace_sha256=saved['trace_sha256'])
        data['reuse']=audit_old(data,{j for j,_ in roles})
        states.append(data)
    policy=dict(k=1,total_steps=32,sequence_length=128,block_length=128,seed=0,temperature=0.,
        local_mask_window='within +/-4 generated positions, excluding j and EOS',
        offline='Freeze D1 observed j; historical Support is external and shares no continuation calls.',
        online='From live native D2 planned new events containing i, find participant positions in the other copy that were already committed before execution. Among frozen eligible j use closest to i then smallest j. No Support or final labels in ranking. Run at most one post-Forward K1 branch per image with Native post trajectory reused from live replay.',
        eos='Keep the original committed EOS at 127. Native uses only native special filters. All K1 branches use the already validated E3/E4 pre-EOS mask-only special-token exclusion.',
        budget='Use native get_num_transfer_tokens for remaining masks/steps: first step 5, every later step 4 for K1. Native 4 throughout. Never re-run the current Forward in the after-forward online arm.',
        e5d2_unchanged=True)
    plan=dict(states=states,policy=policy,specials=dplan['specials'],source_lock=dplan['source_lock'],
           tokenizer_sha256=dplan['tokenizer_sha256'],e5d_status=dgate['status'],e5d_gate_sha256=sha(d/'e5d_repair_gate.json'),
           e5d_support_sha256=sha(ds),e5d_gate_policy=thresholds)
    out=HERE/'plan.json'
    raw=json.dumps(plan,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if out.exists(): assert out.read_text()==raw
    else: out.write_text(raw)
    (HERE/'seal.json').write_text(json.dumps({'plan_sha256':sha(out)})+'\n')
    for x in states:
        print(x['case'],x['before'].count(MASK),x['after'].count(MASK),[q['j'] for q in x['candidates']],
            [(k,list(x['reuse'][k])) for k in ('before','after')])
    print(sha(out))


if __name__=='__main__':
    main()
