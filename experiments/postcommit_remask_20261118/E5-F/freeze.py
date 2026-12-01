"""Seal pre-commit states and F2 reference trajectories from E5-E."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(BASE))
import e1

MASK,EOS=e1.MASK,e1.EOS


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    source=BASE/'E5-E'
    old=read(source/'e5e_manifest.json')
    for f,h in old['deliverable_sha256'].items():
        assert sha(source/f)==h
    gates=read(source/'e5e_state_validation.json')['states']
    plan=read(source/'plan.json')
    assert sha(source/'plan.json')==old['plan_sha256'] and old['e5d2_status']=='NOT_RUN_preserved'
    assert sha(BASE/'E5-D/e5d_repair_gate.json')==old['e5d2_gate_sha256']
    assert old['outcome_counts']==dict(offline_k1=9,after_forward_k1=2,high_support_arms=3,high_support_eliminated=0,effective_repairs=0)
    frozen=[]
    for s in plan['states']:
        case=s['case']
        if case=='Vanilla_S32_022':
            expected=(24,84,[51,84,87,88],85)
        else:
            assert case=='Vanilla_S32_007'
            expected=(17,36,[36,41,99,100],37)
        t,i,commits,j=expected
        assert (s['forward'],s['i'],s['archived_step']['positions'])==(t,i,commits)
        assert s['before'][i]==MASK and s['before'][j] not in plan['specials']
        assert s['before'].count(MASK)==4*(33-t)
        assert s['before'][127]==EOS and s['before'].index(EOS)==127
        assert canonical_sha(s['before'])==s['before_sha256'] and canonical_sha(s['after'])==s['after_sha256']
        assert sha(ROOT/s['source_trace_path'])==s['source_trace_sha256']
        trace=read(ROOT/s['source_trace_path'])['trace']
        assert trace[t-1:]==s['trace']
        g=gates[case]
        assert g['validation']['passed'] and g['status']['stage']=='complete'
        assert g['validation']['before_sha256']==s['before_sha256'] and g['validation']['after_sha256']==s['after_sha256']
        assert g['validation']['prompt_input_ids_match_archive'] and g['validation']['image_sha256']==s['image_sha256']
        assert g['validation']['nfe']==33-t
        p=source/g['path']/'run'/f'offline_{j}.json'
        assert sha(p)==g['hashes'][f'run/offline_{j}.json']
        row=read(p)
        initial=s['before'].copy()
        initial[j]=MASK
        assert row['j']==j and row['timing']=='before' and row['initial_ids']==initial
        assert row['total_generation_nfe']==32 and row['quota']==[5]+[4]*(32-t) and row['valid']
        assert canonical_sha(row['trace'][0]['before'])==canonical_sha(initial)
        data={k:v for k,v in s.items() if k!='reuse'}
        data.update(prefix_trace=trace[:t-1],context_j=j,e5e_validation=g['validation'],
                    e5e_context_t2m=dict(source=str(p.relative_to(BASE)),sha256=sha(p),branch=row),
                    e5e_validation_sha=sha(source/g['path']/'run/validation.json'))
        frozen.append(data)
    policy=dict(seed=0,temperature=0.,steps=32,block=128,length=128,
        trigger='Live same-state native Forward only. Before writing any state run D2 by comparing the current committed text with a prospective copy filled at the actual native quota. Use the given fixed i only if included in native plan and a new Partial_R3 event.',
        replacement='One-frame veto. Keep all unaffected native positions. Select the highest native confidence among other masked pre-EOS positions with nonspecial non-MASK native Top-1, breaking ties by lower index. Do not touch any committed token.',
        matched='Only planned masked positions absent from every new D2 event. Select smallest absolute difference in live native confidence to i, then smallest absolute position distance, then lower index.',
        target_t2m='Write the complete native plan, then set just i back to MASK. Use E5-E pre-EOS protection and the model native transfer allocator across remaining steps.',
        hold='Start exactly as E5-E Context T2M. Exclude j from the first post-T2M commit while it is present as MASK in that Forward and remains MASK at its end. Clear the exclusion for the second Forward, use the same quotas and EOS rules as Context T2M.',
        risk_detector_special_ids=plan['specials'],
        frozen_e5e_policy=plan['policy'])
    payload=dict(states=frozen,policy=policy,tokenizer_sha256=plan['tokenizer_sha256'],
                 source_lock=plan['source_lock'],e5e_manifest_sha256=sha(source/'e5e_manifest.json'),
                 e5d2_sha256=old['e5d2_gate_sha256'],e5d2_status='NOT_RUN')
    p=HERE/'plan.json'
    raw=json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if p.exists():
        assert p.read_text()==raw
    else:
        p.write_text(raw)
    (HERE/'seal.json').write_text(json.dumps(dict(plan_sha256=sha(p)))+'\n')
    print(sha(p),[(s['case'],s['gpu'],s['forward'],s['context_j']) for s in frozen])


if __name__=='__main__':main()
