"""User-authorized continuation after the fixed validation protocol, never bypass it."""
import json,os,subprocess,time,fcntl
from pathlib import Path
P=Path('/root/lkd/dLLM-dVLM-Phenomena');R=P/'outputs/p3/mini21_compat_diagnostic'
def audit():
    expected={json.loads(l)['id'] for l in (P/'outputs/p3/validation20.jsonl').read_text().splitlines() if l.strip()}
    labels={f'{mode}_t{t}'+suffix for t in ['0.7','0.95'] for mode,suffix in [('on','_p0'),('on','_p4'),('on','_p8'),('on','_p16'),('off',''),('off','_p0')]}
    total=0
    for label in sorted(labels):
        rows=[json.loads(l) for l in (R/'validation20'/(label+'.jsonl')).read_text().splitlines() if l.strip()]
        assert len(rows)==20 and {x['id'] for x in rows}==expected,label
        for x in rows:
            assert x['ids_equal'] and x['nfe']==x['reference_nfe'] and x['trace']
            m=x['metrics'];text=m['text']
            assert text.strip() and '\ufffd' not in text and not any(ord(c)<32 and c not in '\n\r\t' for c in text)
            assert m['termination']['unresolved_masks']==0
            if label.startswith('off'):assert not any(s['edits'] for s in x['trace'])
        total+=len(rows)
    gate=json.loads((R/'io_gate.json').read_text());assert len(gate['samples'])==6 and all(x['passed'] for x in gate['samples'])
    assert any(m['dtype']=='torch.bool' and m['has_disallowed'] for m in gate['attention_masks'])
    return dict(samples=total,conditions=len(labels),structural_and_observer_checks='passed',interpretation='Repetition preserved; syntax/semantic mistakes not filtered. No guarantee of benchmark correctness.')
def main():
    singleton=(P/'outputs/p3/mini21_continuation.lock').open('a');fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (R/'validation20.passed.json').exists():
        if (R/'blocked.json').exists():raise RuntimeError('Validation blocked; formal forbidden')
        if not Path('/proc/1613193').exists():raise RuntimeError('Validation stopped before completion')
        print('WAIT full fixed validation',flush=True);time.sleep(30)
    result=audit();result.update(time=time.time(),authorization='用户：如果已经足够就可以直接开始后续的验证实验',variant='checkpoint RoPE restoration + boolean SDPA; separate from original baseline',formal_protocol='164 fixed inputs per12 conditions; L128 B32 seed0; validation never counted as formal',semantic_review_scope='Six fixed IO outputs and representative cross-task validation outputs reviewed for relevance; no code pass-rate or human quality claim')
    (R/'formal_release.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('FORMAL_RELEASE',result,flush=True)
    rc=subprocess.call([str(P/'.envs/p3_mini21/bin/python'),'-u',str(P/'experiments/p2p3/p3.py'),'--gpu','0','--model','mini21','--compat-diagnostic','--continue-compat-formal'])
    if rc:raise RuntimeError(f'Formal run failed with code{rc}')
    assert (R/'formal164.passed.json').exists()
    with Path('/root/lkd/cota-22938/logs/baseline_v2_gpu0.log').open('a') as log:
        subprocess.Popen(['/root/lkd/cota-22938/env/bin/python','-u','/root/lkd/cota-22938/baseline_queue_v2.py','--gpu','0'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    print('FORMAL complete; baseline GPU0 resumed',flush=True)
if __name__=='__main__':main()
