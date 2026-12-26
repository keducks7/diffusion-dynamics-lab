"""Same-protocol visible-context QA, with no Oracle question or answer."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import argparse,sys
ROOT=Path.cwd()
W=ROOT/'VEGR-v2'
sys.path.insert(0,str(ROOT/'EXP14-P'))
from worker import Admission,append,decode,prefill,read,save,setup,sha,torch
sys.path.insert(0,str(ROOT/'EXP12'))
from engine import verify

def prompt(c):
    text=' '.join(v['text'] for v in c['visible'])
    refs=set(c['reference_positions'])
    related=[v['text'] for v in c['visible'] if refs.intersection(v['pos'])]
    focus=related[0] if related else c['visible'][0]['text']
    return ('Look at the image. What is one visible attribute, action, or spatial relation of an entity '
            'in the focus observation that the already committed description does not mention? '
            'Give one short factual sentence naming the entity explicitly. '
            'Do not guess ingredients, intentions, or hidden details. If uncertain, answer Unknown.\n'
            f'Focus observation: {focus}\nAlready committed description: {text}')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    source=W/'freeze.json'; cases=read(source)['cases']
    for c in cases:verify(c)
    if a.preflight:
        print('PREFLIGHT',len(cases));return
    out=W/'qa_attempt1';out.mkdir()
    directory=ROOT/'run100'; opts=SimpleNamespace(images=ROOT/'images',weight_receipt=ROOT/'profile/weight_verification.json')
    with (out/'admission.jsonl').open('x') as log,(out/'results.jsonl').open('x') as f,Admission(ROOT/'gpu_locks',log),torch.inference_mode():
        tok,m,proc=setup(opts,directory,read(directory/'manifest.json'))
        for c in cases:
            start=perf_counter(); q=prompt(c)
            emb,meta=prefill(m,tok,proc,dict(c['image_row'],prompt=q))
            torch.cuda.synchronize(); ps=perf_counter()-start
            result=decode(m,tok,emb,dict(ids=[]),'QA',26026)
            append(f,dict(result,image_id=c['image_id'],prompt=q,prefill_s=ps,prefill_sha=meta['prompt_embedding_sha256']))
            f.flush()
            del emb
    save(out/'complete.json',dict(images=len(cases),freeze_sha=sha(source)))
if __name__=='__main__':main()
