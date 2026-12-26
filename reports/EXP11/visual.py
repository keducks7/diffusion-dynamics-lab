"""Compare identical post-remask text states across independent visual prefill conditions."""
import argparse
import tempfile
from pathlib import Path
from time import perf_counter

from reconstruct import (ROOT,HERE,Admission,setup,measurement,continue_from,
                         runtime_e8,BEngine,read,validate_path,append,save,sha,torch)
from observe import js_log
from PIL import Image

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False)
    config=read(HERE/'experiment_config.json')
    plan=read(args.selection)
    assert plan['config_sha256']==sha(HERE/'experiment_config.json')
    assert plan['real_output_sha256']==sha(Path(plan['real_output']))
    run=ROOT/'run100'
    manifest=read(run/'manifest.json')
    images={r['image_id']:r for r in manifest['panel']}
    cases={r['image_id']:r for r in config['cases']}
    assert 1<=len(plan['cases'])<=2
    options=type('Options',(),{'images':ROOT/'images','weight_receipt':ROOT/'profile/weight_verification.json'})()
    with (args.out/'run_log.txt').open('x') as log, (args.out/'results.jsonl').open('x') as stream, Admission(ROOT/'gpu_locks',log):
        tok,model,proc=setup(options,run,manifest)
        for chosen in plan['cases']:
            case=cases[chosen['image_id']]
            arm=next(r for r in case['arms'] if r['arm']==chosen['arm'])
            assert arm['arm'] in ('B','C','D') and arm['status']=='READY'
            path=Path(case['native_path'])
            assert sha(path)==case['native_sha256']
            native=validate_path(read(path))
            state=native['trace'][case['frame_index']]['before']
            target=chosen['diagnostic_target']
            target_ids=tok.encode(target,add_special_tokens=False)
            phrase_positions=arm['positions'][:len(target_ids)]
            # Evaluate only if the declared phrase fits and each slot is remasked and eligible at the first Forward.
            available=[p for p in arm['positions'] if p in arm['remasked'] or state[p]==126336]
            phrase_ok=len(phrase_positions)==len(target_ids) and all(p in available and case['block_start']<=p<case['block_end'] for p in phrase_positions)
            if not phrase_ok:
                phrase_positions=[p for p in available if case['block_start']<=p<case['block_end']][:8]
                candidate_ids=[native['ids'][p] for p in phrase_positions]
            else:
                candidate_ids=target_ids
            assert phrase_positions
            original=case['image_row']
            geometry=native['geometry']
            condition_specs=[('Real',None),('Blank',None)]
            donor=images.get(chosen.get('donor'))
            if donor:
                with Image.open(ROOT/'images'/donor['image']) as image:
                    assert list(image.size)==geometry['size']
                condition_specs.append(('Mismatched',donor))
            else:
                append(stream,dict(image_id=case['image_id'],arm=arm['arm'],condition='Mismatched',
                                   status='NOT_RUN_NO_SUITABLE_DONOR',nfe=0,new_prefills=0))
                stream.flush()
            ref_distribution=None
            for condition,other in condition_specs:
                torch.cuda.reset_peak_memory_stats()
                tic=perf_counter()
                with torch.inference_mode(),tempfile.TemporaryDirectory(dir=args.out) as td:
                    if condition=='Blank':
                        blank=Path(td)/'blank.png'
                        Image.new('RGB',tuple(geometry['size']),(0,0,0)).save(blank)
                        parent=runtime_e8.IMAGES;runtime_e8.IMAGES=blank.parent
                        try:
                            embeds,geo=runtime_e8.prefill(model,tok,proc,original,image_name=blank.name,image_sha=sha(blank))
                        finally:
                            runtime_e8.IMAGES=parent
                    elif other:
                        embeds,geo=runtime_e8.prefill(model,tok,proc,original,image_name=other['image'],image_sha=other['image_sha256'])
                    else:
                        embeds,geo=runtime_e8.prefill(model,tok,proc,original)
                        assert geo['prompt_embedding_sha256']==geometry['prompt_embedding_sha256']
                    torch.cuda.synchronize()
                prefill_s=perf_counter()-tic
                for k in ('size','processed_shapes','g0','vision_start','vision_end','raw_input_ids','full_prompt'):
                    assert geo[k]==geometry[k],(condition,k)
                out,probe=continue_from(BEngine(model,embeds),native,case,arm,tok,case['original_nfe']-case['frame_index'],(phrase_positions,candidate_ids))
                lp=probe.pop('distribution')
                if ref_distribution is None:
                    ref_distribution=lp
                    assert out['raw_ids']==chosen['real_raw_ids'],'Real repeat differs from EXP11-A'
                probe['js_vs_real']=js_log(lp,ref_distribution).clamp_min(0).tolist()
                out.update(condition=condition,new_prefills=1,prefill_s=prefill_s,probe=probe,
                           target_probe='UNFORCED_POSITIONWISE_SUBWORD_PROBE' if phrase_ok else 'OLD_NATIVE_IDS_TARGET_PHRASE_NOT_MAPPABLE',
                           diagnostic_target=target,donor=other['image_id'] if other else None,
                           card=measurement()['uuid'])
                append(stream,out);stream.flush()
                del embeds
    save(args.out/'complete.json',dict(selection_sha256=sha(args.selection),cases=len(plan['cases'])))

if __name__=='__main__':
    main()
