"""Re-audit stored branches and export within-state visual comparisons."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
from e1 import HERE, ROOT, REFS, IMAGES, EOS, MASK, sha, read, dump, spans, write_csv, content_metrics

P5 = HERE/'sources/p5v'
ARMS = ['No Repair','Extra Denoising','Random Remask','Low-confidence Remask','Repetition-aware Remask']
VIEWS = ['Real Image','Blank Image','Mismatched Image']


def validate_branch(branch, raw, nfe, budget):
    p = branch['positions']
    eos = raw.index(EOS) if EOS in raw else len(raw)
    assert len(p)==len(set(p))==branch['selected_count']<=8 and all(0<=i<eos for i in p)
    assert branch['raw_ids_before']==raw and branch['original_nfe']==nfe
    assert branch['extra_nfe']==branch['full_forward_nfe']==budget
    assert branch['total_nfe']==nfe+budget
    assert all(branch[key] is True for key in ['eos_frozen','cache_bypassed','state_restoration_passed','selection_probe_recomputed_in_branch'])
    masked=raw.copy()
    for i in p:masked[i]=MASK
    assert branch['initial_remasked_ids']==masked
    assert len(branch['trace'])==budget-2
    for f, step in enumerate(branch['trace'],2):
        assert step['forward']==f
        for edit in step['commits']:
            i=edit['position']
            assert i in p and masked[i]==edit['old']==MASK
            assert edit['new'] not in (126081,126080,126346,126347,MASK,EOS)
            masked[i]=edit['new']
        assert step['ids']==masked and step['remaining_masks']==sum(masked[i]==MASK for i in p)
    assert masked==branch['raw_ids_after'] and MASK not in masked[:eos] and masked[eos:]==raw[eos:]
    assert all(a==b for i,(a,b) in enumerate(zip(raw,masked)) if i not in p)
    assert branch['unchanged_selected_tokens']==sum(raw[i]==masked[i] for i in p)
    if not p:
        assert raw==masked and branch['all_old_token_probabilities_before']==branch['all_old_token_probabilities_after']
    for prefix in ['before','after']:
        assert content_metrics(branch[f'metrics_{prefix}']['text'])==branch[f'content_{prefix}']
    return eos


def audit():
    refs=read(REFS);remote_refs=read(P5/'p2_fixed_references.json')
    assert remote_refs==refs
    old=read(P5/'analysis.json')
    from analyze_p5v import summarize
    source=read(P5/'source_manifest.json')
    image_manifest=read(IMAGES/'source_manifest.json')
    expected_ref_sha=sha((P5/'p2_fixed_references.json').read_bytes())
    core_sha=sha((P5/'repair_core_executed.py').read_bytes())
    cases={r['case_id']:r for r in map(json.loads,(HERE/'e1_cases.jsonl').read_text().splitlines())}
    rows=[];pairs=[];repairs=[];blind=[];unblind=[];totals=Counter()
    cells=defaultdict(Counter)
    for condition,group in refs['conditions'].items():
        d=P5/'n100'/condition
        meta=read(d/'execution.json');complete=read(d/'complete.json')
        assert meta['core_sha256']==core_sha and meta['references_sha256']==expected_ref_sha
        assert meta['generation_replayed'] is False and meta['formal_counted'] is True
        assert complete['n']==100 and complete['state_eos_mask_KV_checks_passed'] is True
        assert read(d/'saved_output_integrity.json')['n']==100
        for i, ref in enumerate(group):
            p=d/'attempt1'/f'{i:03d}.json.gz';digest=sha(p.read_bytes())
            assert digest==source[str(p.relative_to(P5))]['sha256']
            with gzip.open(p,'rt',encoding='utf-8') as stream:r=json.load(stream)
            assert r['original']==ref and r['image']==ref['image'] and r['index']==i
            assert r['original_generation_reused'] and r['phase']=='n100'
            nfe=ref['original_nfe'];raw=ref['raw_ids']
            assert r['zero_extra_no_repair']==dict(raw_ids=raw,total_nfe=nfe)
            assert len(r['records'])==14 and r['actual_repair_forward_calls']==84 and r['vision_preparations']==3
            cfg=r['native_generation_kwargs']
            assert cfg['gen_length']==cfg['block_length']==128 and cfg['steps']==r['steps_total']
            branches={(a['visual_condition'],a['arm'],a['extra_nfe']):a for a in r['records']}
            assert len(branches)==14
            text=branches['Real Image','No Repair',4]['metrics_before']['text']
            before=spans(text);types={e['type'] for e in before}-{None}
            case_id=f'{condition}_{i:03d}'
            if case_id in cases:
                assert cases[case_id]['original_text']==text
            totals.update(states=1,branches=14,forwards=84,vision_preparations=3)
            for budget in [4,8]:
                allowed=[(VIEWS[0],arm,budget) for arm in ARMS]+[(v,ARMS[-1],budget) for v in VIEWS[1:]]
                assert all(k in branches for k in allowed)
                for key in allowed:
                    b=branches[key]
                    eos=validate_branch(b,raw,nfe,budget)
                    assert b['metrics_before']['text']==text
                    if key[1] not in ARMS[:2]:totals[f'remask_k_{len(b["positions"])}']+=1
                    if key[0]==VIEWS[0]:
                        after={e['type'] for e in spans(b['metrics_after']['text'])}-{None}
                        for kind in 'SWP':
                            bin=cells[condition,budget,key[1],kind]
                            bin['n']+=1
                            bin['original_positive']+=kind in types
                            bin['original_negative']+=kind not in types
                            bin['global_cleared']+=kind in types and kind not in after
                            bin['new_positive']+=kind not in types and kind in after
                real=branches[VIEWS[0],ARMS[-1],budget]
                assert Path(real['vision']['image']).name==ref['image']
                for view in VIEWS[1:]:
                    b=branches[view,ARMS[-1],budget]
                    assert real['positions']==b['positions'] and b['raw_ids_before']==real['raw_ids_before']
                    assert real['vision']['visual_tokens']==b['vision']['visual_tokens']
                    assert real['vision']['geometry']==b['vision']['geometry']
                    assert real['vision']['expanded_prompt_tokens']==b['vision']['expanded_prompt_tokens']
                    if view==VIEWS[2]:
                        assert Path(b['vision']['image']).name==refs['images'][(i+1)%100]
                    else:
                        assert 'black RGB' in b['vision']['image']
                    rr={e['type'] for e in spans(real['metrics_after']['text'])}-{None}
                    other={e['type'] for e in spans(b['metrics_after']['text'])}-{None}
                    pairs.append(dict(case_id=case_id,condition=condition,image=ref['image'],view=view,budget=budget,
                        arm=ARMS[-1],mask_k=len(real['positions']),positions=json.dumps(real['positions']),
                        fixed_original_ids_sha256=sha(json.dumps(raw).encode()),source_sha256=digest,
                        original_types=''.join(sorted(types)),real_types=''.join(sorted(rr)),control_types=''.join(sorted(other)),
                        output_ids_differ=real['raw_ids_after']!=b['raw_ids_after'],
                        real_R1=int(real['content_after']['R1']),control_R1=int(b['content_after']['R1']),
                        real_R2=int(real['content_after']['R2']),control_R2=int(b['content_after']['R2']),
                        real_R3=int(real['content_after']['R3']),control_R3=int(b['content_after']['R3']),
                        valid_completion=True,eos_position=eos if eos<128 else None,
                        geometry=json.dumps(real['vision']['geometry']),visual_tokens=real['vision']['visual_tokens'],
                        real_text=real['metrics_after']['text'],control_text=b['metrics_after']['text'],
                        status='archived_p5v_same_positions_not_E2_joint',visual_quality='not_reviewed_for_this_pair'))
            if case_id in cases:
                packet=[]
                for key in [(VIEWS[0],ARMS[0],4),*((view,ARMS[-1],4) for view in VIEWS)]:
                    packet.append((key,branches[key]['metrics_after']['text']))
                random.Random(f'20261118:{case_id}').shuffle(packet)
                blind_id=f'Q{len(blind)+1:03d}'
                blind.append(dict(case=blind_id,image=cases[case_id]['image_path'],
                    texts=[dict(label=chr(65+j),text=item[1]) for j,item in enumerate(packet)],quality_status='pending'))
                unblind.append(dict(blind_id=blind_id,case_id=case_id,source_sha256=digest,
                    labels={chr(65+j):item[0] for j,item in enumerate(packet)}))
            rows.append(r)
    assert totals['states']==old['n_original_samples']==600
    assert totals['forwards']==old['actual_repair_forward_calls']==50400
    assert totals['vision_preparations']==old['vision_preparations']==1800
    assert summarize(rows)==old['groups']
    taxa=[dict(condition=k[0],budget=k[1],arm=k[2],type=k[3],**v) for k,v in sorted(cells.items())]
    write_csv(HERE/'p5v_taxonomy_effects.csv',taxa,list(taxa[0]))
    write_csv(HERE/'e3_visual_pairs.csv',pairs,list(pairs[0]))
    dump(HERE/'quality_blind_packet.json',blind)
    dump(HERE/'quality_unblinding_key.json',unblind)
    dump(HERE/'p5v_audit.json',dict(totals,stored_analysis_equal=True,
        branch_hashes_verified=600,terminal_state_and_frozen_EOS=True,
        archived_visual_pairs=len(pairs),decoded_texts_have_full_authoritative_ids_in='sources/p5v/n100',
        repair_core_sha256=core_sha,protocol_tip='P5-V fixed full-Forward diagnostic, no recovered native KV',
        e3_new_joint_pairs=0,repeat_rate_not_quality=True,missing_logged_fields=['native_final_KV','per_branch_peak_GPU_MiB','per_branch_latency_seconds'],
        archived_original_reference_exact=True,image_files_later_snapshots_verified=len(image_manifest)-1))
    print(dict(totals,stored_visual_pairs=len(pairs),groups=len(old['groups'])))

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT/'experiments/p5v'))
    audit()
