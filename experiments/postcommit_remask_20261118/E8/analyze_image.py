"""Audit fixed-state pairs and summarize query effects and per-head attention."""
from collections import Counter,defaultdict
from statistics import median

from freeze_panel import BASE,HERE,read,save,csv_out,sha,IMAGE_DIR,TK
OUT=HERE/'image_condition'/'run'

def main():
    plan=read(HERE/'image_plan.json')
    assert sha(HERE/'image_plan.json')==read(HERE/'image_seal.json')['plan_sha256']
    complete=read(OUT/'complete.json')
    states=[]
    effects=[]
    attention=[]
    matches=[]
    info={}
    assert len(list(OUT.glob('*.json')))==len(plan['states'])+1
    for s in plan['states']:
        r=read(OUT/(s['state_id']+'.json'))
        assert sha(IMAGE_DIR/s['image'])==s['image_sha256'] and sha(IMAGE_DIR/s['donor']['image'])==s['donor']['image_sha256']
        st=dict(s,status=r['status'],run_evidence_sha256=sha(OUT/(s['state_id']+'.json')),
                validation={k:v for k,v in r.items() if k not in ('effects','attention')})
        states.append(st)
        if r['status']!='MEASURED':
            continue
        assert r['archive_slots_equal'] and r['archive_query_top1_equal']
        assert r['full0_sha256']!=r['full1_sha256']
        geom0,geom1=r['source_geometry'],r['swap_geometry']
        assert geom0['image_sha256']==s['image_sha256'] and geom1['image_sha256']==s['donor']['image_sha256']
        assert all(geom0[k]==geom1[k] for k in ('g0','size','processed_shapes','vision_start','vision_end','raw_input_ids'))
        assert len(r['effects'])==len(s['queries'])
        for e,q in zip(r['effects'],s['queries'],strict=True):
            assert e['query']==q['query'] and e['original_top1']==q['top1']
            assert 0<=e['full_vocab_js_nats']<=.693148 and 0<=e['non_eos_js_nats']<=.693148
            e.update(case=s['case'],state_id=s['state_id'],phase=s['phase'],forward=s['step'],source_image=s['image'],
                  donor_image=s['donor']['image'],resized=bool(s['donor']['resize_cover_to']),
                  mask_count=s['mask_count'],supplementary=s['supplementary'],absolute_logp_shift_nats=abs(e['logp_shift_nats']),
                  swapped_top1_text=TK.decode([e['swapped_top1']],skip_special_tokens=False),
                  entropy_shift_nats=e['entropy_swap_nats']-e['entropy_original_nats'])
            effects.append(e)
        assert len(r['attention'])==len(r['effects'])*2*5*32*3
        attention.extend(r['attention'])
        info[s['state_id']]=r
    complete_states=[s for s in states if s['status']=='MEASURED']
    assert complete['counts'].get('I1_donor',0)==len(complete_states)
    for r in (e for e in effects if e['role']=='repeat' and not e['supplementary']):
        for role in ('normal_language','visual_fact'):
            pool=[e for e in effects if e['role']==role and e['forward']==r['forward'] and not e['supplementary']]
            if not pool:
                matches.append(dict(repeat_state=r['state_id'],role=role,status='missing_same_stage'))
                continue
            q=min(pool,key=lambda e:(abs(e['mask_count']-r['mask_count']),abs(e['top1_p']-r['top1_p']),
                         abs(e['query']-r['query']),e['state_id'],e['query']))
            matches.append(dict(repeat_state=r['state_id'],repeat_query=r['query'],role=role,status='descriptive_same_stage',
                comparison_state=q['state_id'],comparison_query=q['query'],independent_image=(r['source_image']!=q['source_image']),
                confidence_gap=abs(q['top1_p']-r['top1_p']),position_gap=abs(q['query']-r['query']),
                mask_count_gap=abs(q['mask_count']-r['mask_count']),
                js_repeat=r['full_vocab_js_nats'],js_control=q['full_vocab_js_nats'],
                non_eos_js_repeat=r['non_eos_js_nats'],non_eos_js_control=q['non_eos_js_nats']))
    csv_out('e8_image_condition_states.csv',states)
    csv_out('e8_image_condition_effects.csv',effects)
    csv_out('e8_image_attention.csv',attention)
    csv_out('image_match_audit.csv',matches)
    save('image_stats.json',dict(outcomes=Counter(s['status'] for s in states),effects=effects,attention_rows=len(attention),
        matching=matches,execution=complete))
    print('B states',Counter(s['status'] for s in states),'queries',Counter(e['role'] for e in effects))

if __name__=='__main__':main()
