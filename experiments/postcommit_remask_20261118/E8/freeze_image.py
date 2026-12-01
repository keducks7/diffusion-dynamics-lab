"""Select fixed observational B state and geometry-matched real-image donors."""
import random
import re
import struct
from collections import defaultdict
from pathlib import Path
from freeze_panel import BASE,HERE,IMAGE_DIR,ROOT,read,save,csv_out,sha,MASK,TK,e1
from native import PLAN,SPECIAL,detect,event_info,matching_anchor,predictions,signature,validate_trace

def dimensions(p):
    b=p.read_bytes()
    assert b[:2]==b'\xff\xd8'
    cursor=2
    while cursor<len(b):
        assert b[cursor]==255
        kind=b[cursor+1]
        length=int.from_bytes(b[cursor+2:cursor+4],'big')
        if kind in (192,193,194,195,197,198,199,201,202,203,205,206,207):
            h,w=struct.unpack_from('>HH',b,cursor+5)
            return [w,h]
        cursor+=length+2
    raise ValueError(p)

def main():
    panel=read(HERE/'panel.json')
    bench=read(BASE/'E5-A/input.json')['states']
    history=read(BASE/'E5-F/plan.json')
    target={x['case']:x for x in history['states']}
    archive={}
    refs=read(e1.REFS)['conditions']['Vanilla_S32']
    for i in range(100):
        p=e1.P2/'Vanilla_S32/traces'/f'{i:03}.json'
        raw=read(p)
        row=refs[i]
        img=row['image']
        archive[img]=dict(image=img,image_sha256=sha(IMAGE_DIR/img),g0=raw['trace'][0]['g0'],size=dimensions(IMAGE_DIR/img))
    pending=[]
    # Repeat queries and same-state controls are selected from the archived
    # current candidates after reading the source images. No image-shift results exist yet.
    definitions={
      'Vanilla_S32_007': [
        (15,'before_partial',[(37,'repeat','side in the emerging duplicate'),(34,'normal_language','on')]),
        (17,'d2_partial',[(36,'repeat','left in the emerging duplicate'),(48,'normal_language','the')]),
        (32,'before_full',[(33,'repeat','located in the target copy'),(91,'ambiguity_control','located in a different clause. Same word and phase, referent unverified')])],
      'Vanilla_S32_022':[
        (20,'before_partial',[(91,'repeat','tower in the emerging duplicate'),(94,'normal_language','are'),(77,'visual_fact','tower, the depicted main object')]),
        (24,'d2_partial',[(84,'repeat','adding in the emerging duplicate'),(81,'normal_language','the'),(51,'visual_fact','minute hand on the visible clock')]),
        (27,'before_full',[(78,'repeat','see in the target copy'),(55,'normal_language','the'),(74,'visual_fact','tower, the depicted main object')])],
      'Vanilla_S32_051':[
        (20,'same_F_independent_normal',[(82,'normal_language','of'),(84,'visual_fact','countryside behind the train')]),
        (24,'same_F_independent_normal',[(78,'normal_language','to'),(49,'visual_fact','train')])],
      'Vanilla_S32_011':[
        (15,'same_F_independent_normal',[(99,'normal_language','of'),(101,'visual_fact','tennis court')]),
        (17,'same_F_independent_normal',[(36,'normal_language','in'),(31,'visual_fact','tennis scene')]),
        (27,'same_F_independent_normal',[(63,'normal_language','of')]),
        (32,'same_F_independent_normal',[(70,'normal_language','in')])],
      'Vanilla_S32_052':[
        (32,'same_F_independent_normal',[(87,'visual_fact','ocean wave setting')])],
    }
    for case,items in definitions.items():
        spec=PLAN['catalog'][case]
        f=ROOT/spec['archive_trace_path']
        trace,_=validate_trace(read(f),spec)
        forecasts=predictions(spec,trace)
        for step,phase,items in items:
            x=trace[step-1]
            fc=forecasts[step]
            rows=[]
            for q,kind,reason in items:
                assert x['before'][q]==MASK and fc['predicted_ids'][q] not in SPECIAL,(case,step,q)
                rows.append(dict(query=q,absolute_query=x['g0']+q,role=kind,selection_reason=reason,
                    top1=fc['predicted_ids'][q],top1_text=TK.decode([fc['predicted_ids'][q]],skip_special_tokens=False),
                    top1_p=fc['confidence'][q]))
            state=target.get(case)
            views=state['target'] if state else None
            pending.append((case,step,phase,x,rows,views,False))
    from native import final_target
    for case in ('Vanilla_S128_070','Vanilla_S128_094'):
        spec=PLAN['catalog'][case]
        raw=read(ROOT/spec['archive_trace_path'])
        trace,final=validate_trace(raw,spec)
        a=final_target(final,raw,case,{})
        hits=[]
        for f in trace:
            pre={signature(e) for e in detect(TK,f['before'],SPECIAL)[0]}
            for e in detect(TK,f['after'],SPECIAL)[0]:
                if e['kind'] not in ('Partial_R3','Sentence_R3') or not matching_anchor(e,a) or signature(e) in pre:
                    continue
                pp=[p for p in f['positions'] if p in e['first']+e['second']]
                if pp and not any(q['kind']==e['kind'] for q,_ in hits):
                    hits.append((e,f))
        for e,x in hits:
            q=next(p for p in x['positions'] if p in e['first']+e['second'])
            kid=x['positions'].index(q)
            ident=x['proposed'][kid]
            pending.append((case,x['forward'],'supplementary_'+e['kind'],x,
                [dict(query=q,absolute_query=x['g0']+q,role='repeat',selection_reason='first newly committed position in earliest archived event of this kind',
                      top1=ident,top1_text=TK.decode([ident],skip_special_tokens=False),top1_p=x['confidence'][kid])],a,True))
    donors={}
    rng=random.Random(20261128)
    for case in sorted({x[0] for x in pending}):
        entry=archive[PLAN['catalog'][case]['image']]
        choices=[r for r in archive.values() if r['image']!=entry['image']]
        rng.shuffle(choices)
        def penalty(r):
            a,b=r['size'],entry['size']
            # Prefer identical raster dimensions. Ties were shuffled before any runs.
            return (r['g0']!=entry['g0'],a!=b,abs(a[0]/a[1]-b[0]/b[1]),abs(a[0]-b[0])+abs(a[1]-b[1]))
        donor=min(choices,key=penalty)
        donors[case]=dict(donor,resize_cover_to=entry['size'] if donor['size']!=entry['size'] else None)
    rows=[]
    for case,step,phase,x,qs,views,supp in pending:
        entry=archive[PLAN['catalog'][case]['image']]
        copy_a=views['first_legal_positions'] if views else []
        copy_b=views['later_legal_positions'] if views else []
        for q in qs:
            p=q['query']
            q['other_committed_copy']=sorted(j for j in (copy_b if p in copy_a else copy_a if p in copy_b else [])
                                               if x['before'][j] not in SPECIAL)
            q['local_committed_nonrepeat']=sorted(j for j in range(max(0,p-8),min(127,p+9))
                            if j!=p and j not in copy_a+copy_b and x['before'][j] not in SPECIAL)
        rows.append(dict(case=case,step=step,state_id=f'{case}_F{step}',phase=phase,supplementary=supp,
            image=entry['image'],image_sha256=entry['image_sha256'],image_size=entry['size'],
            donor=donors[case],g0=x['g0'],prompt=panel['prompt'],conv_template='llava_llada',before=x['before'],
            state_sha256=__import__('hashlib').sha256(__import__('json').dumps(x['before'],separators=(',',':')).encode()).hexdigest(),
            mask_count=x['before'].count(MASK),archive_positions=x['positions'],archive_ids=x['proposed'],
            archive_confidence=x['confidence'],source_trajectory_sha256=PLAN['catalog'][case]['trace_sha256'],queries=qs,
            archived_vision=bench.get(case,{}).get('source_vision')))
    plan=dict(states=rows,seed=0,environment=panel['environment'],source_lock=panel['source_lock'],
              tokenizer_sha256=panel['tokenizer_sha256'],layers=[0,8,16,24,31],selection_seed=20261128,
              conditional_geometry_rule='Prefer equal archive g0, equal raster dimensions, nearest aspect ratio then size, fixed random tie-break. When original raster differs, cover-resize the real donor without aspect distortion and center-crop to original raster before native multimodal prefill. Report this separately. Require equal length, input IDs, visual span and processed tensor shapes before a language Forward.',
              selection_boundary='Fixed coordinate cases from E6/E7 and native current candidates. No swapped or new-length result used. B128/S128 supplements separate and only archived committed positions observed.')
    save('image_plan.json',plan)
    save('image_seal.json',dict(plan_sha256=sha(HERE/'image_plan.json')))
    csv_out('e8_image_condition_states.csv',rows)
    print([(r['state_id'],r['g0'],r['image_size'],r['donor']['size'],r['donor']['image'],len(r['queries'])) for r in rows])

if __name__=='__main__':main()
