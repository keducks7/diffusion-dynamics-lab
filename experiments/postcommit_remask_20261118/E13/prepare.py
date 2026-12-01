"""Freeze E13 observations, controls, and PCR definitions from archived evidence."""
from collections import Counter
from csv import DictWriter
from pathlib import Path
import hashlib,json,math,sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E12'))
from read_traces import TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read,dec,observed,load_traces
from PIL import Image
IMAGES=BASE/'sources/images/images'
SOURCES={'E8':'e8_manifest.json','E9-R':'e9r_manifest.json','E10':'e10_manifest.json',
         'E11':'e11_manifest.json','E12':'e12_manifest.json'}


def write(name,x,frozen=False):
    p=HERE/name
    data=json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if frozen and p.exists(): assert p.read_text()==data
    else: p.write_text(data)


def csv_out(name,rows,default=('status',)):
    keys=list(dict.fromkeys(k for r in rows for k in r)) or list(default)
    with (HERE/name).open('w',newline='') as sink:
        w=DictWriter(sink,keys);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def pcr():
    _,_,traces=load_traces()
    detail=[];summaries=[]
    for a in traces:
        fs=a['frames']; obs=[observed(f) for f in fs]
        start=len(detail)
        for j in a['scope']:
            old=a['source_state'][j]
            final=a['arm']['final_ids'][j]
            fi=next((i for i,o in enumerate(obs) if j in o and o[j]['top1']!=old),None)
            cohort=[('first_remask_frame',0 if j in obs[0] and obs[0][j]['top1']!=old else None),
                    ('first_change_any_frame',fi)]
            for key,i in cohort:
                if i is None:continue
                v=obs[i][j]['top1']
                new_n=obs[i+1][j]['top1'] if i+1<len(obs) and j in obs[i+1] else None
                detail.append(dict(trace=a['label'],scope=key,case=a['case'],position=j,
                    first_new_forward=fs[i]['forward'],old_id=old,first_new_id=v,next_top1=new_n,final_id=final,
                    pcr_next_nonold=new_n!=old if new_n is not None else None,
                    pcr_final_nonold=final!=old,exact_persistence=final==v,
                    next_prediction_missing_due_to_commit=fs[i]['after'][j]!=MASK))
        for name in ('first_remask_frame','first_change_any_frame'):
            rows=[r for r in detail[start:] if r['scope']==name]
            nx=[r for r in rows if r['pcr_next_nonold'] is not None]
            z=dict(trace=a['label'],scope=name,case=a['case'],eligible_new=len(rows),
                   next_commit_censored=sum(r['next_prediction_missing_due_to_commit'] for r in rows))
            for k,t,metric in [('pcr_next',nx,'pcr_next_nonold'),('pcr_final',rows,'pcr_final_nonold'),
                               ('exact',rows,'exact_persistence')]:
                n=sum(r[metric] for r in t);d=len(t)
                z.update({k:n/d if d else None,k+'_numerator':n,k+'_denominator':d})
            summaries.append(z)
    csv_out('e12_pcr_definitions.csv',summaries)
    csv_out('e12_pcr_per_position.csv',detail)
    return summaries


def size(image):
    with Image.open(IMAGES/image) as f:return list(f.size)


def early_audit(p):
    rows=[]
    for s in p['states']:
        for e in s['early']:
            f=s['trace'][e['f']-1]
            assert ids_sha(f['before'])==e['state_sha256']
            positions=e['remask']
            old=f['before']
            assert all(old[j]!=MASK for j in positions) and all(old[j]==MASK for j in e['pending'])
            baseline=old.count(MASK)
            slots=sum(len(x['positions']) for x in s['trace'][e['f']-1:])
            assert slots==baseline
            if positions:
                status='NOT_RUN_EQUAL_QUOTA_INFEASIBLE'
            else:
                status='NOT_RUN_NO_COMMITTED_TARGET_COMPONENT'
            rows.append(dict(case=s['case'],trigger_forward=e['f'],trigger=e['source'],visible_remask_positions=positions,
                pending_risk=e['pending'],frozen_native_commit_slots=slots,ordinary_masks=baseline,
                remasked_masks=baseline+len(positions),quota_deficit=len(positions),status=status))
    return rows


def main():
    hashes={}
    for folder,f in SOURCES.items():
        m=BASE/folder/f
        hashes[folder]=sha(m)
        manifest=read(m)
        for filename,h in manifest.get('deliverable_sha256',{}).items():
            assert sha(m.parent/filename)==h
    p=read(BASE/'E11/plan.json')
    e8=read(BASE/'E8/panel.json')
    pool=[dict(image=x['image'],image_id=x['image_id'],image_sha256=x['image_sha256'],size=size(x['image']))
          for x in e8['panel']]
    for x in pool: assert sha(IMAGES/x['image'])==x['image_sha256']
    s13=[]
    for x in p['states']:
        case=x['case']
        geom=read(BASE/'E11/evidence/run'/f'{case}_validation.json')['geometry']
        assert sha(IMAGES/x['image'])==x['image_sha256'] and geom['size']==size(x['image'])
        w,h=geom['size']
        donor=min((v for v in pool if v['image']!=x['image']),
                  key=lambda v:(abs(math.log((v['size'][0]/v['size'][1])/(w/h))),int(v['image_id'])))
        donor=dict(donor,resize_cover_to=[w,h])
        initial=x['state'].copy()
        for j in x['B']:
            assert initial[j] not in SPECIAL
            initial[j]=MASK
        b1=x['archive_C0']
        assert b1['frames'][0]['before']==initial and b1['logical_nfe']==x['limit']
        z=initial.copy()
        for i,r in enumerate(b1['frames'],x['forward']+1):
            assert r['forward']==i and r['before']==z and not r.get('explicit_restore')
            for pos,v in zip(r['positions'],r['ids'],strict=True):
                assert z[pos]==MASK and v not in SPECIAL
                z[pos]=v
            assert r['after']==z
        assert z==b1['final_ids'] and z[-1]==EOS and MASK not in z
        quota=x['feasibility']['natural_target_only']
        assert sum(quota)==initial.count(MASK) and len(quota)+x['forward']==x['limit']
        assert quota==[f['quota'] for f in b1['frames']]
        s13.append(dict(**{k:x[k] for k in ('case','image','image_id','image_sha256','prompt','conv_template','expanded_prompt_tokens',
                    'forward','gen_len','limit','state','A','B','words','old_ids','first_diag','orig','archival_trace_sha256')},
                geometry=geom,archive_B1=b1,initial=initial,initial_sha256=ids_sha(initial),quota=quota,
                donor=donor,neutral=dict(rgb=[128,128,128],size=[w,h],sha256_rgb=hashlib.sha256(bytes([128])*(3*w*h)).hexdigest())))
    pcr()
    plan=dict(states=s13,source_manifests=hashes,environment=p['environment'],source_lock=p['source_lock'],
        tokenizer_sha256=p['tokenizer_sha256'],seed=p['seed'],lambda_guidance=1,top_k=5,guide_rounds=2,
        sampling_temperature=.7,sampling_seeds=[13,37],sampling_top_k=5,sampling_rounds=2,
        ablations=early_audit(read(BASE/'E9-R/plan.json')),
        donor_policy='Smallest log-aspect gap among the frozen E8 24-image panel, excluding the target, COCO ID tie; E8 bicubic cover fit to exact target dimensions.',
        neutral_policy='Uniform RGB 128 canvas of exactly the source dimensions, original multimodal processor. A neutral image is a real model input, not an unconditional model.')
    write('plan.json',plan,True)
    write('seal.json',dict(plan_sha256=sha(HERE/'plan.json')),True)
    print([(s['case'],len(s['B']),s['neutral']['size'],s['donor']['image']) for s in s13])
    print(plan['ablations'])


if __name__=='__main__':main()
