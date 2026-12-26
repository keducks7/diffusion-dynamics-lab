"""Evaluate only sealed method outputs against the archived source inventories."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from html import escape

from common import H,R,content_metrics,jl,r3,read,write
from gold import load,mapped

def counts(spans):
    a=Counter((r['visual_status'],r['fact']) for s in spans for r in s['atoms'])
    cor={fact for status,fact in a if status=='supported'}
    bad=sum(n for (status,_),n in a.items() if status=='contradicted')
    judged={k:n for k,n in a.items() if k[0] in {'supported','contradicted'}}
    repeat=sum(n-1 for n in judged.values())
    return cor,bad,sum(judged.values()),repeat

def main():
    docs=load()
    costs=read(H/'evidence/runtime_cost.json')
    frozen=read(H/'evidence/frozen_thresholds.json')
    candidates=jl(H/'evidence/runtime_candidates.jsonl')
    by={(r['image_id'],r['j']):r for r in candidates}
    split={r['image_id']:r['split'] for r in candidates}
    total={i:Counter() for i in docs}
    maps={}
    def protected_fact(spans):
        return any(z['visual_status']=='necessary' or
                   (z['visual_status'] in {'supported','unverifiable'} and z['novelty']=='first')
                   for t in spans for z in t['atoms'])

    for k,r in by.items():
        i,j=k
        s=mapped(docs[i],r)
        safe=bool(s) and all(x['safe_content'] for x in s)
        maps[k]=(s,safe)
        total[i]['safe' if safe else 'protected_or_unknown']+=1
        total[i]['first_fact_or_necessary']+=protected_fact(s)
        total[i]['necessary']+=bool(s) and any(t['necessary'] for t in s)
    metrics=[]
    test_blind={}
    base={i:counts(d['sentences']) for i,d in docs.items()}
    for r in jl(H/'evidence/sealed_outputs.jsonl'):
        i=r['image_id'];arm=r['method'];setting=r['operating_point'];actions=r['actions']
        d=docs[i]
        removed=set()
        action_safe=action_harm=action_necessary=effective_removes=0
        unknown=0
        first_fact_touched=0
        repeated_unverifiable_only=0
        non_visual_only=0
        for x in actions:
            match,safe=maps[i,x['j']]
            removed.update(m['clause'] for m in match)
            action_safe+=safe
            action_harm+=not safe
            action_necessary+=any(s['necessary'] for s in match)
            first_fact_touched+=protected_fact(match)
            ats=[z for s in match for z in s['atoms']]
            repeated_unverifiable_only+=bool(ats) and all(z['visual_status']=='unverifiable' and z['novelty']=='repeat' for z in ats)
            non_visual_only+=bool(ats) and all(z['visual_status']=='non_visual' for z in ats)
            effective_removes+=sum(s['repeated_determinate'] for s in match) if safe else 0
            unknown+=not bool(match)
        target=[s for s in d['sentences'] if s['clause'] not in removed]
        oc,ob,od,orr=base[i]
        tc,tb,td,tr=counts(target)
        impact=len(oc-tc)
        # Strict claim requires every action to agree with the protected source inventory.
        strict=tr<orr and impact==0 and action_harm==0 and not unknown
        c=content_metrics(r['text'])
        rec=dict(image_id=i,split=split[i],method=arm,operating_point=setting,actions=len(actions),
                 safe_actions=action_safe,protected_or_unknown_actions=action_harm,necessary_removed=action_necessary,
                 unaligned_actions=unknown,first_fact_or_necessary_touched=first_fact_touched,
                 first_fact_or_necessary_opportunities=total[i]['first_fact_or_necessary'],
                 repeated_unverifiable_actions=repeated_unverifiable_only,non_visual_only_actions=non_visual_only,safe_opportunities=total[i]['safe'],
                 protected_or_unknown_opportunities=total[i]['protected_or_unknown'],necessary_opportunities=total[i]['necessary'],
                 supported_original=len(oc),supported_retained=len(oc&tc),supported_lost=impact,
                 source_errors=ob,result_errors=tb,removed_errors=ob-tb,
                 source_determinate=od,result_determinate=td,source_redundant=orr,result_redundant=tr,
                 net_redundant_decrease=orr-tr,valid_redundant_removed=effective_removes,strict_faithful_improvement=strict,
                 R1=c['R1'],R2=c['R2'],R3=r3(r['text'])>0,R3_count=r3(r['text']),
                 annotation_status='COMPLETE_INVENTORY_PROJECTION' if not unknown else 'PARTIAL_UNALIGNED_EDIT')
        metrics.append(rec)
        if setting==frozen['primary'] and split[i]=='test' and actions:
            key=hashlib.sha256(f"EXP21-blind|{i}|{r['text']}".encode()).hexdigest()[:16]
            if key not in test_blind:
                test_blind[key]=dict(image_id=i,blind_id=key,text=r['text'],methods=[],n_edits=len(actions))
            test_blind[key]['methods'].append(arm)
    write(H/'EXP-D/per_image_operating_results.csv',metrics)
    sums=[]
    groups=defaultdict(list)
    for r in metrics:
        groups[r['split'],r['method'],r['operating_point']].append(r)
    for (s,m,k),g in groups.items():
        f=lambda key:sum(x[key] for x in g)
        harm_n=f('protected_or_unknown_actions')
        safe_n=f('safe_actions')
        sums.append(dict(split=s,method=m,operating_point=k,images=len(g),action_images=sum(x['actions']>0 for x in g),
                         total_actions=f('actions'),verified_safe_actions=safe_n,local_harm_actions=harm_n,
                         local_harm_rate=harm_n/f('protected_or_unknown_opportunities'),
                         safe_candidate_coverage=safe_n/f('safe_opportunities'),
                         safe_opportunities=f('safe_opportunities'),protected_or_unknown_opportunities=f('protected_or_unknown_opportunities'),
                         necessary_removed=f('necessary_removed'),necessary_opportunities=f('necessary_opportunities'),
                         first_fact_or_necessary_touched=f('first_fact_or_necessary_touched'),
                         first_fact_or_necessary_opportunities=f('first_fact_or_necessary_opportunities'),
                         first_fact_or_necessary_rate=f('first_fact_or_necessary_touched')/f('first_fact_or_necessary_opportunities'),
                         repeated_unverifiable_actions=f('repeated_unverifiable_actions'),non_visual_only_actions=f('non_visual_only_actions'),
                         unique_source_supported=f('supported_original'),unique_supported_loss=f('supported_lost'),
                         original_redundant_mentions=f('source_redundant'),remaining_redundant_mentions=f('result_redundant'),
                         true_safe_redundant_removal=f('valid_redundant_removed'),net_redundant_decrease=f('net_redundant_decrease'),
                         residual_redundancy=f('result_redundant')/f('result_determinate'),
                         preexisting_errors_remaining=f('result_errors'),strict_qualified_images=f('strict_faithful_improvement'),
                         R1_images=f('R1'),R2_images=f('R2'),R3_images=f('R3'),unaligned_actions=f('unaligned_actions')))
    write(H/'EXP-D/aggregate_operating_results.csv',sums)
    matched=[]
    for mode in ('FPR_','COVER_'):
        is_harm=mode=='FPR_'
        key,benefit=('local_harm_rate','true_safe_redundant_removal') if is_harm else ('safe_candidate_coverage','unique_supported_loss')
        for a in [r for r in sums if r['split']=='test' and r['method']=='D0' and r['operating_point'].startswith(mode)]:
            for m in ('D1','D2','D3','D4','D5'):
                others=[r for r in sums if r['split']=='test' and r['method']==m and r['operating_point'].startswith(mode)]
                b=min(others,key=lambda x:(abs(a[key]-x[key]),x['operating_point']!=a['operating_point'],x['operating_point']))
                tol=1/a['protected_or_unknown_opportunities'] if is_harm else 1/a['safe_opportunities']
                matched.append(dict(mode=mode,baseline_point=a['operating_point'],method=m,comparison_point=b['operating_point'],
                                    baseline_realized=a[key],comparison_realized=b[key],abs_gap=abs(a[key]-b[key]),
                                    within_one_candidate=abs(a[key]-b[key])<=tol+1e-12,baseline_benefit=a[benefit],
                                    comparison_benefit=b[benefit],benefit_delta=b[benefit]-a[benefit],
                                    evaluation_only=True))
    write(H/'EXP-B/matched_descriptive_points.csv',matched)
    # Build a method-hidden packet. Producing a packet is distinct from a blind review.
    html=["<meta charset='utf-8'><title>EXP21 方法隐藏审阅</title><style>body{max-width:980px;margin:2rem auto;font:16px system-ui}img{max-width:540px;max-height:420px}pre{white-space:pre-wrap}section{border-bottom:1px solid #bbb;padding:1rem 0}</style><h1>EXP21 编辑审阅</h1><p>请核查原图、独立事实、必要指代与句法。方法编号另存。</p>"]
    for blind in sorted(test_blind):
        x=test_blind[blind];i=x['image_id']
        html.append(f'<section><h2>{blind}</h2><img loading="lazy" src="../EXP4_EXP6_COCO100/images/COCO_val2014_{i:012d}.jpg"><details><summary>原生文本</summary><pre>{escape(docs[i]["text"])}</pre></details><h3>编辑文本</h3><pre>{escape(x["text"])}</pre></section>')
    (H/'blind_review.html').write_text(''.join(html))
    write(H/'EXP-D/blind_key.csv',[{k:v for k,v in r.items() if k!='text'} for r in test_blind.values()])
    crows=[]
    for r in jl(H/'evidence/sealed_mixed_outputs.jsonl'):
        crows.append(dict(image_id=r['image_id'],split=split[r['image_id']],arm=r['arm'],
                          recognized_actionable_mixed_spans=len(r['automatic_mixed_spans']),
                          realized_edits=len(r['actions']),
                          evaluation_status='NOT_APPLICABLE_NO_AUTOMATIC_SCOPE' if not r['automatic_mixed_spans'] else 'REVIEW_REQUIRED',
                          R1=content_metrics(r['text'])['R1'],R2=content_metrics(r['text'])['R2'],R3=r3(r['text'])>0))
    write(H/'EXP-C/paired_mixed_status.csv',crows)
    print('evaluated',len(metrics),'image/arm/point records and',len(test_blind),'unique changed held-out outputs')

if __name__=='__main__':
    main()
