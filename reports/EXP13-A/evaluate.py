"""Evaluate sealed detector outputs against separately loaded outcomes."""
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from statistics import mean, median
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from build import HERE, EXP7, rows, write_csv

METHODS=dict(M0='lexical',M1='embedding',M2='nli',M3='atomic',M4='hybrid')
CLASSES=('Persistent','Transient','Normal')
MISSING='MISSING'

def div(a,b):
    return a/b if b else None

def binary(y,score,pred):
    tp=sum(a and b for a,b in zip(y,pred))
    fp=sum(not a and b for a,b in zip(y,pred))
    fn=sum(a and not b for a,b in zip(y,pred))
    tn=len(y)-tp-fp-fn
    return dict(n=len(y),support=tp+fn,TP=tp,FP=fp,FN=fn,TN=tn,
                precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fn+fp),
                fpr=div(fp,fp+tn),auroc=roc_auc_score(y,score) if len(set(y))==2 else None,
                auprc=average_precision_score(y,score) if len(set(y))==2 else None)

def threshold(y,scores):
    precision,recall,cuts=precision_recall_curve(y,scores)
    f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    idx=max(range(len(cuts)),key=lambda j:(round(f[j],12),cuts[j]))
    return float(cuts[idx])

def scores_for(s,t):
    width=.15
    return dict(Persistent=s,Transient=max(0.,1-abs(s-t)/width),Normal=1-s)

def class_of(s,t):
    return 'Persistent' if s>=t else 'Transient' if s>=t-.15 else 'Normal'

def aggregate(y,key,score_key,guess):
    return binary([r['label']==key for r in y],[score_key(r,key) for r in y],[guess(r)==key for r in y])

def features(r):
    vals=lambda key:mean(v for v in r[key] if isinstance(v,(float,int))) if any(isinstance(v,(int,float)) for v in r[key]) else None
    conf,ent=vals('confidence'),vals('entropy')
    return {'mean_confidence':conf,'neg_entropy':-ent if ent is not None else None}

def main():
    predictions={r['candidate_id']:r for r in rows(HERE/'detector_scores.jsonl')}
    reviews={r['candidate_id']:r for r in csv.DictReader((HERE/'assistant_review.tsv').open(),delimiter='\t')}
    items=list(rows(HERE/'candidate_dataset.jsonl'))
    assert len(predictions)==len(items)==len({x['candidate_id'] for x in items})
    by_image=defaultdict(list)
    for r in items:
        r.setdefault('base_label',r['label'])
        if r['candidate_id'] in reviews:
            v=reviews[r['candidate_id']]
            r.update(label=v['label'],label_grade='ASSISTANT_ONE_REVIEWER',label_basis=v['reason'])
        elif r['label_grade']=='LEXICAL_PROXY':
            r.update(label='Ambiguous',label_grade='UNRESOLVED',label_basis='TERMINAL_SEMANTICS_UNVERIFIED')
        r.update(predictions[r['candidate_id']])
        r.update(features(r))
        by_image[r['image_id']].append(r)
    fields=[dict(candidate_id=r['candidate_id'],image_id=r['image_id'],split=r['split'],denoising_step=r['denoising_step'],
                 candidate=r['candidate_span'],candidate_positions=json.dumps(r['token_positions']),
                 committed_references=json.dumps(r['reference_pool'],ensure_ascii=False),
                 final_output=r['final_output'],proposed_label=r['label'],label_provenance=r['label_grade'],
                 basis=r['label_basis'],review_status='ASSISTANT_ONLY' if r['candidate_id'] in reviews else 'AWAITING_CANDIDATE_REVIEW',
                 independent_reviewer='',review_disagreement='UNASSESSED') for r in items]
    write_csv('label_review_queue.csv',fields)
    # Update only post-hoc fields, with score data kept in separate files.
    tmp=HERE/'candidate_dataset.labeled.tmp'
    with tmp.open('w') as stream:
        for r in items:
            append_row={k:v for k,v in r.items() if k not in {'scores','matches','nli_directional','atomic_candidate','neg_entropy','mean_confidence'}}
            stream.write(json.dumps(append_row,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(HERE/'candidate_dataset.jsonl')
    dev=[r for r in items if r['split']=='dev' and r['label_grade']=='REUSED_FACT_REVIEW' and r['label'] in ('Persistent','Normal')]
    strict=[r for r in items if r['split']=='test' and r['label_grade']=='REUSED_FACT_REVIEW' and r['label'] in ('Persistent','Normal')]
    test=[r for r in items if r['split']=='test' and r['label'] in CLASSES]
    # Auxiliary assistant-reviewed positives and transient rows are kept out of primary binary threshold selection.
    def is_pos(rs):return [r['label']=='Persistent' for r in rs]
    metrics=[]; image_metrics=[]; lead=[]; local=[]
    outputs={m:[] for m in METHODS}
    witness={w['image_id']:w for w in rows(EXP7/'exp7/retrospective.jsonl')}
    thresholds={}
    for method,name in METHODS.items():
        metric=lambda r:r['scores'][method]
        t=threshold(is_pos(dev),[metric(r) for r in dev])
        thresholds[method]=t
        pred=lambda r:class_of(metric(r),t)
        stable=[metric(r)>=t for r in strict]
        core=binary(is_pos(strict),[metric(r) for r in strict],stable)
        per=[]
        for image,rgroup in by_image.items():
            ss=[r for r in strict if r['image_id']==image]
            if ss:
                z=binary(is_pos(ss),[metric(r) for r in ss],[metric(r)>=t for r in ss])
                per.append(z)
                image_metrics.append(dict(method=method,image_id=image,split='test',**z))
        macro=lambda key:mean(z[key] for z in per if z[key] is not None) if any(z[key] is not None for z in per) else None
        nov=[r for r in strict if r['label']=='Normal' and r['protected_new_facts']]
        necessary=[r for r in strict if r['label']=='Normal' and r['contains_necessary_reference']]
        metrics.append(dict(scope='TEST_REUSED_REVIEW',method=method,task='Persistent_vs_Normal',threshold=t,
                            images=len(per),**core,macro_precision=macro('precision'),macro_recall=macro('recall'),macro_f1=macro('f1'),macro_auroc=macro('auroc'),macro_auprc=macro('auprc'),
                            macro_fpr=macro('fpr'),protected_n=len(nov),protected_false_alerts=sum(metric(r)>=t for r in nov),
                            necessary_n=len(necessary),necessary_false_alerts=sum(metric(r)>=t for r in necessary)))
        for key in CLASSES:
            z=aggregate(test,key,lambda r,k:scores_for(metric(r),t)[k],pred)
            metrics.append(dict(scope='TEST_PROVISIONAL_3CLASS',method=method,task=key,threshold=t,
                                images=len({r['image_id'] for r in test if r['label']==key}),**z))
        for r in items:
            span=set(r['prediction_positions'])
            gold=set(r['reviewed_gold_span']) & set(r['mask_positions'])
            hit=len(span&gold)
            scores=scores_for(metric(r),t)
            guess=pred(r)
            row=dict(candidate_id=r['candidate_id'],image_id=r['image_id'],split=r['split'],step=r['denoising_step'],
                     status='MEASURED',label=r['label'],label_provenance=r['label_grade'],predicted_class=guess,
                     score=metric(r),scores=json.dumps(scores),threshold=t,reference=json.dumps(r['matches'][method],ensure_ascii=False),
                     proposed_active_span=json.dumps(sorted(span)) if guess=='Persistent' else '[]',
                     gold_active_span=json.dumps(sorted(gold)) if gold else '',
                     span_iou_if_alert=div(hit,len(span|gold)) if gold and guess=='Persistent' else None,
                     span_f1_if_alert=div(2*hit,len(span)+len(gold)) if gold and guess=='Persistent' else None,
                     nli_directional=json.dumps(r['nli_directional']) if method=='M2' else '',atomic_slots=json.dumps(r['atomic_candidate']) if method=='M3' else '')
            outputs[method].append(row)
            if r['split']=='test' and gold and r['label']=='Persistent':
                local.append(dict(method=method,image_id=r['image_id'],candidate_id=r['candidate_id'],alert=guess=='Persistent',
                                  iou=div(hit,len(span|gold)) if guess=='Persistent' else 0.,
                                  f1=div(2*hit,len(span)+len(gold)) if guess=='Persistent' else 0.))
        for i,w in witness.items():
            gold=set(w.get('positions') or [])
            tref=w.get('t_reference');t_end=w.get('t_target')
            eligible=[]
            if gold and tref is not None and t_end is not None:
                for r in by_image[i]:
                    t0=r['denoising_step']
                    if t0<=tref or t0>t_end or not gold.issubset(r['token_positions']):continue
                    # Compare current IDs to the case's final IDs only in evaluation.
                    ids=terminal[i]
                    if any(j>=len(ids) or r['virtual_token_ids'][j]!=ids[j] for j in gold):continue
                    eligible.append(r)
            first=min((r['denoising_step'] for r in eligible),default=None)
            flagged=sorted((r for r in eligible if metric(r)>=t),key=lambda r:r['denoising_step'])
            first_alarm=flagged[0]['denoising_step'] if flagged else None
            ref_gold=set(w.get('reference') or [])
            paired=[r for r in flagged if ref_gold and ref_gold.issubset(r['matches'][method]['positions'])]
            first_pair=paired[0]['denoising_step'] if paired else None
            first_local=None
            for r in paired:
                unfilled=gold&set(r['mask_positions']); proposal=set(r['prediction_positions'])
                iou=div(len(unfilled&proposal),len(unfilled|proposal))
                if iou is not None and iou>=.5:
                    first_local=r['denoising_step']
                    break
            lead.append(dict(method=method,image_id=i,split=by_image[i][0]['split'] if by_image[i] else split_lookup[i],
                             source_group='R3' if w['formal_R3'] else 'PURE_SEMANTIC',witness_status=w['status'],
                             historical_active_virtual_lead=w.get('lead',{}).get('active_virtual'),
                             first_generated_candidate=first,first_alert_with_witness=first_alarm,first_both_spans=first_pair,first_alert_iou_ge_half=first_local,
                             lead_candidate=t_end-first if first is not None else None,
                             lead_detected=t_end-first_alarm if first_alarm is not None else None,
                             lead_both_spans=t_end-first_pair if first_pair is not None else None,
                             lead_localized=t_end-first_local if first_local is not None else None))
    for m,name in METHODS.items():write_csv(f'{m}_{name}_results.csv',outputs[m])
    write_csv('detector_comparison.csv',metrics,list(dict.fromkeys(k for r in metrics for k in r)))
    write_csv('per_image_metrics.csv',image_metrics)
    write_csv('lead_time_analysis.csv',lead)
    write_csv('span_metrics.csv',local)
    (HERE/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
    return items,dev,strict

split=json.loads((HERE/'dataset_split.json').read_text())
split_lookup={i:k for k in ('dev','test') for i in split[k]}
terminal={r['image_id']:r['ids'] for r in rows(HERE/'native_projection.jsonl.gz')}
if __name__=='__main__':main()
