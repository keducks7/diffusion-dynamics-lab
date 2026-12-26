"""Compare full and target lexical outcomes and prepare image-grounded review."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,json
from html import escape
from pathlib import Path
from statistics import median
import re,sys
H=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(H/'EXP25-B'))
import replay as b
from threshold500 import lexical,WORD
b.initialize()
def norm(text):
    return tuple(w.casefold() for w in WORD.findall(text))
def rows(p):
    with p.open() as f:return [json.loads(l) for l in f if l.strip()]
def col(r,n):
    return r[n] if n in r else None
N={}
def native(i):
    if i not in N:
        with gzip.open(b.ARCHIVE/'paths/C6'/f'{i}.json.gz','rt') as f:N[i]=json.load(f)
    return N[i]
def main(study):
    root=H/study
    panel=json.loads((root/'frozen_panel.json').read_text())
    byid={x['image_id']:x for x in panel['panel']}
    reviews=[]
    review_file=root/'quality_annotations.csv'
    if review_file.exists():
        with review_file.open() as f:reviews=list(csv.DictReader(f))
    quality={(int(r['image_id']),r['text_sha256']):r for r in reviews}
    raw=[]
    for f in sorted((root/'evidence').glob('attempt*/raw.jsonl')):
        raw.extend(dict(r,attempt=f.parent.name) for r in rows(f))
    if not raw:return
    out=[]
    audit={}
    for r in raw:
        i=r['image_id']
        base=native(i)
        l0=lexical(base['text'],base['ids'])
        arm=r.get('arm','INVALID')
        mode=r.get('mode')
        tag=r.get('timing','postcommit')
        if 'states' in byid[i]:
            case=byid[i].get('online_state') if tag=='first_causal_partial_planned' else byid[i]['states'].get(tag)
        else:case=byid[i]
        status=r['status']
        complete=status=='MEASURED_COMPLETE'
        item=dict(study=study,image_id=i,arm=arm,mode=mode,timing=tag,attempt=r['attempt'],status=status,
                  detector=r.get('detector','ORACLE' if arm!='A' else 'NATIVE_ARCHIVE_PARITY'),
                  native_body_tokens=len(base['ids']),native_R3_pairs=l0['R3_pairs'],native_nfe=base['nfe'],
                  n_revoked=len(r.get('revoked',[])),total_nfe=r.get('total_nfe'),actual_additional_nfe=(
                    r['total_nfe']-base['nfe'] if 'total_nfe' in r else None),
                  archive_suffix=r.get('archive_suffix'),physical_suffix=r.get('physical_suffix'),
                  equivalent_active=bool(r.get('reused_equivalent_active')),
                  extra_diagnostic_nfe=r.get('extra_diagnostic_nfe',0),latency=r.get('latency'),peak_reserved_mib=r.get('peak_reserved_mib'),
                  visible_mask=r.get('mask_count'),physical_no_more_than_native=bool('total_nfe' in r and r['total_nfe']<=base['nfe']))
        if 'text' in r:
            text=r['text']
            ids=r['ids']
            output_sha=hashlib.sha256(text.encode()).hexdigest()
            l1=lexical(text,ids)
            # Score the frozen fact's old lexical signature in the original and output sentences.
            s=norm(case['target_text']) if case else None
            original_sents=b.parse(base['ids'])[0]
            updated=b.parse(ids)[0]
            original_counts=Counter(x.signature for x in original_sents)
            new_counts=Counter(x.signature for x in updated)
            sig_before=sum(x.signature==s for x in original_sents) if s else None
            sig_after=sum(x.signature==s for x in updated) if s else None
            scope=set(case['target']) if case else set()
            target_match=bool(s and any(x.signature==s and len(scope.intersection(x.positions))>=.75*len(scope)
                                        for x in updated))
            mods=[x for f in r['trace'] for x in f.get('modifications',[])]
            target_observed=[x for f in r['trace'] for x in f.get('target_predictions',[])]
            old_on_written=sum(x['committed_id']==x['old_id'] for x in target_observed if x['committed_id'] is not None)
            q=quality.get((i,output_sha),{})
            verdict=q.get('quality','BASELINE_OR_EXACT_IDS' if ids==base['ids'] else
                         'GENERATION_FAILURE' if not complete else 'NEEDS_IMAGE_REVIEW')
            item.update(text_sha256=output_sha,new_R1=l1['R1'],new_R2=l1['R2'],new_R3=l1['R3'],
                        new_R3_pairs=l1['R3_pairs'],body_tokens=len(ids),target_original_sig_before=sig_before,
                        target_original_sig_after=sig_after,target_R3_sig_retained_at_scope=target_match,
                        old_target_ids=r.get('target_old_ids'),old_top1_when_target_writable=sum(
                            x['original_top1']==x['old_id'] for x in target_observed),
                        target_prediction_observations=len(target_observed),observed_target_old_writes=old_on_written,
                        restricted_rounds=sum(bool(f.get('modifications')) for f in r['trace']),
                        top1_changed=sum(x['old_top']!=x['new_top'] for x in mods),
                        alternative_written=sum(x['old_top']!=x['new_top'] and x['actual_id']==x['new_top'] for x in mods),
                        changed_positions=sum(a!=z for a,z in zip(base['ids'],ids))+abs(len(base['ids'])-len(ids)),
                        target_lexical_elimination=bool(complete and not target_match and case),
                        whole_lexical_gain=bool(complete and l1['R3_pairs']<l0['R3_pairs']),
                        other_R3_excess_copies=sum(max(0,max(0,n-1)-max(0,original_counts[k]-1))
                            for k,n in new_counts.items() if k!=s),
                        reviewed_quality=verdict,review_note=q.get('note'),new_target_text=r.get('target_text'))
            if complete and ids!=base['ids']:
                record=audit.setdefault((i,output_sha),dict(image_id=i,text_sha256=output_sha,
                    native_text=base['text'],text=text,source_arms=[],target=r.get('target_text'),quality=verdict,review_note=q.get('note')))
                record['source_arms'].append(f'{arm}/{mode}/{tag}')
        out.append(item)
    b.tables(root/'per_branch.csv',out)
    queue=root/'review_queue.csv'
    if audit:
        b.tables(queue,list(audit.values()))
    else:
        queue.write_text('image_id,text_sha256,native_text,text,source_arms,target,quality,review_note\n')
    g=defaultdict(list)
    for x in out:g[x['arm'],x['mode'],x['timing']].append(x)
    ag=[]
    for (arm,mode,tag),rs in sorted(g.items(),key=lambda item:str(item[0])):
        good=[x for x in rs if x['status']=='MEASURED_COMPLETE']
        nfe=[x['actual_additional_nfe'] for x in good]
        latency=[x['latency'] for x in rs if x['latency'] is not None and not x['equivalent_active']]
        peak=[x['peak_reserved_mib'] for x in rs if x['peak_reserved_mib'] is not None and not x['equivalent_active']]
        ag.append(dict(arm=arm,mode=mode,timing=tag,branches=len(rs),independent_images=len({x['image_id'] for x in rs}),
                       complete=len(good),status_counts=dict(Counter(x['status'] for x in rs)),
                       strict_within_budget=sum(x['physical_no_more_than_native'] for x in good),
                       target_lexical_removed=sum(bool(x.get('target_lexical_elimination')) for x in good),
                       full_R3_pair_reduced=sum(bool(x.get('whole_lexical_gain')) for x in good),
                       other_r3_worsened=sum(x.get('other_R3_excess_copies',0)>0 for x in good),
                       strict_quality=sum(x.get('reviewed_quality')=='QUALITY_PRESERVING' for x in good),
                       quality_pending=sum(x.get('reviewed_quality')=='NEEDS_IMAGE_REVIEW' for x in good),
                       complete_extra_nfe_mean=sum(nfe)/len(nfe) if nfe else None,
                       continuation_latency_median_s=median(latency) if latency else None,
                       maximum_peak_reserved_mib=max(peak) if peak else None,
                       physical_suffix_executed=sum((x['physical_suffix'] or 0) for x in rs if not x['equivalent_active']),
                       selection_diagnostic_nfe=sum(x['extra_diagnostic_nfe'] for x in rs)))
    b.tables(root/'summary.csv',ag)
    doc=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+study+' 图文审核</title>',
         '<style>body{font:16px system-ui;margin:2rem auto;max-width:75rem}img{width:min(70%,28rem)}pre{white-space:pre-wrap}details{margin:1.1rem 0}article{display:grid;grid-template-columns:1fr 1fr;gap:1rem}</style>',
         f'<h1>{study} 图文审核</h1><p>只排入有变化的完整输出。相同图文合并，分支身份仍保留在 CSV。</p>']
    for x in sorted(audit.values(),key=lambda x:x['image_id']):
        i=x['image_id']; url=f'../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg'
        doc.extend([f'<details><summary>{i} · {escape(x["quality"])} · {escape(" / ".join(x["source_arms"]))}</summary>',
                    f'<img loading="lazy" src="{url}" alt="图 {i}"><p>{escape(x["target"] or "")}</p>',
                    f'<article><pre>{escape(x["native_text"])}</pre><pre>{escape(x["text"])}</pre></article>',
                    f'<p>{escape(x["review_note"] or "")}</p></details>'])
    (root/'quality_review.html').write_text('\n'.join(doc+['</html>']))
    print(study,'branches',len(raw),'distinct changed complete',len(audit))
for name in sys.argv[1:] or ('EXP27','EXP28'):
    main(name)
