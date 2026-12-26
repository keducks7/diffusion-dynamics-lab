"""Publish EXP17 validation, paired outputs, resource receipts and review HTML."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,content_metrics
from importlib.util import module_from_spec,spec_from_file_location
sys.path.insert(0,str(R/'VEGR-v2'))
spec=spec_from_file_location('v2_audit',R/'VEGR-v2/audit.py')
v2=module_from_spec(spec)
spec.loader.exec_module(v2)
from proposals import read_jsonl
strict_r3=v2.strict_r3

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path)
    p.add_argument('--reviews',type=Path)
    a=p.parse_args()
    frozen=json.loads((H/'EXP-A/frozen_plan.json').read_text())['rows']
    known=R/'EXP4_EXP6_COCO100'
    history={r['image_id']:r['text'] for r in json.loads((known/'review_text_index.json').read_text())}
    prior={int(r['image_id']):r for r in csv.DictReader((known/'semantic_capacity.csv').open())}
    historical_qa={r['image_id']:r for r in read_jsonl(R/'EXP12/evidence/qa/qa_results.jsonl')}
    live={(r['image_id'],r['arm']):r for r in read_jsonl(a.runs)} if a.runs else {}
    evals={(int(r['image_id']),r['arm']):r for r in csv.DictReader(a.reviews.open())} if a.reviews else {}
    comparisons=[];states=[];cost=[];snippets=[];texts=[]
    for case in frozen:
        c=case['case']
        i=c['image_id']
        native=c['native_text']
        span=c['positions']['D']
        h=historical_qa[i]
        base=c['frame']-1+c['archive_remaining_nfe']
        states.append(dict(image_id=i,frame=c['frame'],image_sha=c['image_sha'],state_sha=c['state_sha'],
                           original_prefill_sha=c['geometry']['prompt_embedding_sha256'],trace_sha=c['trace_sha'],
                           original_nfe=base,already_masked=c['active_masks'],new_remask=len(c['remasked']['D']),
                           active_block=c['block_start']//32,active_block_budget=c['block_budget'],
                           span=span,oracle_fact=case['oracle_fact'],historical_QA=h['answer'],historical_QA_nfe=h['nfe'],
                           grid_witness_tokens=case['grid_tokens'],direct_tokens=case['direct_tokens'],
                           components=case.get('components'),single_count=len(case.get('D',{})),
                           structured_count=len(case.get('E',{})),status=case['status']))
        sections=[]
        for arm in ('Native','A','B','C','D','E','F','G'):
            r=live.get((i,arm),{})
            logical_source=base if arm in {'Native','C','G'} else c['frame']-1
            if arm=='C':
                r=dict(text=case['direct_edit'],target_text=case['direct_local'],status='OFFLINE_VARIABLE_LENGTH',nfe=0)
            if arm=='G' and case['status']=='ELIGIBLE':
                r=dict(text=case['grid_edit'],target_text=case['oracle_sentence'],status='OFFLINE_FIXED_GRID_HUMAN_UPPER_BOUND',nfe=0)
            if arm=='Native' and not r:
                r=dict(text=native,target_text=c['sentence'],status='ORIGINAL_ARCHIVE')
            text=r.get('text')
            target=c['sentence'] if arm=='Native' else r.get('target_text')
            review=evals.get((i,arm),{})
            if text==history[i] and not review:
                review=dict(semantic_redundancy=prior[i]['determinate_redundancy'],
                            target_hit='NO',strict_local='NO',non_anchor_facts='NONE',
                            target_repeat_removed='NO',original_facts_retained='YES',new_errors='NONE',
                            migration='NO_CHANGE',coherence='ORIGINAL',review_source='EXP4_EXACT_TEXT_MATCH')
            metric=content_metrics(text) if text is not None else {}
            hard=r.get('hard') or {}
            n=r.get('nfe')
            completed=r.get('span_complete',bool(text))
            masks=r.get('body_masks',r.get('mask_count'))
            changed=[j for j,(x,y) in enumerate(zip(r['ids'],TOK.encode(native,add_special_tokens=False).ids)) if x!=y] if 'ids' in r else []
            if text and arm=='G':
                changed=[j for j,(x,y) in enumerate(zip(TOK.encode(text,add_special_tokens=False).ids,
                                                       TOK.encode(native,add_special_tokens=False).ids,strict=True)) if x!=y]
                assert set(changed)<=set(span)
            status=r.get('status','NOT_RUN')
            comparisons.append(dict(image_id=i,arm=arm,status=status,oracle_fact=case['oracle_fact'],target_text=target,
                                    hard=hard or None,hard_fraction=len(hard)/len(span),target_complete=completed,
                                    body_masks=masks,effective_tokens=(len(r['ids']) if 'ids' in r else len(TOK.encode(text,add_special_tokens=False).ids) if text else None),
                                    changed_inside=sum(j in span for j in changed) if 'ids' in r or arm=='G' else None,
                                    changed_outside=sum(j not in span for j in changed) if 'ids' in r or arm=='G' else None,
                                    R1=metric.get('R1'),R2=metric.get('R2'),R3_copies_beyond_first=strict_r3(text) if text else None,
                                    target_hit=review.get('target_hit'),strict_local=review.get('strict_local'),
                                    non_anchor_facts=review.get('non_anchor_facts'),target_repeat_removed=review.get('target_repeat_removed'),
                                    original_facts_retained=review.get('original_facts_retained'),
                                    new_errors=review.get('new_errors'),migration=review.get('migration'),coherence=review.get('coherence'),
                                    semantic_redundancy=review.get('semantic_redundancy'),review_source=review.get('review_source'),
                                    note=review.get('note')))
            cost.append(dict(image_id=i,arm=arm,status=status,actual_forward=n,
                             full_logical_without_oracle_QA=(logical_source+(0 if arm in {'Native','C','G'} else n)) if n is not None else None,
                             historic_QA_forward=h['nfe'],prefill_s_shared=r.get('prefill_s_shared'),
                             absolute_target_shift=r.get('absolute_target_shift'),continuation_s=r.get('continuation_s',r.get('latency')),
                             peak_reserved_mib=r.get('peak_reserved_mib')))
            if text is not None:
                texts.append(dict(image_id=i,arm=arm,target_text=target,text=text,status=status))
                sections.append(f"<h3>{arm} · {escape(status)}</h3><p>{escape(str(review.get('note','')))}</p><pre>{escape(text)}</pre>")
        img=escape(c['image_row']['image'])
        snippets.append(f"<section><h2>{i} · F{c['frame']}</h2><img src='../EXP4_EXP6_COCO100/images/{img}'><p>{escape(case['image_evidence'])}</p>"
                        f"<p>{escape(case['oracle_fact'])}</p>{''.join(sections)}</section>")
    write_csv(H/'EXP-A/state_validation.csv',states)
    write_csv(H/'EXP-B/paired_comparison.csv',comparisons)
    write_csv(H/'cost_report.csv',cost)
    (H/'EXP-B/full_outputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in texts))
    (H/'quality_review.html').write_text("<meta charset='utf-8'><title>EXP17 图文核验</title>"
                                        "<style>body{max-width:960px;margin:2rem auto;font:16px system-ui}pre{white-space:pre-wrap}img{max-width:600px}section{border-bottom:1px solid #999}</style>"
                                        '<h1>EXP17 Oracle 机制图文对照</h1>'+''.join(snippets))

if __name__=='__main__':
    main()
