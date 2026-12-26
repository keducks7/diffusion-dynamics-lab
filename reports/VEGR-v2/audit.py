"""Assemble actual measurements, quality review pages and blocked-arm accounting."""
import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import sys

from proposals import HERE, read_jsonl
sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import TOK,content_metrics

ARCHIVE=HERE.parent/'EXP4_EXP6_COCO100'
ARMS=('Native','A','B','C','C_grid','D','E','F','G','H')

def write_csv(path,rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def strict_r3(text):
    sentences=[tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", s.casefold()))
               for s in re.findall(r'[^.!?。！？\n\r]+[.!?。！？](?![.!?。！？])',text)]
    complete=[s for s in sentences if len(s)>=4]
    return len(complete)-len(set(complete)) if len(complete)>=2 else None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--qa',type=Path,required=True)
    p.add_argument('--runs',type=Path,nargs='*',default=[])
    p.add_argument('--quality',type=Path)
    a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    qas={r['image_id']:r for r in read_jsonl(a.qa)}
    runs={(r['image_id'],r['arm']):r for path in a.runs for r in read_jsonl(path) if r.get('arm')}
    quality={}
    if a.quality:
        quality={(int(r['image_id']),r['arm']):r for r in csv.DictReader(a.quality.open())}
    a_rows,b_rows,semantic,costs=[],[],[],[]
    atomic=read_jsonl(ARCHIVE/'atomic_mentions.jsonl')
    old_review={int(row['image_id']):row for row in csv.DictReader((ARCHIVE/'semantic_capacity.csv').open())}
    archive_text={row['image_id']:row['text'] for row in json.loads((ARCHIVE/'review_text_index.json').read_text())}
    snippets=[]
    for r in plan['rows']:
        c=r['case']
        i=r['image_id']
        qa=qas.get(i,{})
        review=r.get('review') or {}
        old=c['native_text']
        accepted=review.get('eligible')=='YES'
        eligible=accepted and bool(r['layout'])
        a_rows.append(dict(image_id=i,frame=c['frame'],active_block=c['block_start']//32,state_sha=c['state_sha'],
                           image_sha=c['image_sha'],archive_remaining_nfe=c['archive_remaining_nfe'],budget=c['remaining_nfe'],
                           span=c['positions']['D'],added_masks=len(c['remasked']['D']),qa_status=r['qa_status'],
                           qa_nfe=qa.get('nfe'),candidate=r['sentence'],semantic_type=(r['components'] or {}).get('type'),
                           review=review.get('reason','UNREVIEWED'),raw_qa_new_fact=review.get('raw_new_fact','UNREVIEWED'),
                           verified_new_fact=accepted,
                           layout_constructed=bool(r['layout']),eligible=eligible))
        costs.append(dict(image_id=i,arm='QA',status=qa.get('status','NOT_RUN'),native_nfe=c['frame']-1+c['archive_remaining_nfe'],
                          all_qa_nfe=qa.get('nfe'),raw_calls_this_arm=qa.get('nfe'),
                          prefill_s=qa.get('prefill_s'),language_s=qa.get('latency_s'),peak_reserved_MiB=qa.get('peak_reserved_mib')))
        variants=[]
        for arm in ARMS:
            row=runs.get((i,arm),{})
            if arm=='Native' and not row:
                row=dict(status='ARCHIVED_VERIFIED_ASSET',text=old,target_text=c['sentence'])
            if arm=='C' and accepted:
                row=dict(status='OFFLINE_VARIABLE_LENGTH',text=r['direct'],target_text=r['sentence'],nfe=0)
            if arm=='C_grid' and accepted and r['grid']:
                row=dict(status='OFFLINE_SAME_GRID',text=r['direct'],target_text=r['sentence'],nfe=0)
            status=row.get('status') or ('NOT_RUN_NO_QUALIFIED_FACT' if not accepted else
                   'NOT_RUN_NO_LEGAL_LAYOUT' if not eligible else r.get('diagnostic_status',{}).get(arm,'NOT_RUN'))
            if arm=='C_grid' and not row and accepted:
                status='NOT_APPLICABLE_DIFFERENT_TOKEN_GRID'
            text=row.get('text')
            forced=row.get('hard') or {}
            target=row.get('target_text')
            b_rows.append(dict(image_id=i,arm=arm,status=status,common_QA_fact=r['sentence'] if arm in {'B','C','C_grid','D','E'} else None,
                               forced_positions=list(forced),forced_n=len(forced),span_n=len(c['positions']['D']),
                               target_text=target,body_masks=row.get('body_masks',row.get('mask_count')),
                               active_budget=c['block_budget'],actual_nfe=row.get('nfe'),
                               position_shift=row.get('absolute_position_shift')))
            if text is None:
                continue
            fact=quality.get((i,arm),{})
            source='ASSISTANT' if fact else 'UNREVIEWED'
            hist=old_review.get(i)
            if not fact and hist and text==archive_text.get(i):
                facts=[x for x in atomic if x['image_id']==i]
                target_facts={x['fact'] for x in facts if x['context'].strip()==c['sentence'].strip()
                              and x['visual_status'] in {'supported','contradicted'}}
                mentions={k:sum(x['fact']==k and x['visual_status'] in {'supported','contradicted'} for x in facts)
                          for k in sorted(target_facts)}
                fact=dict(semantic_redundancy=hist['determinate_redundancy'],total_fact_mentions=hist['determinate'],
                          target_mentions=json.dumps(mentions) if mentions else 'UNRESOLVED',
                          new_supported=0,retained=hist['unique_supported'],new_errors=0,migration='NO_CHANGE',
                          note='文本逐字匹配 EXP4 已审阅归档，复用同口径事实计数。')
                source='EXACT_TEXT_MATCH_EXP4_ASSISTANT'
            cm=content_metrics(text)
            semantic.append(dict(image_id=i,arm=arm,status=status,qa_fact=r['sentence'],target_text=target,
                                 R1=cm['R1'],R2=cm['R2'],R3_pairs_beyond_first=strict_r3(text),
                                 exact_native=text==old,semantic_review=source,
                                 target_fact_hit=fact.get('target_fact_hit'),unforced_fact_components=fact.get('unforced_fact_components'),
                                 strict_local=fact.get('strict_local'),semantic_redundancy=fact.get('semantic_redundancy'),
                                 total_fact_mentions=fact.get('total_fact_mentions'),target_mentions=fact.get('target_mentions'),
                                 new_supported=fact.get('new_supported'),retained=fact.get('retained'),new_errors=fact.get('new_errors'),
                                 migration=fact.get('migration'),coherence=fact.get('coherence'),review_note=fact.get('note')))
            if arm!='Native' or row.get('source')=='LIVE_PARITY':
                n=row.get('nfe')
                native=c['frame']-1+c['archive_remaining_nfe']
                total=n+(qa.get('nfe') or 0)+(native if arm.startswith('C') else c['frame']-1) if n is not None else None
                costs.append(dict(image_id=i,arm=arm,status=status,native_nfe=native,all_qa_nfe=qa.get('nfe'),
                                  reconstruction_nfe=n,end_to_end_equivalent_nfe=total,raw_calls_this_arm=n,
                                  prefill_s=row.get('prefill_s'),language_s=row.get('continuation_s',row.get('latency')),
                                  peak_reserved_MiB=row.get('peak_reserved_mib')))
            variants.append(f"<h3>{escape(arm)} · {escape(status)}</h3><pre>{escape(text)}</pre><p>{escape(fact.get('note',''))}</p>")
        image=escape(c['image_row']['image'])
        snippets.append(f"<section><h2>{i} · F{c['frame']}</h2><img src='../../EXP4_EXP6_COCO100/images/{image}'><h3>已提交正文</h3>"
                        f"<pre>{escape(' '.join(v['text'] for v in c['visible']))}</pre><h3>新 QA 原始输出</h3><pre>{escape(qa.get('text',''))}</pre>"
                        f"<p>候选 {escape(str(r['sentence']))} · 审核 {escape(review.get('reason','UNREVIEWED'))}</p>{''.join(variants)}</section>")
    write_csv(HERE/'EXP-A/state_and_qa.csv',a_rows)
    write_csv(HERE/'EXP-B/span_results.csv',b_rows)
    write_csv(HERE/'EXP-C/full_text_review.csv',semantic)
    write_csv(HERE/'cost_report.csv',costs)
    html="<meta charset='utf-8'><title>VEGR-v2 图文核验</title><style>body{max-width:960px;margin:2rem auto;font:16px system-ui}pre{white-space:pre-wrap}img{max-width:540px;max-height:420px}section{border-bottom:1px solid #999}</style><h1>VEGR-v2 图文核验</h1>"
    (HERE/'quality_review.html').write_text(html+''.join(snippets))
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.plan,a.qa,HERE/'freeze.json',HERE/'protocol.json',*a.runs]}
    (HERE/'manifest.json').write_text(json.dumps(dict(asset_sha256=manifest,qa_paths=len(qas),executed_branch_records=len(runs)),indent=2)+'\n')

if __name__=='__main__':
    main()
