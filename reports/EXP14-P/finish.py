"""Summarize immutable snapshots and join explicit visual review when available."""
import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'
PANEL = {row['image_id']: row for row in json.loads((ROOT/'frozen_panel.json').read_text())['cases']}
DELETIONS = {int(row['image_id']): row for row in csv.DictReader((ROOT/'deletion_review.csv').open())}


def write_csv(name, rows):
    if not rows:
        return
    with (ROOT/name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row_id(row):
    return ':'.join(str(row.get(key, '')) for key in ('image_id','phase','arm','condition','seed'))


def p2_cost(row, case):
    if row['status'] == 'ARCHIVE_NATIVE':
        return case['native_nfe'], case['native_latency_s'], 'archived_native'
    if not row.get('trace') or row['status'] != 'MEASURED':
        return None, None, 'failed_or_ineligible_attempt'
    # Prefix calls are known; archived timings are aggregate and cannot time just that prefix.
    return case['block']['frame']-1+row['nfe'], None, 'reused_prefix_plus_measured_continuation'


reviews_path = ROOT/'fact_quality_review.csv'
reviews = {row['row_id']: row for row in csv.DictReader(reviews_path.open())} if reviews_path.exists() else {}
paths = sorted(EVIDENCE.glob('*_latest.jsonl'))
data = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
rows_by_image = defaultdict(list)
pools = defaultdict(list)
group = defaultdict(list)
cost_rows = []
for row in data:
    case = PANEL[row['image_id']]
    status = row['status']
    identifier = row_id(row)
    if status == 'ARCHIVE_NATIVE':
        quality = 'ARCHIVED_FACT_ANNOTATION'
    elif status == 'OFFLINE_REVIEW_CANDIDATE':
        quality = DELETIONS[row['image_id']]['status']
    elif status != 'MEASURED':
        quality = status
    elif row.get('exact_original'):
        quality = 'EXACT_RECOVERY' if case['stratum'] != 'normal' else 'UNCHANGED_NORMAL'
    else:
        quality = reviews.get(identifier, {}).get('verdict', 'REVIEW_PENDING')
    if row['phase'] == 'p2':
        end_to_end_nfe, end_to_end_s, cost_basis = p2_cost(row, case)
    else:
        end_to_end_nfe = row.get('total_nfe')
        end_to_end_s = row.get('total_latency_s')
        cost_basis = 'archived_native_plus_rewrite_if_applicable'
    sampling = changed_writes = forced_writes = 0
    for step in row.get('trace', []):
        writes = dict(step.get('writes', []))
        originals = dict(step.get('native_writes', []))
        for sample in step.get('samples', []):
            if sample['native'] != sample['sampled']:
                sampling += 1
                changed_writes += int(writes.get(sample['position']) == sample['sampled'])
        if step.get('forced'):
            pos, token = step['forced']
            forced_writes += int(writes.get(pos) == token and token != originals.get(pos))
    entry = dict(row_id=identifier, image_id=row['image_id'], split=case['split'], stratum=case['stratum'],
                 phase=row['phase'],arm=row['arm'],status=status,quality=quality,
                 sampled_non_native=sampling,committed_non_native_sample=changed_writes,
                 explicitly_committed_alternative=forced_writes,actual_forward_this_run=row['nfe'],
                 end_to_end_nfe=end_to_end_nfe,end_to_end_latency_s=end_to_end_s,cost_basis=cost_basis,
                 observed_generation_s=row.get('latency_s'),observed_prefill_s=row.get('prefill_s'),
                 peak_reserved_mib=row.get('peak_reserved_mib'),
                 visible_tokens=row.get('visible_tokens') if status != 'ARCHIVE_NATIVE' else len(case['ids']),
                 exact_ids=row.get('exact_original'), residual_mask=row.get('mask_count'))
    cost_rows.append(entry)
    group[(case['split'],row['phase'],row['arm'])].append(entry)
    rows_by_image[row['image_id']].append((row,entry))
    if row['phase']=='p2' and row['arm'] in ('B','C'):
        pools[(row['image_id'],row['arm'])].append((row,entry))

summaries = []
for (split,phase,arm), rows in sorted(group.items()):
    completed = [r for r in rows if r['status']=='MEASURED']
    costed = [r for r in rows if r['end_to_end_nfe'] is not None]
    timed = [r for r in rows if r['end_to_end_latency_s'] is not None]
    lengths = [r['visible_tokens'] for r in rows if r['visible_tokens'] is not None]
    summaries.append(dict(split=split,phase=phase,arm=arm,rows=len(rows),
                          independent_images=len({r['image_id'] for r in rows}),completed=len(completed),
                          established_exact=sum(r['exact_ids'] is True for r in completed),
                          sampled_non_native=sum(r['sampled_non_native'] for r in rows),
                          committed_non_native_sample=sum(r['committed_non_native_sample'] for r in rows),
                          explicitly_committed_alternative=sum(r['explicitly_committed_alternative'] for r in rows),
                          nfe_actual_this_run=sum(r['actual_forward_this_run'] for r in rows),
                          mean_end_to_end_nfe=mean(r['end_to_end_nfe'] for r in costed) if costed else None,
                          mean_end_to_end_latency_s=mean(r['end_to_end_latency_s'] for r in timed) if timed else None,
                          mean_effective_tokens=mean(lengths) if lengths else None,
                          quality_counts=json.dumps(Counter(r['quality'] for r in rows))))
write_csv('paired_cost_and_commit.csv',cost_rows)
write_csv('stage_summary.csv',summaries)

oracle = []
for (image,arm), pool in sorted(pools.items()):
    usable = [(row,entry) for row,entry in pool if row['status']=='MEASURED']
    judgment = 'PENDING_K' if len(pool)<3 else 'NOT_FEASIBLE' if not usable else 'PENDING_QUALITY'
    valid = {'VALID_REMOVAL','VALID_REPLACEMENT'}
    if len(pool)==3 and usable:
        labels = [entry['quality'] for _,entry in usable]
        if any(label in valid for label in labels):
            judgment = 'REPAIR'
        elif all(label!='REVIEW_PENDING' for label in labels) and len(usable)==3:
            judgment = 'NO_REPAIR'
    semantic_minimum = 1 if usable and all(row['exact_original'] for row,_ in usable) else None
    oracle.append(dict(image_id=image,split=PANEL[image]['split'],arm=arm,planned_k=3,
                       registered=len(pool),complete=len(usable),id_distinct=len({tuple(row['ids']) for row,_ in usable}),
                       semantic_distinct_if_identical=semantic_minimum,oracle_repair_at_3=judgment))
write_csv('oracle_and_candidate_diversity.csv',oracle)

html = ['<!doctype html><meta charset="utf-8"><title>EXP14-P 图文审核</title>',
        '<style>body{font:16px system-ui;margin:2rem auto;max-width:1120px} img{max-width:460px} '
        'article{border-bottom:1px solid #bbb;padding:1em} pre{white-space:pre-wrap} td{vertical-align:top}</style>',
        '<h1>EXP14-P 图文审核</h1>']
for image, group_rows in rows_by_image.items():
    case=PANEL[image]
    src=f'../EXP4_EXP6_COCO100/images/COCO_val2014_{image:012}.jpg'
    facts=sorted({str(x['fact']) for x in case['truth'] if x['visual_status']=='supported'})
    html.extend((f'<article id="i{image}"><h2>{image} · {case["split"]} · {case["stratum"]}</h2>',
                 f'<img width="450" loading="lazy" src="{src}" alt="COCO {image}">',
                 '<h3>原生描述</h3><pre>'+escape(case['native'])+'</pre>',
                 '<h3>历史原图支持事实</h3><p>'+escape(', '.join(facts))+'</p>'))
    for row,entry in group_rows:
        html.append(f'<p>{escape(entry["row_id"])} · {escape(entry["quality"])}</p>')
        if row.get('text') and row['text']!=case['native']:
            html.append('<details><summary>候选全文</summary><pre>'+escape(row['text'])+'</pre></details>')
    html.append('</article>')
(ROOT/'full_quality_review.html').write_text('\n'.join(html))

legality = []
for image, rows in sorted(rows_by_image.items()):
    case = PANEL[image]
    block = case['block']
    witness = next((r['trace'][0]['before'] for r,_ in rows
                    if r['phase']=='p2' and r['arm']=='B' and r.get('trace')),None)
    if block is None or witness is None:
        continue
    raw = json.dumps(witness,separators=(',',':')).encode()
    import hashlib
    assert hashlib.sha256(raw).hexdigest()==block['state_sha']
    left=32*block['block']
    eligible=set(block['active_writable'])
    focus=[j for j in block['target_span'] if left<=j<left+32]
    revoked=[j for j in focus if j not in eligible and j<len(case['ids'])]
    remaining=32-block['prior_block_forwards']
    ineligible=[r for r,_ in rows if r['phase']=='p2' and r['arm']=='C'
                and r['status']=='NOT_FEASIBLE_JOINT_BUDGET']
    reason='NOT_RECORDED_AS_INELIGIBLE'
    if ineligible:
        if len(focus)<2:
            reason='ACTIVE_BLOCK_HAS_FEWER_THAN_TWO_TARGET_TOKENS'
        elif len(eligible)+len(revoked)>remaining:
            reason='INSUFFICIENT_REMAINING_STEPS_AT_ONE_WRITE_FLOOR'
        else:
            reason='REQUIRES_EOT_FOCUS_REVIEW'
    legality.append(dict(image_id=image,split=case['split'],frame=block['frame'],block=block['block'],
                         focus_in_active_block=len(focus),active_writable=len(eligible),potential_revocations=len(revoked),
                         remaining_active_block_steps=remaining,rejected_c_seeds=len(ineligible),reason=reason))
write_csv('active_block_legality.csv',legality)

source_review = []
for image, case in PANEL.items():
    before = Counter()
    available = []
    for atom in case['truth']:
        lo, hi = atom['char_start'], atom['char_end']
        if case['native'][lo:hi].strip() != atom['context'].strip():
            continue
        available.append(atom)
        if atom['visual_status']=='supported':
            before[atom['fact']]+=1
    deletion = DELETIONS.get(image)
    after = before.copy()
    if deletion and deletion['status'].startswith('SAFE'):
        lo, hi = case['deletion']['char_span']
        assert deletion['accepted_text']==case['native'][:lo]+case['native'][hi:]
        for atom in available:
            overlap = atom['char_start']<hi and atom['char_end']>lo
            if atom['visual_status']=='supported' and overlap:
                after[atom['fact']]-=1
    source_review.append(dict(
        image_id=image,split=case['split'],stratum=case['stratum'],
        supported_unique_source=len(before),
        supported_mentions_source=sum(before.values()),
        repeated_supported_mentions_source=sum(n-1 for n in before.values()),
        contradicted_annotated_source=sum(atom['visual_status']=='contradicted' for atom in available),
        exact_offsets=len(available), archived_atoms=len(case['truth']),
        safe_deletion_status=deletion['status'] if deletion else 'NOT_AVAILABLE',
        supported_unique_after_safe_deletion=sum(n>0 for n in after.values()) if deletion and deletion['status'].startswith('SAFE') else None,
        repeated_supported_mentions_after_safe_deletion=sum(max(0,n-1) for n in after.values()) if deletion and deletion['status'].startswith('SAFE') else None,
    ))
write_csv('native_and_deletion_fact_projection.csv',source_review)
