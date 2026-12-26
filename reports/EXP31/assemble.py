"""Assemble EXP31 tables and contact sheet from CPU-only replay and frozen reviews."""
import csv
from collections import Counter
import gzip
import hashlib
from html import escape
import json
import os
from pathlib import Path

here = Path(__file__).resolve().parent
images = here.parent / 'EXP24' / 'EXP-B-Frozen-COCO500' / 'images'

def csv_rows(path, delimiter=','):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))

def archive(name):
    with gzip.open(here / (name + '.jsonl.gz'), 'rt') as stream:
        return [json.loads(line) for line in stream]

def table(path, rows, fields=None):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def row_counts(rows):
    return dict(events=len(rows), images=len({x['image_id'] for x in rows}))

def path_for(image_id):
    return images / f'COCO_val2014_{int(image_id):012d}.jpg'

events = csv_rows(here / 'event_screen.csv')
pool = archive('historical_candidates')
lookup = {r['event_id']: r for r in events}
assert len(lookup) == len(events)
review_panel = archive('frozen_evidence') + archive('supplement_evidence')
review_notes = {r['candidate_id']: r for r in csv_rows(here / 'semantic_review.tsv', '\t')}
assert {r['identifier'] for r in review_panel} == set(review_notes)
assert len({r['image_id'] for r in review_panel}) <= 30
summary = []
for kind in ('R3', 'PURE_SEMANTIC_CONTAINER'):
    group = [r for r in events if r['kind'] == kind]
    group_ids = {r['event_id'] for r in group}
    candidates = [r for r in pool if r['event_id'] in group_ids]
    for name in ['all', 'pre_virtual_frames', 'alternatives', 'exact_grid_alternatives',
                 'legally_writable_alternatives', 'planned_alternatives']:
        subset = group if name == 'all' else [r for r in group if int(r[name])]
        summary.append(dict(kind=kind, metric=name, **row_counts(subset)))
    for name, hits in [
        ('same_frame_eligible_and_planned', [r for r in candidates if any(
            f['full_interval_writable'] and f['stable_left_boundary'] and f['planned']
            and f['step'] < r['repeat_complete'] for f in r['frames'])]),
        ('any_frame_all_pending_planned', [r for r in candidates if r['any_fully_planned']]),
        ('any_candidate_before_first_target_write', [r for r in candidates if r['first'] < r['repeat_first_write']]),
    ]:
        eligible = {r['event_id'] for r in hits}
        summary.append(dict(kind=kind, metric=name, **row_counts([r for r in group if r['event_id'] in eligible])))
table(here / 'screen_summary.csv', summary)

audits, timeline, html_sections, qualified = [], [], [], []
for row in review_panel:
    cid = row['identifier']
    event = lookup[row['event_id']]
    image = path_for(row['image_id'])
    assert file_sha(image) == event['image_sha256'], image
    note = review_notes[cid]
    assessment = note['assessment']
    selected = row['selection']
    repeat = row['repeat_first_prediction'] or {}
    first = row['frames'][0]
    disappear = row['writes_before_last_disappearance']
    audits.append(dict(image_id=row['image_id'], event_id=row['event_id'], candidate_id=cid,
        kind=event['kind'], panel=row['review_stratum'], step=row['selected_step'],
        target_positions=event['target_positions'], candidate_positions=json.dumps(row['positions']),
        target_text=event['target_text'], candidate_text=selected['decoded'],
        assessment=assessment, image_and_context_evidence=note['image_and_context_evidence'],
        grid=row['grid'], full_interval_writable=row['any_full_writable'],
        planned_in_selected_frame=json.dumps(selected['planned']), whole_span_pending_count=len(selected['masks']),
        native_image_sha256=event['image_sha256'], reviewer='ASSISTANT_IMAGE_AND_TEXT_REVIEW'))
    record = dict(image_id=row['image_id'], event_id=row['event_id'], candidate_id=cid, kind=event['kind'],
        review_outcome=assessment, first_candidate=first['step'], last_candidate=row['last'],
        first_absence_after_last=row['first_absent_after_last'], observation_count=row['observation_count'],
        intervals=json.dumps(row['episodes']), longest_contiguous=row['max_episode'],
        selected_step=selected['step'], active_block=selected['block'], pending=len(selected['masks']),
        selected_planned=json.dumps(selected['planned']), selected_actual=json.dumps(selected['actual_writes']),
        selected_whole_frame_writes=selected['all_writes'], selected_remaining_native_nfe=row['remaining_actual_after_selection'],
        candidate_first_mean_top1=first['mean_p'], candidate_first_mean_entropy=first['entropy'],
        candidate_first_mean_margin=first['margin'] if first['margin_available'] else 'MISSING',
        candidate_first_margin_positions=first['margin_available'],
        repeat_first_exact_virtual=event['first_repeated_sentence'],
        repeat_first_mean_top1=repeat.get('mean_p', 'MISSING'),
        repeat_first_mean_entropy=repeat.get('entropy', 'MISSING'),
        repeat_first_mean_margin=repeat.get('margin') if repeat.get('margin_available') else 'MISSING',
        repeat_first_margin_positions=repeat.get('margin_available', 0),
        repeat_first_actual=event['target_first_actual'], repeat_complete=event['target_complete'],
        transition_source_frame=disappear['step'], transition_total_writes=disappear['total'],
        transition_target_writes=disappear['target'], transition_reference_writes=disappear['reference'],
        transition_elsewhere_writes=disappear['elsewhere'], transition_fallback=disappear['fallback'],
        transition_writes=json.dumps(disappear['written_tokens'], ensure_ascii=False),
        transition_block_changed=disappear['block'] != disappear['next_block'],
        qualified_novel_fact_elsewhere=('PENDING_REVIEW' if assessment == 'QUALIFIED' else 'NOT_APPLICABLE'))
    timeline.append(record)
    if assessment == 'QUALIFIED':
        qualified.append(record)
    path = escape(os.path.relpath(image, here))
    esc = escape
    display_frames = [(frame, '较早候选') for frame in row['frames']]
    if repeat:
        display_frames.append((repeat, '首次完整终态句形'))
    frame_rows = []
    for frame, label in display_frames:
        stats = [f'{frame[key]:.3f}' if frame.get(key) is not None else 'MISSING'
                 for key in ('mean_p', 'entropy', 'margin')]
        cells = [frame['step'], label, frame['block'], len(frame['masks']),
                 len(frame['planned']), len(frame['actual_writes']), frame['all_writes'], *stats]
        frame_rows.append('<tr>' + ''.join(f'<td>{esc(str(value))}</td>' for value in cells) + '</tr>')
    frame_table = ''.join(frame_rows)
    html_sections.append(f"""<article><img src="{path}" loading="lazy" alt="COCO {row['image_id']}">
    <div><h2>{row['image_id']} · F{selected['step']}</h2>
    <p>{esc(event['kind'])} · {esc(assessment)} · <code>{cid}</code></p>
    <p><b>Virtual</b> {esc(selected['decoded'])}</p>
    <p><b>终态参照</b> {esc(event['reference_text'])}</p>
    <p><b>终态靶段</b> {esc(event['target_text'])}</p>
    <p>{esc(note['image_and_context_evidence'])}</p>
    <p>候选可见轮 {esc(str(row['episodes']))}，目标重复句首次完整可见 F{event['first_repeated_sentence']}，完整写入 F{event['target_complete']}。靶段位置 {esc(event['target_positions'])}。</p>
    <details><summary>预测与实际写入</summary><table>
    <thead><tr><th>F</th><th>观测</th><th>块</th><th>MASK</th><th>拟写</th><th>实写</th><th>全窗实写</th><th>Top-1 概率</th><th>熵</th><th>Margin</th></tr></thead>
    <tbody>{frame_table}</tbody></table></details>
    <details><summary>首次观测时的已提交内容</summary><pre>{esc(row['context_before_first'])}</pre></details>
    <details><summary>选定轮的已提交内容</summary><pre>{esc(row['context_before_selection'])}</pre></details>
    <details><summary>原生全文，仅供离线复核</summary><pre>{esc(row['native_text'])}</pre></details>
    </div></article>""")
table(here / 'semantic_review.csv', audits)
table(here / 'candidate_transition_timeline.csv', timeline)
table(here / 'qualified_fact_timeline.csv', qualified, list(timeline[0]))
(here / 'case_review.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>EXP31 图文审核</title><style>
body{max-width:1220px;margin:32px auto;padding:0 16px;font:16px system-ui;color:#14242f}
article{display:grid;grid-template-columns:minmax(180px,320px) 1fr;gap:24px;padding:24px 0;border-top:1px solid #aab7bf}
article img{width:100%;height:auto;max-height:470px;object-fit:contain}h2{margin:0;font-size:20px}
pre{white-space:pre-wrap;font:inherit} summary{cursor:pointer;padding:4px}
table{font-size:.85rem;border-collapse:collapse}td,th{padding:4px;border:1px solid #aab7bf}
@media(max-width:720px){article{grid-template-columns:1fr}} </style>
<h1>EXP31 历史候选图文审核</h1><p>助手复核。原图与归档 SHA 一致。Virtual 属于该轮未提交时的预测，终态仅用于事后复核。</p>
""" + '\n'.join(html_sections) + '</html>\n')

source_paths = [
    here.parent / 'EXP25-B' / 'event_timeline.csv',
    here.parent / 'EXP25-A' / 'evidence' / 'native_review_inputs.jsonl.gz',
    here.parent / 'EXP25-A' / 'sample_bank' / 'pure_semantic.jsonl',
    here.parent / 'EXP25-B' / 'evidence' / 'native_archive' / 'C6_history.json.gz',
]
manifest = dict(experiment='EXP31', model='LLaDA-V', dataset='COCO500', config='C6',
                L=256, B=32, S=256, threshold=.90, temperature=0, new_lm_forward=0,
                new_gpu_forward=0, exp31c='NOT_RUN', variants_screened=len(pool),
                coverage=summary,
                reviewed=dict(images=len({r['image_id'] for r in audits}), candidates=len(audits),
                              categories=dict(Counter(r['assessment'] for r in audits)),
                              qualified=len(qualified)),
                source_inputs={str(path.relative_to(here.parent)): file_sha(path) for path in source_paths})
(here / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(manifest['reviewed'], ensure_ascii=False))
