"""Aggregate the replay and build a visual audit without model calls."""
from collections import Counter, defaultdict
import csv
import gzip
from html import escape
import json
from random import Random
from statistics import mean, median
from pathlib import Path

from replay import HERE, TOKENIZER, read_jsonl, tables

COLUMNS = ('C6', 'C7')
LABEL = {'C6': 'TH0.90', 'C7': 'TH0.80'}
VIEWS = dict(first_raw_id_virtual='事后原 Token IDs 命中',
             first_complete_virtual='事后完整 Virtual 句',
             first_virtual_after_ref='事后完整 Virtual 句，且参考已提交',
             first_online_match='正向候选，匹配终态目标',
             first_online_same_reference='正向候选，参考和目标均匹配')


def images(rows):
    return len({x['image_id'] for x in rows})


def ratio(n, d):
    return f'{n}/{d}（{n/d:.1%}）' if d else '—'


def by_config(rows, config):
    return [x for x in rows if x['config'] == config]


def mean_diff(rows):
    groups = defaultdict(list)
    for i, value in rows:
        groups[i].append(value)
    values = [mean(x) for x in groups.values()]
    if len(values) < 2:
        return len(values), mean(values) if values else None, None, None
    rnd = Random(250901)
    samples = sorted(mean(rnd.choices(values, k=len(values))) for _ in range(3000))
    return len(values), mean(values), samples[74], samples[2924]


def lead_rows(events):
    result = []
    for config in COLUMNS:
        valid = by_config(events, config)
        for view in VIEWS:
            for basis in ('first_actual', 'target_complete'):
                visible = [x for x in valid if x.get(view) is not None]
                gaps = [(x, x[basis]-x[view]) for x in visible]
                row = dict(config=config, view=view, compared_to=basis, denominator=len(valid),
                           images=images(valid), observed=len(visible), missing=len(valid)-len(visible),
                           same_round=sum(gap==0 for _,gap in gaps), later=sum(gap<0 for _,gap in gaps),
                           median_lead=median([gap for _,gap in gaps]) if gaps else None)
                for k in (1,2,4,8):
                    early = [x for x,gap in gaps if gap >= k]
                    row[f'lead_ge_{k}'] = len(early)
                    row[f'images_lead_ge_{k}'] = images(early)
                    row[f'share_ge_{k}'] = len(early)/len(valid) if valid else None
                result.append(row)
    return result


def audit_timing(event, frames):
    first = event['first_complete_virtual']
    if first is None:
        return {}
    onset = frames[first-1]
    parallel = event['first_target_parallel']
    later_parallel = event['first_target_parallel_on_or_after_virtual']
    chosen = [] if later_parallel is None else [
        r[2] for r in frames[later_parallel-1]['target_candidates_p_top1']
        if r[0] in {p for p,_ in frames[later_parallel-1]['actual_writes']}]
    seen = {p: prob for p, _, prob, same in onset['target_candidates_p_top1'] if same and prob is not None}
    pairs = []
    for frame in frames[first-1:]:
        scores = {r[0]:r[2] for r in frame['target_candidates_p_top1'] if r[2] is not None}
        for pos,_ in frame['actual_writes']:
            if pos in seen and pos in scores:
                pairs.append((seen[pos], scores[pos]))
    return dict(config=event['config'], image_id=event['image_id'],
        target_char_start=event['target_char_start'],
        virtual_first_mask_top1=onset['mean_mask_top1'],
        virtual_before_first_actual=first<event['first_actual'],
        virtual_before_first_actual_and_writable=first<event['first_actual'] and bool(event['virtual_writable_count']),
        virtual_before_full_and_writable=first<event['target_complete'] and bool(event['virtual_writable_count']),
        virtual_before_full_and_planned=first<event['target_complete'] and bool(onset['planned']),
        first_parallel_minus_virtual=(parallel-first if parallel else None),
        first_parallel_on_or_after_minus_virtual=(later_parallel-first if later_parallel else None),
        parallel_at_or_after_virtual=later_parallel is not None,
        parallel_at_or_after_all_target_p90=(all(p >= .9 for p in chosen) if chosen and None not in chosen else None),
        first_virtual_already_partial=(event['first_actual']<first),
        same_id_confidence_pairs=len(pairs),
        same_id_mean_p_at_virtual=mean(a for a,_ in pairs) if pairs else None,
        same_id_mean_p_at_write=mean(b for _,b in pairs) if pairs else None,
        same_id_mean_p_gain=mean(b-a for a,b in pairs) if pairs else None)


def update_online_summary(candidates, pathlist):
    output = []
    for config in COLUMNS:
        rows = by_config(candidates, config)
        trajectories = by_config(pathlist, config)
        neg = {x['image_id'] for x in trajectories if not x['has_formal_R3']}
        for arm, group in [('ALL', rows), ('PERSISTENT_R3',[x for x in rows if x['status']=='PERSISTENT_R3']),
                           ('TRANSIENT_R3',[x for x in rows if x['status']=='TRANSIENT_R3']),
                           ('OTHER',[x for x in rows if x['status'] not in ('PERSISTENT_R3','TRANSIENT_R3')])]:
            prefirst = [x for x in group if x['target_first_write'] is not None and x['first']<x['target_first_write']]
            beforecomplete = [x for x in group if x['target_complete'] is not None and x['first']<x['target_complete']]
            beforecomplete_writable = [x for x in beforecomplete if x['first_writable'] is not None and x['first_writable']<x['target_complete']]
            output.append(dict(config=config, status=arm, images=images(group), candidates=len(group),
                one_frame=sum(x['n_steps']==1 for x in group), interrupted=sum(len(x['episodes'])>1 for x in group),
                natural_disappearances_before_end=sum(bool(x['disappearance_before_run_end']) for x in group),
                median_observed_frames=median(x['n_steps'] for x in group) if group else None,
                first_writable_present=sum(bool(x['observations'][0][4]) for x in group),
                ever_writable=sum(x['first_writable'] is not None for x in group),
                ever_planned_touch=sum(x['first_planned_touch'] is not None for x in group),
                ever_planned_completion=sum(x['first_planned_complete'] is not None for x in group),
                no_onset_mask_id_retained=sum(not any(t[3] for t in x['onset_mask_actual_writes']) for x in group),
                at_least_one_onset_mask_id_retained=sum(any(t[3] for t in x['onset_mask_actual_writes']) for x in group),
                before_first_actual=len(prefirst), before_first_actual_images=images(prefirst),
                before_full_actual=len(beforecomplete), before_full_actual_images=images(beforecomplete),
                before_full_with_writable=len(beforecomplete_writable),
                before_full_with_writable_images=images(beforecomplete_writable),
                no_final_r3_images=len(neg), no_final_r3_images_with_warning=len(neg & {x['image_id'] for x in group})))
    return output


def paired_tables(events):
    groups = defaultdict(dict)
    for event in events:
        key = (event['image_id'], event['signature'], tuple(event['reference_positions']), tuple(event['target_positions']))
        assert event['config'] not in groups[key]
        groups[key][event['config']] = event
    records = []
    metrics = ('nfe','first_complete_virtual','first_online_match','first_actual','target_complete',
               'virtual_remaining_nfe','virtual_remaining_in_block_nfe','virtual_writable_count',
               'first_target_parallel','mean_write_prob')
    for key, values in groups.items():
        if len(values) != 2:
            continue
        a,b = [values[c] for c in COLUMNS]
        row = dict(image_id=key[0], signature=key[1], reference_positions=key[2], target_positions=key[3])
        values = {field: (a[field],b[field]) for field in metrics}
        for end in ('first_actual','target_complete'):
            values['online_lead_to_'+end] = (a[end]-a['first_online_match'] if a['first_online_match'] is not None else None,
                                             b[end]-b['first_online_match'] if b['first_online_match'] is not None else None)
        for key,(x,y) in values.items():
            row.update({key+'_090':x,key+'_080':y,key+'_delta_080_minus_090': y-x if x is not None and y is not None else None})
        records.append(row)
    stats = []
    for name in (*metrics,'online_lead_to_first_actual','online_lead_to_target_complete'):
        valid = [x for x in records if x[name+'_delta_080_minus_090'] is not None]
        n,delta,lo,hi = mean_diff((x['image_id'],x[name+'_delta_080_minus_090']) for x in valid)
        stats.append(dict(metric=name, events=len(valid), images=n, paired_delta_080_minus_090=delta, ci_lo=lo, ci_hi=hi))
    return records,stats


def example_selection(events, timing, online):
    witness = [x for x in events if x['image_id']==397063 and x['target_complete']==(132 if x['config']=='C6' else 106)]
    early = max((x for x in by_config(events,'C6') if not x['virtual_writable_count']),
                key=lambda x:x['first_actual']-x['first_online_match'])
    writable = max((x for x in by_config(events,'C6') if x['virtual_writable_count'] and x['image_id']!=early['image_id']),
                   key=lambda x:x['target_complete']-x['first_online_match'])
    same = next(x for x in by_config(events,'C6') if x['first_online_match']==x['target_complete'])
    picked = {(x['config'],x['image_id'],x['target_char_start']):label for label,x in [
        *[(f'背景虚化句 · {LABEL[x["config"]]}',x) for x in witness],
        ('提前出现，目标块尚未开放',early),('提前出现，当前块可写',writable),('完成轮才出现',same)]}
    transient = max((x for x in by_config(online,'C6') if x['status']=='TRANSIENT_R3'),
                    key=lambda x:(x['n_steps'], len(x['episodes'])))
    return picked, transient


def write_html(picked, timelines, transient):
    head = '''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>EXP25-B · R3 形成轨迹</title><style>
body{font:16px system-ui;max-width:76rem;margin:2rem auto;padding:0 1.25rem;color:#142333}
header,section{margin:1.5rem 0} section{border:1px solid #dce5ed;border-radius:.65rem;padding:1rem}
img{max-height:220px;max-width:90%} img,blockquote{margin:0.6rem 0;display:block}
blockquote{border-left:3px solid #7d9caf;padding-left:.7rem}
table{border-collapse:collapse;white-space:nowrap}td,th{padding:.35rem;border:1px solid #dce5ed;text-align:center}
.scroll{overflow-x:auto}.highlight{background:#fff0c3}.blank{background:#eee}
small{color:#4b5e67}summary{cursor:pointer}a{color:#17628a}strong{color:#133956}
</style><h1>EXP25-B · R3 形成轨迹</h1>
<p>F 表示原生 Forward。单元格为该轮仍为 MASK 的当前 Top-1 概率，边框为当轮实际写入。◆ 表示轮前已经提交。单元格位置为正文零基 Token 坐标。</p>'''
    parts = [head]
    example_rows = []
    for key,title in picked.items():
        item = timelines[key]
        event,frames = item['event'], item['frames']
        i = event['image_id']
        tag = LABEL[event['config']]
        src = f'../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg'
        ms = {'参考完成':event['reference_complete'],'首次完整 Virtual':event['first_complete_virtual'],
              '正向首次':event['first_online_match'],'首次计划和实写':event['first_actual'],
              '首次并行写入':event['first_target_parallel'],'目标完成':event['target_complete']}
        parts.append(f'<section><h2>{escape(title)} · {tag} · {i}</h2><img loading="lazy" src="{src}" alt="原图 {i}">'
                     f'<blockquote>{escape(event["reference_text"])}</blockquote>'
                     f'<blockquote>{escape(event["target_text"])}</blockquote>')
        parts.append('<p>'+' · '.join(f'{name} F{value}' for name,value in ms.items() if value is not None)+'</p>')
        selected = set()
        for value in ms.values():
            if value is not None:
                selected.update(range(max(1,value-1),value+2))
        parts.append('<div class="scroll"><table><tr><th>F</th><th>活动块</th><th>目标 MASK</th><th>可写</th><th>计划 / 实写</th>'
                     +''.join(f'<th>{p}</th>' for p in event['target_positions'])+'</tr>')
        for row in frames:
            f = row['step']
            if f not in selected:
                continue
            top = {p:(token,prob,same) for p,token,prob,same in row['target_candidates_p_top1']}
            writes = {p for p,_ in row['actual_writes']}
            cells = []
            for p in event['target_positions']:
                if p not in top:
                    cells.append('<td class="blank">◆</td>')
                    continue
                token,prob,same = top[p]
                shade = f'background:rgba(40,126,164,{.68*prob:.3f});' if prob is not None else ''
                border = 'outline:2px solid #19836e;outline-offset:-2px;' if p in writes else ''
                cells.append(f'<td style="{shade}{border}" title="ID {token} · {"与终态一致" if same else "与终态不同"}">'
                             + (f'{prob:.2f}' if prob is not None else '缺测')+'</td>')
            parts.append(f'<tr{" class=highlight" if f in ms.values() else ""}><th>{f}</th><td>{row["active_block"]}</td>'
                         f'<td>{row["mask_count"]}</td><td>{len(row["eligible"])}</td>'
                         f'<td>{len(row["planned"])} / {len(writes)}</td>'+''.join(cells)+'</tr>')
        parts.append('</table></div></section>')
        example_rows.append(dict(case=title,config=event['config'],image_id=i,target=event['target_text'],**ms))
    i = transient['image_id']
    src = f'../EXP24/EXP-B-Frozen-COCO500/images/COCO_val2014_{i:012d}.jpg'
    parts.append(f'<section><h2>自然消失的在线候选 · TH0.90 · {i}</h2><img loading="lazy" src="{src}" alt="原图 {i}">'
                 f'<blockquote>{escape(transient["target_text"])}</blockquote>'
                 f'<p>连续出现区间 {escape(str(transient["episodes"]))}。'
                 f'终点对应位置未形成该 R3。首帧仍为 MASK 的位置中，有 '
                 f'{sum(r[3] for r in transient["onset_mask_actual_writes"])} 个最终写入当时预测的 ID。</p></section>')
    parts.append('<p><a href="EXP25_B_REPORT.md">报告</a> · <a href="event_timeline.csv">事件时间线</a> · '
                 '<a href="event_frames.jsonl.gz">完整逐轮记录</a></p></html>')
    (HERE/'case_review.html').write_text('\n'.join(parts))
    tables(HERE/'representative_cases.csv', example_rows)


def main():
    def read_table(name):
        with (HERE/name).open() as f:
            return list(csv.DictReader(f))

    paths = read_table('path_audit.csv')
    for p in paths:
        p['image_id'] = int(p['image_id'])
        p['has_formal_R3'] = p['has_formal_R3']=='True'
    candidate = read_jsonl(HERE/'online_candidates.jsonl.gz')
    entries = read_jsonl(HERE/'event_frames.jsonl.gz')
    events = [x['event'] for x in entries]
    assert len({(x['config'],x['image_id']) for x in paths}) == len(paths) == 1000
    assert sum(int(x['final_R3_events']) for x in paths) == len(read_table('event_timeline.csv')) == 811
    for config in COLUMNS:
        assert len(by_config(paths,config)) == 500
    leads = lead_rows(events)
    summary_online = update_online_summary(candidate, paths)
    timing = [audit_timing(x['event'],x['frames']) for x in entries]
    paired, paired_stats = paired_tables(events)
    tables(HERE/'lead_time.csv',leads)
    tables(HERE/'online_summary.csv',summary_online)
    tables(HERE/'confidence_and_parallel_timing.csv',timing)
    tables(HERE/'paired_events.csv',paired)
    tables(HERE/'paired_metrics.csv',paired_stats)
    picked, transient = example_selection(events,timing,candidate)
    write_html(picked,{(x['config'],x['image_id'],x['target_char_start']):t
               for t in entries for x in (t['event'],) if (x['config'],x['image_id'],x['target_char_start']) in picked},transient)
    print(json.dumps(dict(mapped=len(events), online_candidates=len(candidate),
                          paired_events=len(paired), paired_images=images(paired)),ensure_ascii=False))


if __name__=='__main__':
    main()
