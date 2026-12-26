"""Read-only EXP34-A replay and descriptive statistics. No model execution."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.insert(0, str(REPORTS / 'EXP25-B'))
import replay as native

COCO, LLAVA = 'COCO500', 'LLaVA-Bench'
PERSISTENT = 'PERSISTENT_R3'
TRANSIENT = 'TRANSIENT_R3'
Q43 = '43'
METRICS = ('p_mean', 'p_delta_shared', 'p_delta_same_id', 'agreement', 'entropy_mean',
           'p_two_round_shared_min', 'planned_count', 'actual_count')
LLAVA_REVIEW = {
    '7': 'REDUNDANT_PROSE', '43': 'REDUNDANT_PROSE', '29': 'PRODUCT_QUOTE_FRAGMENT',
    '46': 'URL_FRAGMENT', '48': 'CODE_STRING', '55': 'DISTINCT_REFERENTS',
}


def avg(values):
    measured = [x for x in values if x is not None]
    return mean(measured) if measured else None


def csv_read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    path = HERE / path
    opener = gzip.open if path.suffix == '.gz' else open
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with opener(path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(val, ensure_ascii=False) if isinstance(val, (tuple, list, dict))
                             else 'MISSING' if val is None else val for key, val in row.items()})


def read_gzip_json(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def positions(row, field):
    return tuple(json.loads(row[field]))


def log_frame(steps, entropy, t, span, identity, position_writer, final_ids=None):
    f = steps[t - 1]
    previous = steps[t - 2] if t > 1 else None
    masks = [j for j in span if f.before[j] == native.MASK]
    plan = [j for j in masks if j in f.planned]
    writes = [j for j in masks if j in f.written]
    writable = [j for j in masks if j in f.eligible]
    entries = []
    for j in masks:
        shared = previous is not None and previous.before[j] == native.MASK
        cur_p = f.probability.get(j)
        prev_p = previous.probability.get(j) if shared else None
        same = f.virtual[j] == previous.virtual[j] if shared else None
        entry = dict(**identity, forward=t, position=j, virtual_id=f.virtual[j],
                     p_top1=cur_p, entropy=entropy[t - 1].get(j), same_mask_previous=shared,
                     previous_top1_id=previous.virtual[j] if shared else None,
                     previous_p_top1=prev_p, same_top1=same,
                     delta_p=cur_p - prev_p if cur_p is not None and prev_p is not None else None,
                     writable=j in f.eligible, planned=j in f.planned,
                     actual_id=f.written.get(j))
        if final_ids is not None:
            entry['matches_final_id_offline'] = f.virtual[j] == final_ids[j]
        position_writer.writerow({k: 'MISSING' if v is None else v for k, v in entry.items()})
        entries.append(entry)
    paired = [e for e in entries if e['delta_p'] is not None]
    prev_avg = avg(e['previous_p_top1'] for e in paired)
    curr_avg = avg(e['p_top1'] for e in paired)
    return dict(**identity, forward=t, block=f.block, masks=masks, n_mask=len(masks),
                prior_committed=len(span) - len(masks), writable_positions=writable,
                planned_positions=plan, actual_writes=[[j, f.written[j]] for j in writes],
                planned_count=len(plan), actual_count=len(writes), whole_planned=len(f.planned),
                whole_actual=len(f.written), whole_masks=f.before.count(native.MASK), fallback=f.fallback,
                p_mean=avg(e['p_top1'] for e in entries), n_p=sum(e['p_top1'] is not None for e in entries),
                entropy_mean=avg(e['entropy'] for e in entries),
                n_entropy=sum(e['entropy'] is not None for e in entries),
                n_shared=sum(e['same_mask_previous'] for e in entries), n_p_pairs=len(paired),
                n_same_top1=sum(e['same_top1'] is True for e in entries),
                agreement=avg(e['same_top1'] for e in entries),
                p_delta_shared=avg(e['delta_p'] for e in paired),
                p_delta_same_id=avg(e['delta_p'] for e in paired if e['same_top1']),
                p_shared_current_mean=curr_avg, p_shared_previous_mean=prev_avg,
                p_two_round_shared_min=min(prev_avg, curr_avg) if paired and len(paired) == len(masks) else None,
                write_mean_p=avg(f.probability.get(j) for j in writes))


def summary_at(rows, metrics=METRICS):
    result = dict(events=len(rows), images=len({r['image_id'] for r in rows}))
    for metric in metrics:
        z = [r for r in rows if r[metric] is not None]
        im = [mean(r[metric] for r in rr) for rr in grouped(z, lambda r: r['image_id']).values()]
        result.update({f'{metric}_events': len(z), f'{metric}_images': len(im),
                       f'{metric}_macro': avg(im), f'{metric}_image_median': median(im) if im else None})
    return result


def group_curves(joined):
    bins = defaultdict(list)
    landmarks = defaultdict(list)
    for c, frames in joined:
        first_write = c['coordinate_first_write']
        selected = [f for f in frames if f['virtual_hit']]
        onset = frames[0]
        strata = ['all'] + (['non_description'] if c['panel'] == LLAVA and c['category'] in ('conv', 'complex') else [])
        for population in strata:
            key = (c['panel'], population, c['outcome'])
            for f in selected:
                bins[(*key, 'onset_all_hits', f['offset_from_onset'])].append(f)
                if first_write and f['forward'] < first_write:
                    bins[(*key, 'strict_pre_first_hits', f['offset_from_onset'])].append(f)
                if first_write:
                    bins[(*key, 'relative_first_write_all_hits', f['forward'] - first_write)].append(f)
            # Fixed risk set through each horizon. No first-write frame, gaps, or later rounds enter.
            for horizon in (1, 2, 4, 8):
                prefix = frames[:horizon]
                if len(prefix) == horizon and first_write and all(
                        f['virtual_hit'] and f['forward'] < first_write for f in prefix):
                    for f in prefix:
                        bins[(*key, f'fixed_pre_first_{horizon}_frames', f['offset_from_onset'])].append(f)
            landmarks[(*key, 'onset_any')].append(onset)
            if first_write and onset['forward'] < first_write:
                landmarks[(*key, 'onset_strict_pre_first')].append(onset)
                if onset['writable_positions']:
                    landmarks[(*key, 'onset_strict_pre_first_writable')].append(onset)
            write = next((f for f in frames if f['forward'] == first_write), None)
            if write:
                landmarks[(*key, 'first_write_frame')].append(write)
            if c['coordinate_full_write'] is not None:
                full = next(f for f in frames if f['forward'] == c['coordinate_full_write'])
                landmarks[(*key, 'target_complete_frame')].append(full)
            if len(frames) >= 2:
                second = frames[1]
                if second['virtual_hit'] and first_write and second['forward'] < first_write:
                    landmarks[(*key, 'second_consecutive_pre_first')].append(second)
    return (
        [dict(panel=p, population=g, outcome=o, alignment=a, offset=t, **summary_at(rs))
         for (p, g, o, a, t), rs in sorted(bins.items())],
        [dict(panel=p, population=g, outcome=o, landmark=a, **summary_at(rs, (*METRICS, 'write_mean_p')))
         for (p, g, o, a), rs in sorted(landmarks.items())],
        [dict(panel=p, population=g, outcome=o, landmark=a, image_id=image,
              **{k:v for k,v in summary_at(rs, (*METRICS, 'write_mean_p')).items()
                 if k=='events' or k.endswith('_macro') or k.endswith('_events')})
         for (p, g, o, a), rs_ in sorted(landmarks.items())
         for image, rs in sorted(grouped(rs_, lambda r:r['image_id']).items())],
    )


def rules(joined):
    """Run first-match rules using only the candidate's current/historical frames.

    Outcome, first-write lead and image-level denominators are attached after the
    trigger step. For two rounds, both scores use the same still-MASK positions.
    """
    frontier, baselines = [], []
    for panel, examples in grouped(joined, lambda pair: pair[0]['panel']).items():
        total_p = sum(c['outcome'] == PERSISTENT for c, _ in examples)
        total_t = len(examples) - total_p
        all_images = {c['image_id'] for c, _ in examples}
        p_images = {c['image_id'] for c, _ in examples if c['outcome'] == PERSISTENT}
        t_images = {c['image_id'] for c, _ in examples if c['outcome'] == TRANSIENT}
        for mode in ('all_visible', 'current_writable'):
            # These gates have no confidence cutoff. The same score samples also
            # define the full observed range of confidence cutoffs for each gate.
            for length in (1, 2):
                scored = []
                for c, frames in examples:
                    hits = [f for f in frames if f['virtual_hit'] and f['consecutive'] >= length
                            and (mode == 'all_visible' or f['writable_positions'])]
                    key = 'p_mean' if length == 1 else 'p_two_round_shared_min'
                    options = [(f['forward'], f[key]) for f in hits if f[key] is not None]
                    scored.append((c, hits[0]['forward'] if hits else None, options))

                def summarize(pairs):
                    hit = [(c, t) for c, t in pairs if t is not None]
                    per_image = grouped(hit, lambda pair: pair[0]['image_id'])
                    early = [(c, t) for c, t in hit if c['outcome'] == PERSISTENT
                             and t < c['coordinate_first_write']]
                    same = [(c, t) for c, t in hit if c['outcome'] == PERSISTENT
                            and t == c['coordinate_first_write']]
                    early_transient = [c for c,t in hit if c['outcome'] == TRANSIENT
                                       and (c['coordinate_first_write'] is None or t < c['coordinate_first_write'])]
                    p = sum(c['outcome'] == PERSISTENT for c, _ in hit)
                    return dict(triggered=len(hit), persistent=p, transient=len(hit)-p,
                                all_candidate_images=len(all_images), persistent_images=len(p_images),
                                transient_images=len(t_images), triggered_images=len(per_image),
                                transient_triggered_images=len({c['image_id'] for c, _ in hit if c['outcome'] == TRANSIENT}),
                                precision=p/len(hit) if hit else None,
                                macro_precision=avg(mean(c['outcome'] == PERSISTENT for c, _ in rs) for rs in per_image.values()),
                                before_first=len(early), same_first=len(same), before_first_images=len({c['image_id'] for c, _ in early}),
                                transient_before_coordinate_first=len(early_transient),
                                transient_before_coordinate_first_images=len({c['image_id'] for c in early_transient}),
                                early_recall=len(early)/total_p, total_persistent=total_p, total_transient=total_t)

                base = dict(panel=panel, mode=mode, consecutive=length)
                baselines.append(dict(**base, **summarize((c,t) for c,t,_ in scored)))
                cutoffs = sorted({p for _, _, rs in scored for _, p in rs})
                for cutoff in cutoffs:
                    pairs = ((c, next((t for t,p in rs if p >= cutoff), None)) for c,_,rs in scored)
                    frontier.append(dict(**base, threshold=cutoff, **summarize(pairs)))
    return frontier, baselines


def native_threshold_audit(joined):
    """Use the existing generation threshold as a reference, not a chosen alarm."""
    data = []
    for (panel, outcome), examples in grouped(joined, lambda pair: (
            pair[0]['panel'], pair[0]['outcome'])).items():
        samples = []
        for c, frames in examples:
            first = c['coordinate_first_write']
            pre = [f for f in frames if f['virtual_hit'] and first is not None and f['forward'] < first]
            if pre:
                single = any(f['p_mean'] is not None and f['p_mean'] >= .90 for f in pre)
                consecutive = any(f['consecutive'] >= 2 and f['p_two_round_shared_min'] is not None
                                  and f['p_two_round_shared_min'] >= .90 for f in pre)
                on_first = pre[0]['p_mean'] is not None and pre[0]['p_mean'] >= .90
                samples.append((c['image_id'], on_first, single, consecutive))
        row = dict(panel=panel, outcome=outcome, n_prewrite=len(samples),
                   n_prewrite_images=len({s[0] for s in samples}))
        for k, field in enumerate(('onset', 'ever', 'two_consecutive'), 1):
            row[f'{field}_ge_native_point90_events'] = sum(s[k] for s in samples)
            row[f'{field}_ge_native_point90_images'] = len({s[0] for s in samples if s[k]})
        data.append(row)
    return data


def main():
    started = time.monotonic()
    inputs = {
        COCO: (native.HERE, 'event_timeline.csv', 'path_audit.csv'),
        LLAVA: (REPORTS / 'EXP33', 'r3_event_timeline.csv', 'question_results.csv'),
    }
    position_fields = ('panel image_id trajectory_id record_id forward position virtual_id p_top1 entropy '
                       'same_mask_previous previous_top1_id previous_p_top1 same_top1 delta_p writable '
                       'planned actual_id').split()
    archives, events, candidates, online_rows, retro_rows, joined = [], [], [], [], [], []
    native.initialize()
    with gzip.open(HERE/'online_position_frames.csv.gz', 'wt', newline='') as op, gzip.open(
            HERE/'retrospective_position_frames.csv.gz', 'wt', newline='') as rp:
        pos_online = csv.DictWriter(op, position_fields, restval='MISSING')
        pos_retro = csv.DictWriter(rp, [*position_fields, 'matches_final_id_offline'], restval='MISSING')
        for w in (pos_online, pos_retro):
            # Missing probabilities, previous MASK pairs and writes have separate flags.
            w.writeheader()
        for panel, (folder, event_file, audit_file) in inputs.items():
            audits = [r for r in csv_read(folder/audit_file) if r.get('config', 'C6') == 'C6']
            target_events = [r for r in csv_read(folder/event_file) if r['config'] == 'C6']
            labels = [r for r in native.read_jsonl(folder/'online_candidates.jsonl.gz') if r['config'] == 'C6']
            expected_n = (500, 408, 485) if panel == COCO else (60, 14, 18)
            assert (len(audits), len(target_events), len(labels)) == expected_n
            key = 'image_id' if panel == COCO else 'question_id'
            by_event = grouped(target_events, lambda r: str(r[key]))
            by_candidate = grouped(labels, lambda r: str(r[key]))
            historic = {str(r['image_id']): r for r in read_gzip_json(native.ARCHIVE/'C6_history.json.gz')} if panel == COCO else {}
            for idx, a in enumerate(audits, 1):
                traj = a[key]
                image = traj if panel == COCO else a['image']
                base = dict(panel=panel, image_id=image, trajectory_id=traj)
                review = 'NOT_FULLY_REVIEWED' if panel == COCO else LLAVA_REVIEW.get(traj, 'UNREVIEWED_ONLINE_CANDIDATE')
                if traj in historic:
                    raw = historic[traj]
                    actual_sha = raw['original_sha256']
                    file = native.ARCHIVE/'C6_history.json.gz'
                    sha_type = 'SEALED_LEGACY_EMBEDDED_ORIGINAL'
                else:
                    file = native.ARCHIVE/'paths'/'C6'/f'{traj}.json.gz' if panel == COCO else folder/a['trace_file']
                    raw = read_gzip_json(file)
                    actual_sha = checksum(file)
                    sha_type = 'RAW_GZIP_BYTES'
                assert actual_sha == a.get('source_sha256', a.get('trace_sha256'))
                config = 'block32_threshold_090' if traj in historic else 'C6'
                assert (raw['config'], raw['L'], raw['B'], raw['S'], raw['tau']) == (config, 256, 32, None, .90)
                assert str(raw[key]) == traj
                if panel == LLAVA:
                    assert raw['image'] == image and raw['extra_lm_forwards'] == 0
                native_frames = raw.get('frames', raw.get('trace'))
                frames = list(native.read_frames(raw))
                ent = [dict(zip(f['mask'], f['entropy'], strict=True)) if 'mask' in f else dict(f['entropy'])
                       for f in native_frames]
                generated, cache, times, _, bad = native.online_replay(frames)
                verdicts = { (tuple(x['positions']), tuple(x['signature'])): x for x in by_candidate[traj] }
                assert set(generated) == set(verdicts), (panel, traj, len(generated), len(verdicts))
                archives.append(dict(**base, category=a.get('category'), nfe=len(frames),
                                     source=str(file.relative_to(REPORTS)), verified_sha=actual_sha,
                                     sha_type=sha_type, n_online=len(generated), n_events=len(by_event[traj]),
                                     utf8_run_skipped_frames=bad))
                for i, (ck, c) in enumerate(generated.items(), 1):
                    expected = verdicts[ck]
                    assert c == {k:expected[k] for k in c}
                    ident = dict(**base, record_id=f'{panel}:{traj}:C{i:02}')
                    span = c['positions']
                    rows = []
                    observations = {v[0]: v for v in c['observations']}
                    onset = min(observations)
                    streak = seen = 0
                    overwritten = None
                    for t in range(onset, len(frames)+1):
                        f = frames[t-1]
                        if all(f.before[j] != native.MASK for j in span):
                            break
                        current = observations.get(t)
                        streak = streak+1 if current else 0
                        seen += bool(current)
                        row = log_frame(frames, ent, t, span, ident, pos_online)
                        if current:
                            masks,writable,plans = current[3:6]
                            assert (row['masks'],row['writable_positions'],row['planned_positions']) == (masks,writable,plans)
                            assert row['p_mean'] == current[7]
                            assert all(frames[t-1].before[p] != native.MASK for p in current[2])
                        previous_hit = bool(rows and rows[-1]['virtual_hit'])
                        if not current and previous_hit and overwritten is None:
                            overwritten = t
                        row.update(offset_from_onset=t-onset, virtual_hit=bool(current), consecutive=streak,
                                   cumulative_hit_rounds=seen, reference_positions=current[2] if current else None,
                                   plan_completes_candidate=current[6] if current else None)
                        rows.append(row)
                    assert seen == expected['n_steps']
                    mask_write_steps = [times[j] for j in span if j in times]
                    coord_first = min(mask_write_steps, default=None)
                    coord_full = max(mask_write_steps) if len(mask_write_steps) == len(span) else None
                    if expected['status'] == PERSISTENT:
                        assert (coord_first, coord_full) == (expected['target_first_write'], expected['target_complete'])
                    candidate = dict(**ident, outcome=expected['status'], category=a.get('category'),
                                     review_class=review if expected['status'] == PERSISTENT else 'NOT_A_TERMINAL_R3',
                                     target_text=c['target_text'], positions=span, signature=c['signature'],
                                     first_online=onset, last_online=expected['last'], n_hit_frames=seen,
                                     episodes=expected['episodes'], first_gap_with_mask=overwritten,
                                     first_writable=expected['first_writable'],
                                     coordinate_first_write=coord_first, coordinate_full_write=coord_full,
                                     n_written_positions=len(mask_write_steps),
                                     n_prewrite_hits=sum(r['virtual_hit'] and r['forward'] < coord_first
                                                         for r in rows) if coord_first is not None else None)
                    joined.append((candidate, rows))
                    candidates.append(candidate)
                    online_rows.extend(rows)
                for i, e in enumerate(by_event[traj], 1):
                    ident = dict(**base, record_id=f'{panel}:{traj}:R{i:02}')
                    assert e['trace_sha256'] == actual_sha
                    span, ref = (positions(e, field) for field in ('target_positions','reference_positions'))
                    first, complete = min(times[j] for j in span), max(times[j] for j in span)
                    assert (first, complete) == (int(e['first_actual']),int(e['target_complete']))
                    onset = int(e['first_complete_virtual'])
                    c_key = (span, tuple(e['signature'].split()))
                    c_record = generated.get(c_key)
                    first_online = c_record['observations'][0][0] if c_record else None
                    assert first_online == int(e['first_online_match'])
                    hit_steps = [t for t in range(1, complete+1) if any(
                        s.key == c_key for s in cache[tuple(frames[t-1].virtual)][0])]
                    assert hit_steps[0] == onset
                    hit_set = set(hit_steps)
                    streak = seen = 0
                    for t in range(onset, complete+1):
                        row = log_frame(frames, ent, t, span, ident, pos_retro, raw['ids'])
                        hit = t in hit_set
                        seen += hit
                        streak = streak + 1 if hit else 0
                        row.update(offset_from_onset=t-onset, offset_from_first_write=t-first,
                                   virtual_hit=hit, consecutive=streak, cumulative_hit_rounds=seen,
                                   reference_complete_before=max(times[j] for j in ref) < t,
                                   phase=('PRE_FIRST_WRITE' if t < first else
                                          'FIRST_AND_FULL_WRITE' if t==first==complete else
                                          'FIRST_WRITE' if t == first else
                                          'FULL_WRITE' if t == complete else 'PARTIALLY_WRITTEN'))
                        retro_rows.append(row)
                    events.append(dict(**ident, review_class=review, category=a.get('category'),
                                       reference_text=e['reference_text'], target_text=e['target_text'],
                                       reference_positions=ref, positions=span, signature=e['signature'],
                                       first_virtual=onset, first_online=first_online,
                                       first_actual=first, complete=complete,
                                       prewrite_r3_frames=sum(t<first for t in hit_steps),
                                       actual_write_counts=[len(set(span)&frames[t-1].written.keys()) for t in range(first,complete+1)]))
                if idx % 100 == 0 or idx == len(audits):
                    print(panel, idx, 'validated trajectories', flush=True)
    assert len(events) == 422 and len(candidates) == 503
    for name, rows in [('archive_validation.csv', archives),('retrospective_events.csv', events),
                       ('candidate_outcomes.csv', candidates), ('online_candidate_frames.csv.gz', online_rows),
                       ('retrospective_event_frames.csv.gz', retro_rows)]:
        csv_write(name, rows)

    curves, landmarks, image_landmarks = group_curves(joined)
    csv_write('confidence_curves.csv', curves)
    csv_write('landmarks.csv', landmarks)
    csv_write('image_landmarks.csv', image_landmarks)
    csv_write('prewrite_native_threshold_reference.csv', native_threshold_audit(joined))
    frontier, baseline = rules(joined)
    csv_write('trigger_empirical_frontier.csv.gz', frontier)
    csv_write('trigger_baselines.csv', baseline)
    q43e = next(e for e in events if e['trajectory_id']==Q43 and e['panel']==LLAVA
                and e['target_text'].startswith('The rabbit'))
    csv_write('Q43_F111_F116_frames.csv', [r for r in retro_rows if r['record_id']==q43e['record_id']
                                          and 111<=r['forward']<=116])
    with gzip.open(HERE/'retrospective_position_frames.csv.gz', 'rt') as stream:
        csv_write('Q43_F111_F116_positions.csv', [r for r in csv.DictReader(stream)
                  if r['record_id']==q43e['record_id'] and 111<=int(r['forward'])<=116])
    info = dict(paths=len(archives), events=len(events), candidates=len(candidates),
                online_frames=len(online_rows), retrospective_frames=len(retro_rows),
                inputs={p: {n: checksum(folder/n) for n in (ev, au, 'online_candidates.jsonl.gz')}
                        for p,(folder,ev,au) in inputs.items()},
                legacy_container_sha256=checksum(native.ARCHIVE/'C6_history.json.gz'),
                tokenizer_sha256=checksum(native.TOKENIZER), gpu_forward=0, intervention_count=0,
                elapsed_seconds=round(time.monotonic()-started, 2))
    (HERE/'manifest.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k!='inputs'}), flush=True)


if __name__ == '__main__':
    main()
