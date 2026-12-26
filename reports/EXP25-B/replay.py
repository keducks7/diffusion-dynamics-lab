"""EXP25-B CPU replay of the two sealed EXP24 panels."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time

HERE = Path(__file__).resolve().parent
EXP25A = HERE.parent / 'EXP25-A'
ARCHIVE = HERE / 'evidence/native_archive'
TOKENIZER = Path(os.environ.get("PR0_TOKENIZER_PATH", HERE.parents[1] / 'server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json'))
sys.path.insert(0, str(HERE.parent / 'EXP24'))
from threshold500 import EOT, MASK, END, FRAGMENT, WORD

VOCAB_BYTES = {}
TOK = None


def initialize():
    from tokenizers import Tokenizer
    global VOCAB_BYTES, TOK
    data = json.loads(TOKENIZER.read_text())
    assert data['decoder']['type'] == 'ByteLevel'
    # ByteLevel maps printable bytes to themselves and the others to codepoints from 256.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {chr(b): b for b in direct}
    alphabet.update({chr(256 + n): b for n, b in enumerate(sorted(set(range(256)) - direct))})
    VOCAB_BYTES = {i: bytes(alphabet[c] for c in token)
                   for token, i in data['model']['vocab'].items()}
    assert not set(VOCAB_BYTES).intersection(a['id'] for a in data['added_tokens'])
    TOK = Tokenizer.from_file(str(TOKENIZER))


@dataclass(frozen=True)
class Sentence:
    positions: tuple
    signature: tuple
    text: str
    chars: tuple
    boundary: tuple

    @property
    def key(self):
        return (self.positions, self.signature)


def parse(ids):
    """Recover exact byte spans from current IDs without re-encoding them."""
    findings = []
    skipped_runs = 0
    start = 0
    # A predicted or committed EOT ends this Virtual view. Other specials are gaps.
    stop = ids.index(EOT) if EOT in ids else len(ids)
    for end in range(stop + 1):
        if end != stop and ids[end] in VOCAB_BYTES:
            continue
        if end > start:
            parts = [VOCAB_BYTES[ids[p]] for p in range(start, end)]
            raw = b''.join(parts)
            try:
                text = raw.decode('utf-8', 'strict')
            except UnicodeError:
                skipped_runs += 1
                start = end + 1
                continue
            byte_ends = []
            offset = 0
            for part in parts:
                offset += len(part)
                byte_ends.append(offset)
            byte_starts = [0] + byte_ends[:-1]
            if text.isascii():
                char_offsets = range(len(text) + 1)
            else:
                char_offsets = [0]
                for char in text:
                    char_offsets.append(char_offsets[-1] + len(char.encode('utf-8')))

            def positions(lo, hi):
                return tuple(range(start + bisect_right(byte_ends, char_offsets[lo]),
                                   start + bisect_left(byte_starts, char_offsets[hi])))

            for m in FRAGMENT.finditer(text):
                terminal = END.match(text, m.end())
                if terminal is None or (len(terminal[0]) >= 3 and set(terminal[0]) == {'.'}):
                    continue
                if start > 0 and m.start() == 0:
                    continue  # A gap cannot establish a left sentence boundary.
                words = tuple(w.casefold() for w in WORD.findall(m[0]))
                if len(words) < 4:
                    continue
                lo, hi = m.start(), terminal.end()
                boundary = positions(lo - 1, lo) if lo else ()
                coords = positions(lo, hi)
                findings.append(Sentence(coords, words, text[lo:hi].strip(), (lo, hi), boundary))
        start = end + 1
    return findings, skipped_runs


@dataclass
class Frame:
    step: int
    block: int
    before: list
    virtual: list
    planned: set
    written: dict
    eligible: set
    probability: dict
    fallback: bool


def read_frames(path):
    native = path.get('frames', path.get('trace'))
    assert len(native) == path['nfe']
    previous = [MASK] * 256
    for step, raw in enumerate(native, 1):
        assert raw.get('t', raw.get('forward')) == step
        b = raw.get('block', raw.get('block_start'))
        before, virtual, after = raw['before'], raw['virtual'], raw['after']
        assert len(before) == len(after) == len(virtual) == 256 and before == previous
        masks = [j for j, value in enumerate(before) if value == MASK]
        if 'mask' in raw:
            assert raw['mask'] == masks
            scores = dict(zip(masks, raw['p'], strict=True))
        else:
            scores = dict(raw['p'])
            assert scores.keys() <= set(masks)
        plan = set(raw.get('plan', raw.get('selected')))
        writes = dict(raw['writes'])
        eligible = set(raw['eligible'])
        assert all(b <= j < b + 32 and before[j] == MASK for j in eligible)
        assert plan == set(writes) and plan <= eligible and len(writes) == len(raw['writes'])
        assert all(virtual[j] == value for j, value in writes.items())
        assert all(after[j] == writes.get(j, value) and (value == MASK or virtual[j] == value)
                   for j, value in enumerate(before))
        assert not raw['fallback'] or len(writes) == 1
        previous = after
        yield Frame(step, b // 32, before, virtual, plan, writes, eligible, scores, raw['fallback'])
    assert previous[:len(path['ids'])] == path['ids']


def endpoint(path):
    ids = path['ids']
    # Formal text must match the native decoder, not a guessed coordinate range.
    plain = all(i in VOCAB_BYTES for i in ids)
    if not plain:
        return None, 'SPECIAL_IN_BODY'
    try:
        decoded = b''.join(VOCAB_BYTES[i] for i in ids).decode('utf-8', 'strict')
    except UnicodeError:
        return None, 'INVALID_BODY_UTF8'
    if decoded != path['text'] or TOK.decode(ids, skip_special_tokens=False) != decoded:
        return None, 'BODY_TEXT_DECODE_MISMATCH'
    return parse(ids)[0], 'VERIFIED_BYTE_OFFSETS'


def memberships(sent):
    return set(sent.positions) | set(sent.boundary)


def online_replay(frames):
    """Causal pass. Takes no final output, final spans, or final NFE as input."""
    records = {}
    parsed_cache = {}
    first_write = {}
    write_ids = {}
    number_bad_utf8 = 0
    for f in frames:
        key = tuple(f.virtual)
        if key not in parsed_cache:
            parsed_cache[key] = parse(f.virtual)
        sentences, bad = parsed_cache[key]
        number_bad_utf8 += bool(bad)
        committed_by_signature = defaultdict(list)
        predicted = []
        for sent in sentences:
            if all(f.before[p] != MASK for p in memberships(sent)):
                committed_by_signature[sent.signature].append(sent)
            elif any(f.before[p] == MASK for p in sent.positions):
                predicted.append(sent)
        for target in predicted:
            refs = [ref for ref in committed_by_signature.get(target.signature, ())
                    if not set(ref.positions).intersection(target.positions)]
            if not refs:
                continue
            ref = min(refs, key=lambda s: (max(first_write[p] for p in s.positions), s.positions[0]))
            masks = {p for p in target.positions if f.before[p] == MASK}
            eligible = masks & f.eligible
            planned = masks & f.planned
            planned_forms = bool(planned) and all(f.before[p] != MASK or p in f.planned
                                                  for p in memberships(target))
            score = [f.probability[p] for p in masks if p in f.probability]
            r = records.setdefault(target.key, dict(positions=list(target.positions),
                signature=list(target.signature), target_text=target.text,
                first_virtual_ids=[f.virtual[p] for p in target.positions], observations=[]))
            # [step, block, reference positions, target MASK positions, writable, planned,
            #  planned completion, mean current Top-1 on target MASK, whole-frame writes]
            r['observations'].append([f.step, f.block, list(ref.positions), sorted(masks),
                                      sorted(eligible), sorted(planned), planned_forms,
                                      mean(score) if score else None, len(f.written)])
        for p, token in f.written.items():
            assert p not in first_write
            first_write[p] = f.step
            write_ids[p] = token
    return records, parsed_cache, first_write, write_ids, number_bad_utf8


def evaluate_online(records, end_sents, first_write, write_ids, nfe, config, image_id):
    # Endpoint attachment is a separate, offline pass over already emitted candidates.
    all_sents = {s.key: s for s in end_sents or []}
    groups = Counter(s.signature for s in end_sents or [])
    output = []
    for key, c in records.items():
        obs = c['observations']
        steps = [x[0] for x in obs]
        episodes = [[steps[0], steps[0]]]
        for step in steps[1:]:
            if step == episodes[-1][1] + 1:
                episodes[-1][1] = step
            else:
                episodes.append([step, step])
        matched = all_sents.get(key)
        if end_sents is None:
            verdict = 'UNJUDGEABLE_FINAL_ALIGNMENT'
        elif matched and groups[matched.signature] > 1:
            verdict = 'PERSISTENT_R3'
        elif matched:
            verdict = 'TARGET_RETAINED_NO_R3'
        else:
            verdict = 'TRANSIENT_R3'
        target_first = min(first_write[p] for p in matched.positions) if matched else None
        target_complete = max(first_write[p] for p in matched.positions) if matched else None
        onset_masks = set(obs[0][3])
        onset_writes = [[pos, first_write[pos], write_ids[pos], token == write_ids[pos]]
                        for pos, token in zip(c['positions'], c['first_virtual_ids'])
                        if pos in onset_masks and pos in write_ids]

        def first_if(index):
            return next((x[0] for x in obs if x[index]), None)

        output.append(dict(config=config, image_id=image_id, **c, status=verdict,
            first=steps[0], last=steps[-1], n_steps=len(steps), episodes=episodes,
            first_absent_after_first=(episodes[0][1] + 1 if episodes[0][1] < nfe else None),
            disappearance_before_run_end=(steps[-1] < nfe if verdict != 'PERSISTENT_R3' else None),
            first_writable=first_if(4), first_planned_touch=first_if(5), first_planned_complete=first_if(6),
            onset_mask_actual_writes=onset_writes,
            target_first_write=target_first, target_complete=target_complete))
    return output


def views_of_frame(f, cache):
    return cache[tuple(f.virtual)][0]


def retro_event(event, end_sents, frames, cache, times, online, ids):
    ref_exp, tar_exp = event['reference'], event['target']
    truth = {s.chars: s for s in end_sents or []}
    ref, tar = truth.get(tuple(ref_exp['chars'])), truth.get(tuple(tar_exp['chars']))
    base = dict(config=event['config'], image_id=event['image_id'],
        trace_file=event['trace_file'], trace_sha256=event['trace_sha256'],
        reference_text=ref_exp['text'], target_text=tar_exp['text'],
        reference_char_start=ref_exp['chars'][0], target_char_start=tar_exp['chars'][0])
    if ref is None or tar is None or ref.signature != tar.signature:
        return dict(base, mapping='MISSING_VALID_COORDINATES'), []
    rp, tp = set(ref.positions), set(tar.positions)
    # Leading whitespace carried in a Token may also belong to the preceding delimiter.
    # A shared lexical token between the two sentence spans invalidates the pair.
    if rp & tp or (rp | tp) - times.keys():
        return dict(base, mapping='OVERLAP_OR_MISSING_WRITE'), []
    for old, new in ((ref_exp, ref), (tar_exp, tar)):
        if old['token_positions'] is not None:
            assert tuple(old['token_positions']) == new.positions, (base, old, new)
    mapping = 'EXP25A_COORDINATES' if ref_exp['token_positions'] and tar_exp['token_positions'] else 'BYTE_OFFSET_RECOVERED'
    complete = max(times[p] for p in tp)
    start = min(times[p] for p in tp)
    ref_complete = max(times[p] for p in rp)
    nfe = len(frames)
    first_raw = first_virtual = first_after_ref = first_plan = first_parallel = None
    first_virtual_frame = first_after_ref_frame = None
    timeline = []
    for f in frames[:complete]:
        masks = sorted(p for p in tp if f.before[p] == MASK)
        hit = next((s for s in views_of_frame(f, cache) if s.key == tar.key), None)
        exact = all(f.virtual[p] == ids[p] for p in tp)
        planned = sorted(tp & f.planned)
        written = sorted(tp & f.written.keys())
        if planned and first_plan is None:
            first_plan = f.step
        if len(written) >= 2 and first_parallel is None:
            first_parallel = f.step
        if exact and first_raw is None:
            first_raw = f.step
        if hit and first_virtual is None:
            first_virtual = f.step
            first_virtual_frame = (f, masks, planned)
        if hit and f.step > ref_complete and first_after_ref is None:
            first_after_ref = f.step
            first_after_ref_frame = (f, masks, planned)
        estimates = [[p, f.virtual[p], f.probability.get(p), f.virtual[p] == ids[p]] for p in masks]
        target_p = [r[2] for r in estimates if r[2] is not None]
        actual_p = [f.probability[p] for p in written if p in f.probability]
        timeline.append(dict(step=f.step, active_block=f.block, masks=masks, mask_count=len(masks),
            full_window_mask_count=f.before.count(MASK), eligible=sorted(tp & f.eligible), planned=planned,
            actual_writes=[[p, f.written[p]] for p in written], whole_forward_writes=len(f.written),
            target_candidates_p_top1=estimates, mean_mask_top1=mean(target_p) if target_p else None,
            n_target_p_missing=len(estimates) - len(target_p), mean_written_top1=mean(actual_p) if actual_p else None,
            exact_final_ids_visible=exact, complete_virtual_r3=bool(hit), reference_committed_before=f.step > ref_complete,
            fallback=f.fallback))
    assert first_plan == start
    real = online.get(tar.key)
    end_block = {f.block: f.step for f in frames}

    def snapshot(label, found):
        if not found:
            return {}
        frame, masks, planned = found
        eligible = tp & frame.eligible
        return {label + '_observed_block': frame.block, label + '_remaining_nfe': nfe - frame.step,
                label + '_remaining_in_block_nfe': end_block[frame.block] - frame.step,
                label + '_mask_count': len(masks), label + '_writable_count': len(eligible),
                label + '_planned_count': len(planned)}

    first_parallel_after_virtual = next((x['step'] for x in timeline if first_virtual is not None
                                         and x['step'] >= first_virtual and len(x['actual_writes']) >= 2), None)
    completes = timeline[-1]
    result = dict(base, mapping=mapping, nfe=nfe, signature=' '.join(tar.signature),
        reference_positions=list(ref.positions), target_positions=list(tar.positions),
        reference_blocks=sorted({p//32 for p in rp}), target_blocks=sorted({p//32 for p in tp}),
        cross_block=len({p//32 for p in rp | tp}) > 1, target_cross_block=len({p//32 for p in tp}) > 1,
        reference_complete=ref_complete, first_planned=first_plan, first_actual=start, target_complete=complete,
        first_raw_id_virtual=first_raw, first_complete_virtual=first_virtual,
        first_virtual_after_ref=first_after_ref, first_online_match=real['observations'][0][0] if real else None,
        first_online_same_reference=next((x[0] for x in real['observations'] if tuple(x[2]) == ref.positions), None) if real else None,
        first_target_parallel=first_parallel, first_target_parallel_on_or_after_virtual=first_parallel_after_virtual,
        complete_step_target_writes=len(completes['actual_writes']),
        complete_step_all_writes=completes['whole_forward_writes'],
        mean_write_prob=mean(f.probability[p] for f in frames[:complete] for p in tp & f.written.keys())
            if all(p in frames[times[p]-1].probability for p in tp) else None,
        **snapshot('virtual', first_virtual_frame), **snapshot('after_ref', first_after_ref_frame))
    return result, timeline


def path_result(path, expected, bank, config, source_digest):
    assert source_digest == expected['trace_sha256'] and path['image_id'] == expected['image_id']
    assert (path['ids'], path['text'], path['image_sha256'], path['nfe']) == (
        expected['ids'], expected['text'], expected['image_sha256'], expected['nfe'])
    assert (path['L'], path['B'], path['S'], path['tau']) == (256, 32, None, .9 if config == 'C6' else .8)
    frames = list(read_frames(path))
    candidates, cache, first_write, write_ids, skipped = online_replay(frames)
    assert [first_write[p] for p in range(len(path['ids']))] == expected['write_steps']
    final, alignment = endpoint(path)
    if final is not None:
        formal = Counter(s.signature for s in final)
        assert sum(v-1 for v in formal.values()) == len(bank)
    retrospective, timeline = [], []
    for e in bank:
        event, ts = retro_event(e, final, frames, cache, first_write, candidates, path['ids'])
        retrospective.append(event)
        if ts:
            timeline.append(dict(event=event, frames=ts))
    online = evaluate_online(candidates, final, first_write, write_ids, len(frames), config, path['image_id'])
    audit = dict(config=config, image_id=path['image_id'], nfe=len(frames), endpoint_alignment=alignment,
        frames_with_invalid_utf8_run=skipped, final_R3_events=len(bank), online_candidates=len(online),
        candidate_verdicts=dict(Counter(x['status'] for x in online)),
        has_formal_R3=bool(bank), source_sha256=source_digest, source=expected['source'])
    return audit, retrospective, timeline, online


def read_jsonl(p):
    op = gzip.open if p.suffix == '.gz' else open
    with op(p, 'rt') as f:
        return [json.loads(line) for line in f]


def job(task):
    config, expected, bank, history = task
    if history:
        p = ARCHIVE/'C6_history.json.gz'
        with gzip.open(p, 'rt') as f:
            paths = json.load(f)
        assert {r['image_id'] for r in paths} == set(expected)
        return [path_result(path, expected[path['image_id']], bank.get(path['image_id'], []), config,
                            path['original_sha256']) for path in paths]
    image_id = expected['image_id']
    p = ARCHIVE/'paths'/config/f'{image_id}.json.gz'
    blob = p.read_bytes()
    path = json.loads(gzip.decompress(blob))
    return [path_result(path, expected, bank, config, hashlib.sha256(blob).hexdigest())]


def tables(p, rows):
    fields = list(dict.fromkeys(k for x in rows for k in x))
    with p.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for x in rows:
            writer.writerow({key: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v
                             for key,v in x.items()})


def main():
    started = time.monotonic()
    expected = read_jsonl(EXP25A/'evidence/native_review_inputs.jsonl.gz')
    assert len(expected) == 1000
    bank = defaultdict(list)
    for x in read_jsonl(EXP25A/'sample_bank/R3.jsonl'):
        for r in x['per_trajectory']:
            bank[r['config'], r['image_id']].append(r)
    assert Counter(c for (c,_), rs in bank.items() for _ in rs) == {'C6':408,'C7':403}
    historic = {r['image_id']: r for r in expected if r['historical']}
    assert len(historic) == 48
    tasks = [('C6', historic, {i:bank['C6',i] for i in historic}, True)]
    tasks += [(r['config'], r, bank[r['config'],r['image_id']], False)
              for r in expected if not r['historical']]
    if '--smoke' in sys.argv:
        tasks = [x for x in tasks[1:] if x[1]['image_id'] in {1779, 18531, 397063, 93893}]
    target = HERE/'evidence/smoke' if '--smoke' in sys.argv else HERE
    target.mkdir(exist_ok=True)
    audits, retros = [], []
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool, \
            gzip.open(target/'event_frames.jsonl.gz','wt') as steps, \
            gzip.open(target/'online_candidates.jsonl.gz','wt') as candidates:
        for batch in pool.map(job, tasks, chunksize=2):
            for audit, events, timeline, online in batch:
                audits.append(audit)
                retros.extend(events)
                for f, data in ((steps, timeline), (candidates, online)):
                    for row in data:
                        f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            if len(audits) % 50 == 0:
                print('Processed', len(audits), 'paths in', round(time.monotonic()-started, 1), 's', flush=True)
    tables(target/'path_audit.csv', audits)
    tables(target/'event_timeline.csv', retros)
    print(json.dumps(dict(paths=len(audits), endpoint_R3_events=len(retros),
                          elapsed_seconds=round(time.monotonic()-started,2), gpu_forward=0)), flush=True)


if __name__ == '__main__':
    main()
