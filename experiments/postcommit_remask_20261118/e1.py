"""Inventory the frozen P2 outputs and build a content-addressed review panel."""
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKUP = ROOT / 'server22938_backup_20261107/payload'
P2 = BACKUP / 'dLLM-dVLM-Phenomena/outputs/p2/n100'
REFS = ROOT / 'reports/p5v_sources/p2_fixed_references.json'
TOKENIZER = BACKUP / 'models/LLaDA-V/tokenizer.json'
IMAGES = HERE / 'sources/images'
SEED = 20261118
MASK, EOS = 126336, 126348
sys.path.insert(0, str(ROOT / 'experiments/p4'))
sys.path.insert(0, str(ROOT / 'experiments/p5l'))
sys.path.insert(0, str(HERE / '.deps'))
from analyze_editing import content_metrics
from content_spans import lexical_spans, WORD
from tokenizers import Tokenizer


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, records, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


# Only transparent lexical hints. Contextual role and factuality require review.
FUNCTION = set('a an the this that these those in on at it its their of with is are was were be being been to from as and or but which who by for can could may has have had he she they there his her while during over under'.split())
VISUAL_HINTS = {
    'quantity': 'one two three four five six seven eight nine ten eleven twelve single several many pair',
    'attribute': 'red blue green white black brown gray grey orange yellow pink purple wooden empty full large small tall short striped',
    'action': 'sitting standing walking running holding looking wearing eating playing riding jumping laying lying resting',
    'object': 'man woman person people child boy girl dog cat horse bench chair table plate bowl train bus car truck road tree building image picture',
    'spatial_relation': 'beside behind near above below between underneath next adjacent left right opposite',
}
HINT = {word: key for key, words in VISUAL_HINTS.items() for word in words.split()}
SENTENCE = re.compile(r'[^.!?。！？\n\r]+')
TERMINAL = re.compile(r'[.!?。！？]+')
PUNCTUATION = (
    ('overflow_dots', re.compile(r'\.{4,}|…{3,}')),
    ('emphatic_run', re.compile(r'[!?！？]{3,}')),
    ('repeated_other_punctuation', re.compile(r'([,;:，；：、])\1{2,}')),
    ('excess_line_breaks', re.compile(r'(?:\r\n|\n|\r(?!\n))(?:[ \t]*(?:\r\n|\n|\r(?!\n))){2,}')),
)
PUNCT_UNIT = r'\r\n|\n|\r|[^ \t]'


def spans(text):
    # Reuse the project span detector and its exact lexical signatures.
    events = []
    word_matches = list(re.finditer(WORD, text))
    sentences = []
    for match in SENTENCE.finditer(text):
        if not any(match.start() <= w.start() < match.end() for w in word_matches):
            continue
        terminal = TERMINAL.match(text, match.end())
        punctuation = terminal.group() if terminal else ''
        proper = bool(punctuation) and not (len(punctuation) >= 3 and set(punctuation) == {'.'})
        sentences.append((match.start(), match.end(), terminal.end() if terminal else match.end(), proper))
    previous_copy = {}
    for entry in lexical_spans(text):
        kind = entry['kind']
        if kind != 'R3':
            hints = [HINT.get(w, 'function_hint' if w in FUNCTION else 'unclassified') for w in entry['words']]
            events.append(dict(entry, type='W', lexical_role_hints=hints,
                role_review_status='pending_contextual_review'))
            continue
        first = next(i for i, s in enumerate(sentences) if s[0] <= entry['first_chars'][0] < s[1])
        later = next(i for i, s in enumerate(sentences) if s[0] <= entry['later_chars'][0] < s[1])
        s1, s2 = sentences[first], sentences[later]
        # Project R3 includes line-delimited and trailing fragments. Type S
        # additionally requires both copies to end with sentence punctuation.
        is_sentence = s1[3] and s2[3]
        trimmed = lambda s: s[0] + len(text[s[0]:s[1]]) - len(text[s[0]:s[1]].lstrip())
        signature = tuple(entry['words'])
        previous = previous_copy.get(signature, first)
        previous_copy[signature] = later
        events.append(dict(entry, type='S' if is_sentence else None,
            boundary='adjacent' if later-previous == 1 else 'intervening_sentence',
            first_sentence_index=first, later_sentence_index=later,
            previous_copy_sentence_index=previous,
            previous_copy_chars=[trimmed(sentences[previous]),sentences[previous][2]],
            first_chars=[trimmed(s1), s1[2]], later_chars=[trimmed(s2), s2[2]],
            strict_complete_sentence_pair=is_sentence))
    for kind, pattern in PUNCTUATION:
        for match in pattern.finditer(text):
            positions = [[match.start()+m.start(), match.start()+m.end()]
                         for m in re.finditer(PUNCT_UNIT, match.group())]
            if kind == 'excess_line_breaks' and match.end() < len(text) and text[match.end()] in '\r\n':
                continue
            events.append(dict(kind=kind, type='P', first_chars=positions[0],
                later_chars=positions[1], char_spans=positions, run_chars=[match.start(), match.end()],
                matched_text=match.group(), review_status='rule_flag_pending_visual_or_editorial_review'))
    for event in events:
        for name in ['first', 'later']:
            lo, hi = event[f'{name}_chars']
            event[f'{name}_text'] = text[lo:hi]
        event['span_chars'] = [event['first_chars'], event['later_chars']]
        if event['type'] == 'P':
            event['span_chars'].append(event['run_chars'])
    return events


def align(tk, text, ids, state_ok):
    encoded = tk.encode(text, add_special_tokens=False)
    decoded = tk.decode(ids, skip_special_tokens=True)
    exact = encoded.ids == ids and decoded == text and '\ufffd' not in text
    forbidden = {i for i, token in tk.get_added_tokens_decoder().items() if token.special}
    forbidden.update([MASK, EOS, 126081, 126080, 126346, 126347])
    eligible = [i for i, (a,b) in enumerate(encoded.offsets)
                if b > a and ids[i] not in forbidden] if exact and state_ok else []
    return dict(roundtrip_exact=exact, encoded_matches=encoded.ids == ids, decoded_matches=decoded == text,
        layout_offsets=encoded.offsets if exact else [], legal_positions=eligible)


def map_events(events, alignment):
    eligible = set(alignment['legal_positions'])
    offsets = alignment['layout_offsets']
    def positions(pair):
        lo,hi = pair
        return [i for i,(a,b) in enumerate(offsets) if b>a and b>lo and a<hi]
    for event in events:
        first,later = (positions(event[f'{key}_chars']) for key in ['first','later'])
        event.update(first_token_overlaps=first,later_token_overlaps=later,
            first_legal_positions=[i for i in first if i in eligible],
            later_legal_positions=[i for i in later if i in eligible], mapped=False)
        # A token may cover both repeated copies (e.g. "!!!" inside one token).
        # Do not call it a copy-specific edit candidate.
        event['later_copy_only_positions'] = [i for i in later if i in eligible and i not in first]
        event['mapped'] = bool(first and later and set(first+later) <= eligible)
        if event['type']=='P':
            event['run_legal_positions'] = [i for i in positions(event['run_chars']) if i in eligible]


def trace_check(path, ref, text, native_ids):
    blob = path.read_bytes()
    trace = json.loads(blob)
    steps = trace['trace']
    valid = hashlib.sha256(blob).hexdigest() == ref['trace_sha256']
    valid &= bool(trace['ids_equal'] and trace['nfe']==trace['nfe_reference']==ref['original_nfe'])
    valid &= trace['metrics']['text']==text and trace['metrics']['ids']==native_ids
    valid &= bool(steps and steps[-1]['after']==ref['raw_ids'])
    state = [MASK] * 128
    for step in steps:
        before,after = step['before'],step['after']
        valid &= before==state and len(after)==128 and step['block']==0
        positions = step['positions']
        valid &= len(positions)==len(set(positions)) and len(positions)==len(step['proposed'])
        expected = list(before)
        for pos,token in zip(positions,step['proposed']):
            expected[pos] = token
        valid &= after==expected
        state = after
    assert valid, path
    return dict(trace_sha256=ref['trace_sha256'], trace_events=len(steps),
        expanded_prompt_tokens=steps[-1]['g0'], final_state_verified=True,
        saved_native_KV=False, saved_terminal_old_token_probabilities=False)


def present_image(name, manifest):
    relative = f'images/{name}'
    path = IMAGES / relative
    if not path.exists() or relative not in manifest:
        return dict(image_path=None, image_sha256=None, image_status='source_image_not_available')
    meta = manifest[relative]
    assert sha(path.read_bytes())==meta['sha256']
    return dict(image_path=str(path.relative_to(HERE)), image_source_path=meta['remote_path'],
        image_sha256=meta['sha256'], image_status='fixed_source_copy_SHA_verified')


def inventory(tk, refs, image_manifest):
    records = []
    for condition, group in refs['conditions'].items():
        directory = P2 / condition
        native = (directory / 'native/outputs.jsonl').read_bytes()
        native_rows = [json.loads(line) for line in native.splitlines()]
        meta = read(directory / 'native/run_meta.json')
        mode, steps = condition.rsplit('_S',1)
        assert len(native_rows)==len(group)==100 and [r['image'] for r in group]==refs['images']
        assert meta['protocol']['prompt']=='Please describe the image in detail.'
        assert meta['protocol']['gen_length']==meta['protocol']['block_length']==128
        for idx,(row, ref) in enumerate(zip(native_rows, group)):
            assert idx==row['idx']==ref['index'] and row['image']==ref['image']
            assert sha(native)==ref['native_jsonl_sha256']
            raw=ref['raw_ids']; stop=raw.index(EOS) if EOS in raw else len(raw)
            assert len(raw)==128 and raw[:stop]==ref['effective_ids']==row['ids']
            tpath=directory / 'traces' / f'{idx:03d}.json'
            text=row['text']; state=trace_check(tpath,ref,text,row['ids'])
            metric=content_metrics(text); events=spans(text)
            for key in ['R1','R2','R3']:
                assert metric[key]==any(e['kind']==key for e in events),(condition,idx,key)
            alignment=align(tk,text,row['ids'],MASK not in raw[:stop])
            map_events(events,alignment)
            event_types=sorted({e['type'] for e in events if e['type']})
            source_image=present_image(row['image'],image_manifest)
            record=dict(case_id=f'{condition}_{idx:03d}',condition=condition,method=mode,steps=int(steps),
                image=row['image'],image_id=int(row['image'].rsplit('_',1)[1].split('.')[0]),source_index=idx,
                prompt=meta['protocol']['prompt'],conv_template=meta['protocol']['conv_template'],
                original_text=text,raw_ids=raw,effective_ids=raw[:stop],eos_position=stop if stop<len(raw) else None,
                L=128,B=128,original_nfe=ref['original_nfe'],
                source_native_path=str((directory/'native/outputs.jsonl').relative_to(ROOT)),
                source_native_sha256=ref['native_jsonl_sha256'], source_trace_path=str(tpath.relative_to(ROOT)),
                **source_image,**state,**metric,types=event_types,token_mapping=alignment,events=events,
                image_fact_review_status='pending_manual_review')
            records.append(record)
    assert len(records)==600 and len({r['image_id'] for r in records})==100
    return records


def render_panel(cases):
    body=[]
    colors={'S':'s','W':'w','P':'p'}
    for row in cases:
        annotations=defaultdict(set)
        for event in row['events']:
            if event['type'] is None:
                continue
            for lo,hi in event['span_chars']:
                for i in range(lo,hi):
                    annotations[i].add(event['type'])
        text=row['original_text']; chunks=[]
        i=0
        while i<len(text):
            k=i+1
            while k<len(text) and annotations[k]==annotations[i]:k+=1
            piece=escape(text[i:k])
            if annotations[i]:piece=f'<mark class="{colors[min(annotations[i])]}" title="{escape(",".join(sorted(annotations[i])))}">{piece}</mark>'
            chunks.append(piece);i=k
        source=row['image_path']
        pic=f'<img loading="lazy" src="{escape(source,quote=True)}" alt="{escape(row["image"])}">' if source else '<p>原图暂缺</p>'
        roles=escape(', '.join(row['panel_roles']))
        case=escape(row['case_id'])
        event_details=''.join(f'<li>{escape(e["kind"])}，首次 {e["first_chars"]}，第二处 {e["later_chars"]}，第二处合法 Token {e["later_legal_positions"]}</li>' for e in row['events'])
        body.append(f'<article><h2>{case} ｜ COCO {row["image_id"]}</h2><p>{roles} ｜ {escape(row["image_fact_review_status"])}</p><div class="grid">{pic}<div><p>{escape(row["prompt"])}</p><pre>{"".join(chunks)}</pre><details><summary>片段与位置</summary><ul>{event_details}</ul></details></div></div></article>')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1 原图与重复案例</title><style>
    body{font:16px system-ui,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;background:#f6f8fb;color:#1c2733}
    article{background:white;padding:1.2rem;margin:1rem 0;border:1px solid #dee5ef;border-radius:10px}
    .grid{display:grid;grid-template-columns:minmax(200px,36%) 1fr;gap:1rem}
    img{width:100%;max-height:360px;object-fit:contain}pre{white-space:pre-wrap;font:inherit;line-height:1.6}
    mark{padding:.1em}.s{background:#ffdce3}.w{background:#d0edff}.p{background:#ffe7a8}
    @media(max-width:700px){.grid{display:block}}
    </style><h1>E1 原图与重复案例</h1><p>粉色为句子，蓝色为词或短语，黄色为标点。重叠标记及定位见每例下方细节。候选幻觉必须以图像事实审阅定性。</p>'''
    (HERE/'e1_review.html').write_text(html+''.join(body)+'</html>\n')


def panel(rows):
    rng=random.Random(SEED)
    shuffled=sorted(rows,key=lambda r:r['case_id']); rng.shuffle(shuffled)
    selected={}
    used_images=set()
    denominators=[]
    def pick(pool, number, role, reserve=False):
        def key(row):
            kind=role.rsplit(':',1)[-1]
            mapped=any(e['type']==kind and e['mapped'] and e['later_copy_only_positions'] for e in row['events'])
            return (not mapped if kind in {'S','W','P'} else not row['token_mapping']['roundtrip_exact'],
                    row['case_id'] not in selected if not reserve else row['case_id'] in selected,
                    row['image_id'] in used_images)
        ranked=sorted(pool,key=key)
        picked=[]
        for row in ranked:
            if reserve and (row['case_id'] in selected or row['image_id'] in used_images):
                continue
            if row['image_id'] in {r['image_id'] for r in picked}:continue
            picked.append(row)
            if len(picked)==number:break
        for row in picked:
            selected.setdefault(row['case_id'],dict(row,panel_roles=[]))['panel_roles'].append(role)
            used_images.add(row['image_id'])
        denominators.append(dict(stratum=role,eligible=len(pool),eligible_unique_images=len({r['image_id'] for r in pool}),selected=[r['case_id'] for r in picked]))
    for steps in [32,64]:
        for method in ['Vanilla','CoTA++']:
            group=[r for r in shuffled if (r['method'],r['steps'])==(method,steps)]
            for kind in ['S','W','P']:
                pick([r for r in group if kind in r['types']],2,f'{method}_S{steps}:{kind}')
            pick([r for r in group if not r['types'] and not r['R3']],1,f'{method}_S{steps}:no_lexical_repeat',True)
    for method in ['Vanilla','CoTA++']:
        group=[r for r in shuffled if (r['method'],r['steps'])==(method,128)]
        if method=='Vanilla':
            pick([r for r in group if 'S' in r['types']],1,'Vanilla_S128:S_natural_reference')
        pick([r for r in group if not r['types'] and not r['R3']],1,f'{method}_S128:low_repeat_control',True)
    # Candidate screening is independent of fixed repair outcomes and annotations.
    pick([r for r in shuffled if r['steps'] in [32,64] and not r['types'] and not r['R3']],8,
        'nonrepeating_fact_review_screen',True)
    return list(selected.values()),denominators


def main():
    tk=Tokenizer.from_file(str(TOKENIZER))
    refs=read(REFS)
    image_manifest=read(IMAGES/'source_manifest.json') if (IMAGES/'source_manifest.json').exists() else {}
    if image_manifest:
        image_spec=read(IMAGES/'images100.json')
        assert image_spec['files']==refs['images']
    rows=inventory(tk,refs,image_manifest)
    fields=['case_id','condition','method','steps','source_index','image_id','image','n','R1','R2','R3','Sentence','Word','Punctuation',
        'sentence_adjacent','sentence_intervening','sentence_R3_fragment_only','type_labels','events_by_kind','W_role_hints',
        'repeat_coverage_R1_R2','roundtrip_exact','mapping_legal_count','image_status','trace_sha256','source_native_sha256']
    flat=[]
    for r in rows:
        ev=r['events'];t=r['types'];a=r['token_mapping']
        flat.append(dict(r,n=1,Sentence='S' in t,Word='W' in t,Punctuation='P' in t,type_labels='+'.join(t),
            sentence_adjacent=any(e['type']=='S' and e['boundary']=='adjacent' for e in ev),
            sentence_intervening=any(e['type']=='S' and e['boundary']=='intervening_sentence' for e in ev),
            sentence_R3_fragment_only=r['R3'] and 'S' not in t,
            events_by_kind=json.dumps(Counter(e['kind'] for e in ev)),
            W_role_hints=json.dumps(sorted({h for e in ev if e['type']=='W' for h in e['lexical_role_hints']})),
            roundtrip_exact=a['roundtrip_exact'],mapping_legal_count=len(a['legal_positions'])))
    write_csv(HERE/'e1_taxonomy.csv',flat,fields)
    metrics=['R1','R2','R3','Sentence','Word','Punctuation','sentence_adjacent','sentence_intervening','sentence_R3_fragment_only','roundtrip_exact']
    counts=[]
    for condition in sorted(refs['conditions'],key=lambda k:(int(k.rsplit('_S',1)[1]),k.startswith('CoTA'))):
        group=[r for r in flat if r['condition']==condition]
        counts.append(dict(condition=condition,method=group[0]['method'],steps=group[0]['steps'],n=len(group),
            **{k:sum(r[k] for r in group) for k in metrics}))
    write_csv(HERE/'e1_summary.csv',counts,['condition','method','steps','n',*metrics])
    cases,strata=panel(rows)
    data=''.join(json.dumps(c,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n' for c in cases)
    (HERE/'e1_cases.jsonl').write_text(data)
    render_panel(cases)
    totals={k:sum(r[k] for r in flat) for k in metrics}
    mapped_cohorts=[]
    for cell in counts:
        group=[r for r in rows if r['condition']==cell['condition']]
        mapped_cohorts.append(dict(condition=cell['condition'],types={
            kind:dict(positive=sum(kind in r['types'] for r in group),
                mapped_later=sum(any(e['type']==kind and e['mapped'] and e['later_copy_only_positions'] for e in r['events']) for r in group))
            for kind in ['S','W','P']},
            W_roles={role:sum(any(role in e.get('lexical_role_hints',[]) for e in r['events']) for r in group)
                for role in sorted(set(HINT.values()) | {'function_hint','unclassified'})}))
    dump(HERE/'e1_audit.json',dict(n=len(rows),unique_images=100,counts=counts,totals=totals,
        image_files_SHA_verified=sum(r['image_status']=='fixed_source_copy_SHA_verified' for r in rows),
        terminal_states_verified=len(rows),roundtrip_rejected_by_condition={r['condition']:r['n']-r['roundtrip_exact'] for r in counts},
        type_intersections=dict(Counter('+'.join(r['types']) or 'none' for r in rows)),mapped_cohorts=mapped_cohorts,
        panel_size=len(cases),panel_unique_images=len({r['image_id'] for r in cases}),
        panel_sha256=sha(data.encode()),seed=SEED,strata=strata,
        P_rules=[(k,p.pattern) for k,p in PUNCTUATION], model_calls=0))
    print(json.dumps(dict(totals=totals,panel=len(cases),unique_images=len({r['image_id'] for r in cases}),
        image_files_verified=len(image_manifest)-1 if image_manifest else 0)))

if __name__=='__main__':
    main()
