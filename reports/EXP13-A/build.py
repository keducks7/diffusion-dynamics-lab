"""Construct candidates from observable data. Attach outcomes in a separate pass."""
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
EXP4 = REPORTS/'EXP4_EXP6_COCO100'
EXP7 = REPORTS/'EXP7_EXP10_SEMANTIC'
TOK_FILE = Path(os.environ.get("PR0_TOKENIZER_PATH", REPORTS.parent/'server22938_backup_20261107/payload/models/LLaDA-V/tokenizer.json'))
sys.path.insert(0,str(REPORTS.parent/'experiments/p4'))
from analyze_editing import content_metrics

TOK = Tokenizer.from_file(str(TOK_FILE))
MASK, EOT = 126336, 126348
BANNED = {MASK, 126081, 126080, 126346, 126347}
SENTENCE = re.compile(r'[^.!?\n\r]+[.!?](?![.!?])')
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
CONFIG = 'block32_threshold_090'
MISSING = 'MISSING'

def rows(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf8') as stream:
        yield from (json.loads(line) for line in stream if line.strip())

def write_csv(path, data, fields=None):
    with (HERE/path).open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',',':'))+'\n')

def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()

@lru_cache(maxsize=16384)
def token_piece(token):
    return TOK.decode([token],skip_special_tokens=False)

def local_segments(ids):
    lo = 0
    for hi, token in enumerate(ids):
        piece = token_piece(token)
        if token in BANNED:
            lo = hi+1
            continue
        if not re.fullmatch(r'[^.!?]*[.!?]\s*',piece):
            continue
        start = lo
        lo = hi+1
        if start>0 and ids[start-1] in BANNED:
            continue
        while start<hi and not token_piece(ids[start]).strip():
            start += 1
        chunk = ids[start:hi+1]
        text = TOK.decode(list(chunk),skip_special_tokens=False)
        if SENTENCE.fullmatch(text.strip()) and len(WORD.findall(text))>=4:
            if tuple(TOK.encode(text,add_special_tokens=False).ids)==chunk:
                yield tuple(range(start,hi+1)),text.strip()

@lru_cache(maxsize=4096)
def text_segments(ids):
    """Find closed sentences with exact tokenizer coordinates in the current text."""
    end = ids.index(EOT) if EOT in ids else len(ids)
    clean = ids[:end]
    text = TOK.decode(list(clean), skip_special_tokens=False)
    encoded = TOK.encode(text,add_special_tokens=False)
    if tuple(encoded.ids) != clean:
        return text, tuple(local_segments(clean)), False
    segments = []
    for m in SENTENCE.finditer(text):
        if len(WORD.findall(m[0])) < 4:
            continue
        keys = tuple(j for j,(a,b) in enumerate(encoded.offsets) if a<b and a<m.end() and b>m.start())
        if not keys or set(clean[j] for j in keys)&BANNED:
            continue
        if not set(range(keys[0],keys[-1]+1)).issubset(keys):
            continue
        if TOK.decode(list(clean[keys[0]:keys[-1]+1]),skip_special_tokens=False).strip() != m[0].strip():
            continue
        segments.append((keys,m[0].strip()))
    return text, tuple(segments), True

def mk_split(ids):
    order = sorted(ids,key=lambda i:hashlib.sha256(f'EXP13-A:20261216:{i}'.encode()).digest())
    data = dict(method='Image-ID SHA256 ordered, 50/50, frozen before detector scores', dev=order[:50], test=order[50:])
    (HERE/'dataset_split.json').write_text(json.dumps(data,indent=2))
    return {i:k for k in ('dev','test') for i in data[k]}

def candidates(i, frames, split, stats):
    """Input contract deliberately excludes terminal IDs and terminal annotations."""
    state = [MASK]*256
    seen = set()
    for f in frames:
        virtual = f['virtual']
        virtual_text, spans, ok = text_segments(tuple(virtual))
        stats['frames']+=1
        if not ok:stats['roundtrip_failed']+=1
        committed = [dict(positions=p,text=t) for p,t in spans if all(state[j]!=MASK for j in p)]
        eligible = set(f['eligible'])
        bypos = {j:(c,h) for j,c,h in f['stats']}
        if not committed:stats['without_closed_reference']+=1
        p_text = None
        for pos,text in spans:
            pending = [j for j in pos if state[j]==MASK]
            if not pending or not set(pending)<=eligible or not committed:
                continue
            # First observation per distinct candidate and set of committed facts.
            key = (pos,tuple(virtual[j] for j in pos),tuple(tuple(s['positions']) for s in committed))
            if key in seen:continue
            seen.add(key)
            if p_text is None:p_text = TOK.decode(state,skip_special_tokens=False)
            cid=f'{i}:{f["t"]}:{pos[0]}:{pos[-1]}'
            yield dict(candidate_id=cid,image_id=i,split=split,condition_id=CONFIG,trajectory_id=f'{CONFIG}__{i}',
                       block_id=f['block'],denoising_step=f['t'],token_positions=pos,virtual_token_ids=virtual,
                       virtual_text=virtual_text,committed_text=p_text,mask_positions=[j for j,x in enumerate(state) if x==MASK],
                       candidate_span=text,candidate_type='CLOSED_VIRTUAL_SENTENCE_ACTIVE_MASK',original_prediction=[virtual[j] for j in pending],
                       prediction_positions=pending,reference_pool=committed,
                       confidence=[bypos.get(j,(MISSING,MISSING))[0] for j in pending],
                       entropy=[bypos.get(j,(MISSING,MISSING))[1] for j in pending],
                       source_experiment='EXP7 native, EXP4 annotations')
        for j,x in f['writes']:state[j]=x

def signature(s):
    return tuple(WORD.findall(s.casefold()))

def aligned_annotations(source, annotations):
    final, spans, ok = text_segments(tuple(source['raw_ids']))
    assert final == source['text'] or not ok
    if not ok:
        return {}
    matched = {}
    encoding = TOK.encode(final,add_special_tokens=False)
    for positions,text in spans:
        facts=[a for a in annotations if a['context'].strip()==text]
        # Identical copies carry separate semantic contributions, resolved by source offsets.
        if facts:
            lo, hi = encoding.offsets[positions[0]][0], encoding.offsets[positions[-1]][1]
            matches=[a for a in facts if a['char_start']<=lo+1 and a['char_end']>=hi-1]
            if matches:matched[positions]=matches
    return matched

def label(row, source, annotation, writes, witness):
    pos = tuple(row['token_positions'])
    refs = row['reference_pool']
    text = row['candidate_span']
    final = source['ids']
    exact_terminal = all(j<len(final) and row['virtual_token_ids'][j]==final[j] for j in pos)
    current_refs=[a for ref in refs for a in annotation.get(tuple(ref['positions']),[])]
    facts=annotation.get(pos,[]) if exact_terminal else []
    seen_facts={a['fact'] for a in current_refs if a['visual_status']=='supported'}
    repeats=[a for a in facts if a['fact'] in seen_facts and a['novelty']=='repeat' and a['visual_status']=='supported']
    exact_reference=any(signature(x['text'])==signature(text) for x in refs)
    label,reason,grade='Ambiguous','MISSING_OR_MIXED_SEMANTIC_EVIDENCE','UNRESOLVED'
    gold=[]
    if repeats:
        label,reason,grade='Persistent','EXACT_TERMINAL_SENTENCE_AND_PRIOR_REVIEWED_SUPPORTED_FACT','REUSED_FACT_REVIEW'
        if witness and set(witness['positions'] or [])<=set(pos) and set(witness['reference'] or []) <= (set(range(256))-set(row['mask_positions'])):
            # Only use a landmark as span truth if its fact is separately verified.
            gold=witness['positions']
    elif facts and all(a['visual_status']=='necessary' or (a['visual_status']=='supported' and a['novelty']=='first' and a['fact'] not in seen_facts) for a in facts):
        label,reason,grade='Normal','EXACT_TERMINAL_SENTENCE_REVIEWED_NO_MATCHING_PRIOR_FACT','REUSED_FACT_REVIEW'
    elif exact_reference and not exact_terminal:
        label,reason,grade='Transient','EXACT_COMMITTED_TEXT_MATCH_VANISHES_AT_SAME_SLOT','LEXICAL_PROXY'
    local=content_metrics(text)
    rtypes=[k for k in ('R1','R2') if local[k]]
    if exact_reference:rtypes.append('R3')
    return dict(label=label,label_basis=reason,label_grade=grade,reviewed_gold_span=gold,
                reviewed_facts=[a['fact'] for a in facts],matched_reviewed_facts=[a['fact'] for a in repeats],
                protected_new_facts=[a['fact'] for a in facts if a['novelty']=='first' and a['visual_status']=='supported' and a['fact'] not in seen_facts],
                contains_necessary_reference=any(a['visual_status']=='necessary' for a in facts),lexical_flags=rtypes,
                final_output=source['text'],native_commit_step=[writes.get(j,MISSING) for j in pos])

def main():
    start=perf_counter()
    stocks=list(rows(HERE/'native_projection.jsonl.gz'))
    assert len(stocks)==len({s['image_id'] for s in stocks})==100
    split=mk_split([s['image_id'] for s in stocks])
    atoms=defaultdict(list)
    for a in rows(EXP4/'atomic_mentions.jsonl'):atoms[a['image_id']].append(a)
    print('Annotation vocabulary',Counter(a['novelty'] for aa in atoms.values() for a in aa),flush=True)
    witnesses={w['image_id']:w for w in rows(EXP7/'exp7/retrospective.jsonl')}
    stats=Counter()
    with (HERE/'online_inputs.jsonl.gz').open('wb') as raw, gzip.open(raw,'wt',compresslevel=2) as safe, (HERE/'candidate_dataset.jsonl').open('w') as out:
        for source in stocks:
            i=source['image_id']
            annotation=aligned_annotations(source,atoms[i])
            writes={j:f['t'] for f in source['frames'] for j,_ in f['writes']}
            for r in candidates(i,source['frames'],split[i],stats):
                append(safe,r)
                y=label(r,source,annotation,writes,witnesses.get(i))
                append(out,dict(r,**y))
                stats[(r['split'],y['label'])]+=1
    print(stats,perf_counter()-start,flush=True)

if __name__=='__main__':main()
