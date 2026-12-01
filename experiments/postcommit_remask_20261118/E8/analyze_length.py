"""Rebuild the fixed paired archive and evaluate complete and equal-budget text."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean,median

from freeze_panel import ROOT,HERE,BASE,IMAGE_DIR,CONFIGS,MASK,EOS,TK,e1,read,sha,csv_out,save
from native import SPECIAL
from audit_trajectory import SENTENCE_DELIMITER, committed_runs

CODES=[f'L{l}_S{s}' for l,b,s in CONFIGS]
COMPARES=[('quota_64_128',CODES[0],CODES[1]),('quota_128_256',CODES[1],CODES[2]),
          ('quota_64_256',CODES[0],CODES[2]),('steps32_64_128',CODES[3],CODES[1]),
          ('steps32_128_256',CODES[1],CODES[4]),('steps32_64_256',CODES[3],CODES[4]),
          ('same_l64_steps16_to32',CODES[0],CODES[3]),('same_l256_steps32_to64',CODES[4],CODES[2])]

@lru_cache(maxsize=1024)
def strict_content(ids):
    """Four-word overlap check and complete-sentence chronology without expanding nested spans."""
    minimal=defaultdict(list)
    sentences=defaultdict(list)
    unparsed=0
    for lo,hi,eos_or_end in committed_runs(ids,SPECIAL):
        raw=list(ids[lo:hi])
        text=TK.decode(raw,skip_special_tokens=False)
        enc=TK.encode(text,add_special_tokens=False)
        if enc.ids!=raw or '\ufffd' in text:
            unparsed+=1
            continue
        def token_bounds(a,b):
            pos=[lo+i for i,(x,y) in enumerate(enc.offsets) if y>x and x<b and y>a]
            return (pos[0],pos[-1]) if pos else None
        queue=[]
        previous=None
        for m in re.finditer(e1.WORD,text):
            a,b=m.span()
            left=(a==0 and lo==0) or (a>0 and text[a-1] not in "'’-")
            right=(b==len(text) and eos_or_end) or (b<len(text) and text[b] not in "'’-")
            if not (left and right):
                queue=[]
                previous=None
                continue
            if previous is not None and any(not c.isspace() or c in '\r\n' for c in text[previous:a]):
                queue=[]
            queue=(queue+[(m.group().casefold(),a)])[-4:]
            previous=b
            if len(queue)==4:
                bounds=token_bounds(queue[0][1],b)
                if bounds:
                    minimal[tuple(x[0] for x in queue)].append(bounds)
        for m in e1.SENTENCE.finditer(text):
            anchor=(lo==0 and m.start()==0) or bool(m.start() and SENTENCE_DELIMITER.match(text[m.start()-1]))
            term=e1.TERMINAL.match(text,m.end())
            if not anchor or term is None or (len(term.group())>=3 and set(term.group())=={'.'}):
                continue
            words=tuple(w.casefold() for w in re.findall(e1.WORD,m.group()))
            bounds=token_bounds(m.start()+len(m.group())-len(m.group().lstrip()),term.end())
            if len(words)>=4 and bounds:
                sentences[words].append(bounds)
    partial=sum(len(v)>1 and min(x[1] for x in v)<max(x[0] for x in v) for v in minimal.values())
    located=[pos[0] for coords in sentences.values() for i,pos in enumerate(coords) if any(q[1]<pos[0] for q in coords[:i])]
    return partial,unparsed,min(located,default=None)

def terminal_words(text):
    complete=[]
    fragment=0
    for m in e1.SENTENCE.finditer(text):
        z=e1.TERMINAL.match(text,m.end())
        seq=[x.casefold() for x in re.findall(e1.WORD,m.group())]
        if not seq:continue
        if z is None or (len(z.group())>=3 and set(z.group())=={'.'}):
            fragment+=1
        elif len(seq)>=4:
            complete.append((tuple(seq), m.start(), z.end()))
    return complete,fragment

def lexical_metrics(ids,text,stricter=False):
    spans=e1.spans(text)
    complete,frag=terminal_words(text)
    official=e1.content_metrics(text)
    pairs=[(a,b) for a,b in combinations(complete,2) if a[0]==b[0]]
    assert bool(pairs)==any(e['type']=='S' for e in spans)
    coverage=official['repeat_coverage_R1_R2']
    decided=TK.encode(text,add_special_tokens=False)
    exact=decided.ids==ids and '\ufffd' not in text
    positions=[]
    if exact:
        for _,second in pairs:
            p=[i for i,(a,b) in enumerate(decided.offsets) if b>a and a<second[2] and b>second[1]]
            if p:positions.append(p[0])
    partial,bad,_=strict_content(tuple(ids))
    num_words=official['content_words']
    return dict(content_r1=bool(official['R1']),content_r2=bool(official['R2']),
        content_sentence_r3=(bool(pairs) if len(complete)>=2 else None) if stricter else bool(pairs),
        lexical_r3=bool(official['R3']),partial_r3=bool(partial) if partial or bad==0 else None,
        partial_distinct_minimal_phrase_signatures=partial,partial_unparsed_runs=bad,sentence_pairs=len(pairs),
        complete_sentences=len(complete),fragments=frag,eval_sentence_r3=len(complete)>=2,
        lexical_word_count=num_words,repeat_word_fraction_r1r2=coverage,
        sentence_pairs_per100_lexical_words=(100*len(pairs)/num_words if num_words else None),
        first_sentence_repeat_offset=min((b[1] for a,b in pairs),default=None),
        first_sentence_repeat_token=min(positions,default=None),roundtrip=exact)

def get_native(r,c,require_complete):
    p=HERE/f"shard{r['shard']}"/'run'/f"{r['panel_index']:02}_L{c['L']}_S{c['S']}.json"
    if not p.exists() and r['shard']==1:
        p=HERE/'shard1_recovery'/'run'/p.name
    if c['archived_only']:
        a=ROOT/r['baseline_trace']
        assert sha(a)==r['baseline_trace_sha256']
        raw=read(a)
        result=dict(case=r['case'],image_id=r['image_id'],image=r['image'],panel_index=r['panel_index'],
            L=128,B=128,S=32,nfe=32,ids=r['baseline_ids'][:127],raw_ids=r['baseline_ids'],
            text=r['baseline_text'],effective_length=127,eos_pos=127,mask_in_raw_window=0,mask_in_returned_ids=0,
            trace=raw['trace'],geometry=dict(g0=r['expanded_prompt_tokens'],image_sha256=r['image_sha256']),
            source='archived_native_verified',seconds=raw['reference_seconds'])
    elif p.exists():
        result=read(p)
    else:
        if require_complete:raise FileNotFoundError(p)
        return None
    assert result['case']==r['case'] and result['image_id']==r['image_id']
    assert all(result[k]==c[k] for k in ('L','B','S'))
    assert result['geometry']['image_sha256']==r['image_sha256']
    assert result['geometry']['g0']==r['expanded_prompt_tokens']
    out=result['raw_ids']
    ids=result['ids']
    assert len(out)==c['L'] and result['eos_pos']==(out.index(EOS) if EOS in out else None)
    assert ids==out[:result['eos_pos']] and MASK not in ids and result['text']==TK.decode(ids,skip_special_tokens=True)
    assert result['nfe']==len(result['trace']) and 0<result['nfe']<=c['S']
    before=[MASK]*c['L']
    for t,f in enumerate(result['trace'],1):
        assert f['before']==before and f['forward']==t
        after=before.copy()
        for pos,token in zip(f['positions'],f['proposed'],strict=True):
            after[pos]=token
        assert after==f['after']
        if 'eos_stats' in f:
            assert {p for p,_,_ in f['eos_stats']}=={p for p,tok in enumerate(before) if tok==MASK}
            assert all(0<=v<=1 and rank>=1 for _,v,rank in f['eos_stats'])
        before=after
    assert before==out
    return result

def eos_audit(z):
    actual=[]
    predicted=[]
    timings=[]
    for f in z['trace']:
        for p,v,c in zip(f['positions'],f['proposed'],f.get('commit_confidence',f.get('confidence')),strict=True):
            if v==EOS and f['before'][p]==MASK:
                actual.append(dict(pos=p,forward=f['forward'],probability=c,rank=1))
        for q in f.get('predicted_eos_top1',[]):
            p,prob,rank=next(row for row in f['eos_stats'] if row[0]==q)
            assert rank==1
            predicted.append(dict(pos=p,forward=f['forward'],probability=prob,rank=rank))
        found=next((row for row in f.get('eos_stats',[]) if row[0]==z['L']-1),None)
        if found:timings.append([f['forward'],*found])
    if not predicted and actual and z['source']=='archived_native_verified':
        # F1 is the first possible prediction. Only the archived chosen EOS is observed.
        predicted.append(actual[0])
    return dict(case=z['case'],config=f"L{z['L']}_S{z['S']}",effective_length=len(z['ids']),nfe=z['nfe'],
                eos_at_end=z['eos_pos']==z['L']-1,eos_output_position=z['eos_pos'],
                first_predicted_eos=predicted[0] if predicted else None,
                first_committed_eos=actual[0] if actual else None,all_eos_commit_events=actual,
                output_defining_eos_commit=next((z0 for z0 in actual if z0['pos']==z['eos_pos']),None),
                last_position_while_masked_trace=timings,
                eos_observation='all_mask_positions' if z['source']!='archived_native_verified' else 'archived_selected_only',
                final_mask_returned=z['mask_in_returned_ids'],final_mask_raw=z['mask_in_raw_window'])

def temporal(z,m):
    if not m['sentence_pairs']:return None
    for f in z['trace']:
        _,_,p=strict_content(tuple(f['after']))
        if p is not None:
            return dict(first_forward=f['forward'],first_later_copy_position=p)
    return None

def prefix_case(short,long):
    limit=min(len(short['ids']),len(long['ids']))
    items=[]
    for row in (short,long):
        ids=row['ids'][:limit]
        text=TK.decode(ids,skip_special_tokens=True)
        metrics=lexical_metrics(ids,text,stricter=True)
        matches,_=terminal_words(text)
        boundary=matches[-1][2] if matches else None
        # Prefix analysis on a fully closed local sentence boundary. The raw
        # token-budget row is preserved separately even if the last sentence is cut.
        closed=text[:boundary] if boundary else ''
        closed_match=lexical_metrics(TK.encode(closed,add_special_tokens=False).ids,closed,stricter=True)
        items.append(dict(token_budget=limit,actual_prefix_ids=len(ids),is_offline_prefix=len(row['ids'])>limit,
              close_offset=boundary,closed_complete_sentences=closed_match['complete_sentences'],
              closed_sentence_r3=closed_match['content_sentence_r3'],**metrics))
    return items

def results_image_partial(require_complete=True):
    p=read(HERE/'panel.json')
    records=[]
    for r in p['panel']:
        for conf in p['configs']:
            z=get_native(r,conf,require_complete)
            if z:records.append(z)
    return records

def summarize(records):
    grouped=defaultdict(list)
    by={}
    tables=[]
    eq=[]
    timings=[]
    for z in records:
        code=f"L{z['L']}_S{z['S']}"
        m=lexical_metrics(z['ids'],z['text'])
        geom=z['geometry']
        row=dict(case=z['case'],panel_index=z['panel_index'],config=code,nfe=z['nfe'],effective_tokens=len(z['ids']),
                  eos=z['eos_pos'],first_visible_repetition=temporal(z,m),**m)
        tables.append(row)
        timings.append(eos_audit(z))
        grouped[code].append(row)
        by[z['case'],code]=(z,row)
    for case in sorted({r['case'] for r in records}):
        for contrast,lhs,rhs in COMPARES:
            l,r=by.get((case,lhs)),by.get((case,rhs))
            if not (l and r):continue
            px,qx=prefix_case(l[0],r[0])
            eq.append(dict(case=case,contrast=contrast,left=lhs,right=rhs,
                 left_natural_sentence_r3=l[1]['content_sentence_r3'],right_natural_sentence_r3=r[1]['content_sentence_r3'],
                 left_prefix=px,right_prefix=qx))
    return tables,eq,timings

if __name__=='__main__':
    records=results_image_partial()
    assert len(records)==120
    tables,eq,timings=summarize(records)
    assert len(eq)==24*len(COMPARES)
    with (HERE/'e8_length_generation.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    csv_out('e8_length_repetition.csv',tables)
    csv_out('e8_equal_prefix_controls.csv',eq)
    csv_out('e8_eos_audit.csv',timings)
    save('length_stats.json',dict(tables=tables,paired=eq,eos=timings))
