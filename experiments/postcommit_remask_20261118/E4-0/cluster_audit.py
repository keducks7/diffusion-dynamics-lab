"""Re-extract all repeated sentence and within-boundary phrase clusters for 007."""
from collections import defaultdict
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE/'e3'), str(BASE)]
from audit_trajectory import occurrences, read, write
from e1 import MASK, TOKENIZER, WORD, align, map_events, spans
from tokenizers import Tokenizer

CASE = 'Vanilla_S32_007'


def build_clusters(state, step, arms, tk):
    text = state['original_text']
    ids = state['effective_ids']
    alignment = align(tk,text,ids,True)
    assert alignment['roundtrip_exact']
    offsets = alignment['layout_offsets']
    commits = {pos:frame['forward'] for frame in state['trace'] for pos in frame['positions']}
    assert len(commits) == len(state['raw_ids'])
    snapshot = state['trace'][step-1]['after']

    def token_positions(lo, hi):
        return [i for i,(a,b) in enumerate(offsets) if b>a and a<hi and b>lo]

    def copy_row(positions, chars=None):
        assert positions == sorted(set(positions))
        lo, hi = positions[0], positions[-1]+1
        times = [commits[p] for p in positions]
        return dict(token_start=lo,token_end_exclusive=hi,token_positions=positions,
                    text=tk.decode(ids[lo:hi],skip_special_tokens=False),
                    char_span=chars, token_ids=[ids[p] for p in positions],
                    commit_step_by_position=dict(zip(positions,times,strict=True)),
                    first_commit_step=min(times),completion_step=max(times),
                    fully_committed_at_frozen_step=all(snapshot[p]!=MASK for p in positions),
                    positions_committed_at_frozen_step=[p for p in positions if snapshot[p]!=MASK])

    # Full-sequence E3 sentence detector preserves the original boundary criteria.
    # Project R1/R2 are kept separately so phrase inventory does not redefine them.
    _, sentences, rejected = occurrences(tk,state['raw_ids'],set(state['raw_ids'][len(ids):])|{MASK})
    assert rejected == 0
    sentence_clusters = [
        dict(signature=list(sig),copies=[copy_row(r['positions']) for r in rows])
        for sig,rows in sentences.items() if len(rows)>1
    ]
    events = spans(text)
    map_events(events,alignment)
    content_r1_r2 = [e for e in events if e['kind'] in ('R1','R2')]

    # Enumerate recurrent contiguous 2+ word phrases within whitespace-delimited
    # runs. Punctuation and newlines keep their hard boundary.
    word_runs, run, previous_end = [], [], 0
    for word in re.finditer(WORD,text):
        gap=text[previous_end:word.start()]
        if run and (not gap.isspace() or '\r' in gap or '\n' in gap):
            word_runs.append(run)
            run=[]
        run.append(word)
        previous_end=word.end()
    if run:
        word_runs.append(run)
    phrases=defaultdict(list)
    for words in word_runs:
        for start in range(len(words)-1):
            for stop in range(start+2,len(words)+1):
                group=words[start:stop]
                key=tuple(m.group().casefold() for m in group)
                phrases[key].append((group[0].start(),group[-1].end()))
    phrase_clusters = [
        dict(signature=list(sig),copies=[copy_row(token_positions(lo,hi),[lo,hi])
                                        for lo,hi in ranges])
        for sig,ranges in phrases.items() if len(ranges)>1
    ]
    phrase_clusters.sort(key=lambda x:(-len(x['signature']),-len(x['copies']),x['signature']))
    focus_signature='is located on the left side of the image'.split()
    focus=next(x for x in phrase_clusters if x['signature']==focus_signature)
    assert [r['token_start'] for r in focus['copies']]==[10,32,54,66,78]

    # Each position is anchored to the same relative offset in the five copies.
    # Neighbor checks use original IDs and record visibility in the frozen x_t.
    contextual_support=[]
    for arm,positions in arms.items():
        touched=[row for row in focus['copies'] if set(positions)&set(row['token_positions'])]
        assert len(touched)==1 and set(positions)<=set(touched[0]['token_positions'])
        selected=touched[0]
        for position in positions:
            offset=position-selected['token_start']
            window=ids[position-2:position+3]
            matching=[]
            for other in focus['copies']:
                if other is selected:
                    continue
                at=other['token_start']+offset
                if ids[at-2:at+3]==window:
                    matching.append(dict(token_position=at,copy_start=other['token_start'],
                        visible_at_frozen_step=snapshot[at-2:at+3]==window,
                        visible_center_token=snapshot[at]==ids[at]))
            contextual_support.append(dict(arm=arm,token_position=position,original_token_id=ids[position],
                radius_2_context_token_ids=window,other_identical_windows=len(matching),
                other_identical_windows_visible_at_step=sum(m['visible_at_frozen_step'] for m in matching),
                matching_other_copies=matching,affected_copy_starts=[selected['token_start']],
                all_other_focal_copies_left_untouched=True))
    return dict(case_id=CASE,image_id=state['image_id'],frozen_step=step,
                coordinates='zero-based token [start,end), 1-based forward index',
                sentence_detector='E3 normalized full sentences ending in real punctuation, >=4 words',
                phrase_detector='all recurrent contiguous normalized 2+ word sequences, no punctuation/newline crossing',
                phrase_cluster_count=len(phrase_clusters),sentence_cluster_count=len(sentence_clusters),
                sentence_clusters=sentence_clusters,phrase_clusters=phrase_clusters,project_content_r1_r2_events=content_r1_r2,
                focal_phrase=focus,matched_context=contextual_support,
                attribution='descriptive structure only; other copies not manipulated')


if __name__=='__main__':
    plan=read(HERE/'input.json')
    case=plan['candidates'][CASE]
    result=build_clusters(plan['states'][CASE],case['step_index'],case['positions_by_arm'],
                          Tokenizer.from_file(str(TOKENIZER)))
    write(HERE/'e4_duplicate_clusters.json',result)
    print(result['sentence_cluster_count'],result['phrase_cluster_count'])
