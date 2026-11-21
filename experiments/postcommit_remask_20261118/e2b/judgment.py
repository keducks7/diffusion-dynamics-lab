"""Conservative token-anchored judgment shared by the GPU gates and CPU report."""
import re

from e1 import WORD, align, content_metrics, map_events, spans


def words(text):
    return re.findall(WORD,text.casefold(),re.UNICODE)


def event_signature(event):
    return (event['kind'],tuple(event.get('words') or event.get('matched_text','').strip()))


def event_coords(event):
    if event['type']=='P':
        return (set(event['run_legal_positions']),)
    return tuple(set(event[key]) for key in ('first_token_overlaps','later_token_overlaps'))


def correspond(a,b):
    return (event_signature(a)==event_signature(b) and
            all(x&y for x,y in zip(event_coords(a),event_coords(b),strict=True)))


def assess(tk,state,result):
    raw=result['raw_ids_after']
    text=result['metrics_after']['text']
    end=state['eos_position']
    assert tk.decode(raw[:end],skip_special_tokens=True)==text
    post=align(tk,text,raw[:end],True)
    old=state['events']
    current=spans(text)
    map_events(current,post)
    target=state['target']
    signature=event_signature(target)
    old_repeats=[e for e in old if event_signature(e)==signature]
    after_repeats=[e for e in current if event_signature(e)==signature]
    known=post['roundtrip_exact'] and all(e['mapped'] for e in after_repeats)
    snippets=[]
    eliminated=None
    relocated=None
    same_words=None
    if known:
        for group in event_coords(target):
            offsets=[post['layout_offsets'][p] for p in sorted(group)]
            if not all(hi>lo for lo,hi in offsets):
                known=False
                break
            snippets.append(text[min(a for a,b in offsets):max(b for a,b in offsets)])
    if known:
        same_words=words(snippets[0])==words(snippets[1])==target['words']
        eliminated=not same_words and not any(correspond(target,e) for e in after_repeats)
        relocated=eliminated and any(not any(correspond(o,e) for o in old_repeats) for e in after_repeats)
    result_metrics=dict(target_sentence_repeat_eliminated=eliminated,
        global_r3_free=not content_metrics(text)['R3'],same_sentence_repeat_relocated=relocated,
        after_roundtrip_exact=post['roundtrip_exact'],target_anchor_mapping_known=known,
        normalized_target_copies_unchanged=same_words,post_anchor_texts=snippets,
        post_target_signature_event_count=len(after_repeats),
        normalized_full_text_changed=words(state['original_text'])!=words(text),
        word_count_change=len(words(text))-len(words(state['original_text'])),
        visual_quality='pending_review')
    for label in ('R1','R2','R3','P'):
        before_list=[e for e in old if (e['type']=='P' if label=='P' else e['kind']==label)]
        after_list=[e for e in current if (e['type']=='P' if label=='P' else e['kind']==label)]
        assessable=not before_list or not after_list or post['roundtrip_exact']
        after_new=any(not any(correspond(b,e) for b in before_list) for e in after_list)
        result_metrics['new_punctuation_repeat' if label=='P' else f'new_{label.lower()}']=after_new if assessable else None
    return result_metrics
