"""Oracle direct deletion and manually reviewed mixed-clause semantic merge."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from taxonomy import ARCH,DEPENDENT,H,R,inventory,jl,key,load,write_csv

sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,content_metrics

def strict_r3(text):
    items=Counter()
    for m in re.finditer(r'[^.!?。！？\n\r]+[.!?。！？](?![.!?。！？])',text):
        words=tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*",m[0].casefold()))
        if len(words)>=4:
            items[words]+=1
    return sum(v-1 for v in items.values())

def delta_counts(before,after):
    old,new=inventory(before),inventory(after)
    o={k for status,k in old if status=='supported'}
    n={k for status,k in new if status=='supported'}
    return dict(redundant_determinate=sum(v-1 for v in new.values()),
                determinate_mentions=sum(new.values()),redundant_ratio=(sum(v-1 for v in new.values())/sum(new.values())) if new else None,
                unique_correct=len(n),preserved_correct=len(o&n),native_correct=len(o),
                lost_correct=sorted(o-n),new_correct=sorted(n-o),
                new_errors=sorted(k for status,k in new.keys()-old.keys() if status=='contradicted'),
                error_mentions=sum(v for (status,k),v in new.items() if status=='contradicted'))

def deletion_flags(rows):
    removed={}
    next_keep=None
    for r in reversed(rows):
        j=r['clause']
        if r['safe_content'] and next_keep is not None and DEPENDENT.match(next_keep['text'].strip()):
            removed[j]='KEEP_DEPENDENT_SUCCESSOR'
        elif r['safe_content']:
            removed[j]='DELETE'
            continue
        next_keep=r
    return removed

def edit(doc,flags,merges,arm):
    native=doc['text']
    sentences=doc['sentences']
    actions=[]
    kept=[]
    cursor=0
    output=[]
    for segment in sentences:
        i=segment['image_id'];j=segment['clause']
        start,end=segment['start'],segment['end']
        k=(i,j)
        action=flags.get(j)
        if action=='DELETE':
            actions.append(dict(clause=j,action='DELETED',old=segment['text'],type=segment['type'],char_start=start,char_end=end,
                                removed_repeated=segment['repeated_determinate']))
            output.append(native[cursor:start])
            cursor=end
            continue
        if arm=='D' and k in merges:
            assert segment['type']=='T3'
            m=merges[k]
            updated=m['replacement']
            assert updated.endswith('.')
            assert not DEPENDENT.match(updated) or updated.startswith('She is')
            kept_atoms=[r for r in segment['atoms'] if r['novelty']!='repeat']
            assert all(a['fact'] in {b['fact'] for b in kept_atoms} for a in segment['atoms'] if a['visual_status']=='supported' and a['novelty']=='first')
            sep=segment['text'][:len(segment['text'])-len(segment['text'].lstrip())]
            output.append(native[cursor:start]+sep+updated)
            cursor=end
            kept.append(dict(segment,text=sep+updated,atoms=kept_atoms))
            actions.append(dict(clause=j,action='MERGED',old=segment['text'],new=updated,type=segment['type'],
                                char_start=start,char_end=end,removed_repeated=segment['repeated_determinate'],reason=m['reason']))
        else:
            kept.append(segment)
            if action:
                actions.append(dict(clause=j,action=action,old=segment['text'],type=segment['type'],char_start=start,char_end=end,removed_repeated=0))
    output.append(native[cursor:])
    text=''.join(output)
    expected=[r['text'].strip() for r in kept]
    pointer=0
    for sentence in expected:
        left=text.index(sentence,pointer)
        pointer=left+len(sentence)
    original_set={key(r) for s in sentences for r in s['atoms'] if r['visual_status'] in {'supported','unverifiable'}}
    edited_set={key(r) for s in kept for r in s['atoms'] if r['visual_status'] in {'supported','unverifiable'}}
    assert original_set==edited_set,(arm,i,original_set-edited_set)
    return text,kept,actions

def main():
    docs=load()
    merges={(int(r['image_id']),int(r['clause'])):r for r in csv.DictReader((H/'EXP-B/merge_plan.csv').open())}
    assert set(merges)=={(i,r['clause']) for i,doc in docs.items() for r in doc['sentences'] if r['type']=='T3'}
    records=[]
    logs=[]
    out=[]
    for i,doc in docs.items():
        flags=deletion_flags(doc['sentences'])
        before=delta_counts(doc['sentences'],doc['sentences'])
        for arm in ('A','C','D'):
            text,kept,actions=(doc['text'],doc['sentences'],[]) if arm=='A' else edit(doc,flags,merges,arm)
            d=delta_counts(doc['sentences'],kept)
            changed=text!=doc['text']
            cm=content_metrics(text)
            improves=d['redundant_determinate']<before['redundant_determinate'] and not (d['lost_correct'] or d['new_errors'])
            original_fragment=not re.search(r'[.!?]\s*$',doc['text'])
            # Existing opening and ending fragments stay outside the quality credit.
            assert not (not original_fragment and not re.search(r'[.!?]\s*$',text))
            r=dict(image_id=i,arm=arm,status='ARCHIVE' if arm=='A' else 'OFFLINE_EDITED' if changed else 'ARCHIVE_IDENTITY',
                   source_sha=doc['source_sha'],R1=cm['R1'],R2=cm['R2'],R3=strict_r3(text)>0,
                   R3_copies=strict_r3(text),token_length=len(TOK.encode(text,add_special_tokens=False).ids),
                   original_redundant=before['redundant_determinate'],new_gpu_forward=0,
                   strict_faithful_improvement=improves,existing_terminal_fragment=original_fragment,
                   language_review='CONSERVATIVE_BOUNDARY_AND_REFERENCE_SCREEN_PLUS_ASSISTANT_MERGE' if arm!='A' else 'ARCHIVE',
                   removed_clauses=sum(x['action']=='DELETED' for x in actions),
                   merged_clauses=sum(x['action']=='MERGED' for x in actions),**d)
            records.append(r)
            out.append(dict(r,text=text))
            logs.extend(dict(image_id=i,arm=arm,**o) for o in actions)
    write_csv(H/'EXP-B/offline_metrics.csv',records)
    write_csv(H/'EXP-B/edit_audit.csv',logs)
    (H/'EXP-B/offline_outputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))

if __name__=='__main__':
    main()
