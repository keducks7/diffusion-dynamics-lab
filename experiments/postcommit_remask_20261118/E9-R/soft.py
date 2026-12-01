"""Tokenization-aware warnings from observable IDs only."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import re

import e1
from tokenizers import Tokenizer
from legacy import VIEW,EOS,MASK,BANNED
TK=Tokenizer.from_file(str(VIEW/'tokenizer.json'))
SPECIAL={i for i,z in TK.get_added_tokens_decoder().items() if z.special}|{EOS,MASK,*BANNED}
from audit_trajectory import committed_runs

WORD=re.compile(e1.WORD)
HARD_BOUNDARY="'’-"

@lru_cache(maxsize=16384)
def parsed(ids):
    text=TK.decode(list(ids),skip_special_tokens=False)
    enc=TK.encode(text,add_special_tokens=False)
    return text,tuple(enc.ids)==ids and '\ufffd' not in text,tuple(enc.offsets)

def word_groups(ids,lo,hi,terminal,fully_aligned):
    """Coordinates are all verified against the explicit decoded context."""
    text,aligned,offsets=parsed(tuple(ids[lo:hi]))
    if not aligned:
        return
    group=[]
    prior=None
    for m in WORD.finditer(text):
        a,b=m.span()
        left=(a==0 and lo==0) or (a>0 and text[a-1] not in HARD_BOUNDARY)
        right=(b==len(text) and terminal) or (b<len(text) and text[b] not in HARD_BOUNDARY)
        coords=tuple(lo+i for i,(x,y) in enumerate(offsets) if y>x and x<b and y>a)
        contig=bool(coords) and coords==tuple(range(coords[0],coords[-1]+1))
        if not (left and right and contig):
            if group:
                yield group
            group=[]
            prior=None
            continue
        if prior is not None and any(not c.isspace() or c in '\n\r' for c in text[prior:a]):
            yield group
            group=[]
        group.append((m.group().casefold(),coords,'complete' if fully_aligned else 'partial'))
        prior=b
    if group:
        yield group

def lexical(ids):
    for lo,hi,terminal in committed_runs(ids,SPECIAL):
        yield from word_groups(ids,lo,hi,terminal,True)

def phrases(groups,minimum,maximum):
    for group in groups:
        for start in range(len(group)-minimum+1):
            for stop in range(start+minimum,min(start+maximum,len(group))+1):
                segment=group[start:stop]
                words=tuple(w for w,_,_ in segment)
                coords=tuple(sorted({p for _,pos,_ in segment for p in pos}))
                yield words,coords,segment

def local_occurrences(ids,policy):
    found=defaultdict(dict)
    rejected=[]
    valid_positions=set()
    n_runs=0
    minimum,maximum=policy['phrase_range_words']
    for lo,hi,terminal in committed_runs(ids,SPECIAL):
        n_runs+=1
        text,aligned,_=parsed(tuple(ids[lo:hi]))
        groups=[]
        if aligned:
            groups.extend(word_groups(ids,lo,hi,terminal,True))
        else:
            # The maximal observable run failed. Prove only words inside exactly
            # recoverable windows, with delimiters inside each window.
            for start in range(lo,hi):
                for stop in range(start+1,min(hi,start+policy['local_token_window_max'])+1):
                    groups.extend(word_groups(ids,start,stop,terminal and stop==hi,False))
            local_positions={p for group in groups for _,coords,_ in group for p in coords}
            rejected.append(dict(run=[lo,hi],unverified_positions=sorted(set(range(lo,hi))-local_positions),
                locally_certified_word_positions=sorted(local_positions),unmapped_text_preview=text))
        for group in groups:
            valid_positions.update(p for _,coords,_ in group for p in coords)
        for words,coords,segment in phrases(groups,minimum,maximum):
            if sum(w not in e1.FUNCTION for w in words)>=policy['minimum_content_words']:
                found[words].setdefault(coords,segment)
    return found,n_runs,rejected,valid_positions

def warnings(before,virtual,proposed,confidence,policy,d0):
    found,total,rejected,proved=local_occurrences(virtual,policy)
    unique=[]
    prior={(tuple(e['words']),tuple(e['first']),tuple(e['second'])) for e in d0
           if e['kind'] in ('Partial_R3','Sentence_R3')}
    for words,items in found.items():
        for first,second in combinations(sorted(items),2):
            coords=set(first+second)
            masked=sorted(p for p in coords if before[p]==MASK)
            original_ids=[virtual[p] for p in masked]
            confidence_list=[confidence[p] for p in masked]
            complete=[sum(all(before[p]!=MASK for p in ps) for _,ps,_ in items[copy]) for copy in (first,second)]
            strict=all(state=='complete' for ps in (first,second) for _,_,state in items[ps])
            evidence=dict(words=list(words),first=list(first),second=list(second),
                word_boundary=[items[first],items[second]],boundary_status='complete' if strict else 'partial',
                mask_positions=masked,mask_top1_ids=original_ids,mask_top1_probability=confidence_list,
                planned_positions=sorted(coords&set(proposed)),committed_words=complete,
                min_mask_confidence=min(confidence_list,default=None))
            if first[-1]>=second[0]:
                status='rejected_overlap'
            elif not masked:
                status='rejected_already_committed'
            elif not sum(complete):
                status='rejected_no_committed_word'
            elif (words,first,second) in prior:
                status='rejected_already_strict_D0'
            else:
                status='risk'
            unique.append(dict(evidence,status=status))
    # Keep nested candidates in the artifact, count each maximal event only once.
    unique.sort(key=lambda x:(-len(x['words']),x['first'],x['second']))
    retained=[]
    for candidate in unique:
        if candidate['status']!='risk':
            continue
        a,b=set(candidate['first']),set(candidate['second'])
        if any(a<=left and b<=right for left,right in retained):
            candidate['status']='rejected_nested'
        else:
            retained.append((a,b))
    for row in rejected:
        unique.append(dict(row,status='rejected_unparseable_full_run',boundary_status='unparseable'))
    return unique,total,rejected,proved
