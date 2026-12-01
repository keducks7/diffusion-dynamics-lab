"""Project lexical word boundaries over an observable, potentially masked state."""
from collections import defaultdict
import re

WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
FUNCTION=set('a an the this that these those in on at it its their of with is are was were be being been to from as and or but which who by for can could may has have had he she they there his her while during over under'.split())
INTENSIFIERS={'very','really','so','too','well','quite','much'}
MASK=126336
EOS=126348

def groups(tk,x,special):
    """Same strict run roundtrip and punctuation split as E9/E7 word_groups."""
    end=x.index(EOS) if EOS in x else len(x)
    start=None
    bad=[]
    out=[]
    for j in range(end+1):
        if j<end and x[j] not in special:
            if start is None:
                start=j
        elif start is not None:
            stop=j
            part=list(x[start:stop])
            text=tk.decode(part,skip_special_tokens=False)
            enc=tk.encode(text,add_special_tokens=False)
            if enc.ids!=part or '\ufffd' in text:
                bad.append([start,stop])
                start=None
                continue
            group=[]
            prev=None
            for m in WORD.finditer(text):
                a,b=m.span()
                left=(a==0 and start==0) or (a>0 and text[a-1] not in "'’-")
                right=(b==len(text) and stop==end) or (b<len(text) and text[b] not in "'’-")
                coords=tuple(start+i for i,(c,d) in enumerate(enc.offsets) if d>c and c<b and d>a)
                legal=bool(coords) and coords==tuple(range(coords[0],coords[-1]+1))
                if not (left and right and legal):
                    if group:out.append(group)
                    group=[];prev=None
                    continue
                if prev is not None and any(not c.isspace() or c in '\n\r' for c in text[prev:a]):
                    if group:out.append(group)
                    group=[]
                group.append((m.group().casefold(),coords))
                prev=b
            if group:out.append(group)
            start=None
    return out,bad

def content(word):
    return word not in FUNCTION and word not in INTENSIFIERS

def local(tk,x,special):
    reps={}
    pairs=set()
    seq,bad=groups(tk,x,special)
    for g in seq:
        w=[z[0] for z in g]
        for (a,u),(b,v) in zip(g,g[1:]):
            if u[-1]<v[0] and content(a) and content(b):
                pairs.add((a,b,u,v))
        for k in range(1,min(16,len(g)//2)+1):
            for i in range(len(g)-2*k+1):
                a=w[i:i+k]
                if a!=w[i+k:i+2*k] or not any(map(content,a)) or (k>1 and len(set(a))==1):
                    continue
                u=tuple(g[i:i+k]);v=tuple(g[i+k:i+2*k])
                if u[-1][1][-1]<v[0][1][0]:
                    reps[(f'R{min(k,2)}',tuple(a),tuple(j for _,ps in u for j in ps),
                          tuple(j for _,ps in v for j in ps))]=(u,v)
    return reps,pairs,bad

def risk(tk,x,positions,ids,special):
    before,_,_=local(tk,x,special)
    filled=x.copy()
    for j,id in zip(positions,ids,strict=True):
        assert x[j]==MASK
        filled[j]=id
    after,_,bad=local(tk,filled,special)
    available=[]
    for key,(a,b) in sorted(after.items()):
        if key in before:
            continue
        kind,words,first,second=key
        if all(x[j]==MASK for j in first+second):
            available.append(dict(kind=kind,words=list(words),first=list(first),second=list(second),
                ref=[],forming=list(second),k=0,remask=[],pending=list(first+second),
                observed_components=[],status='A_ALL_MASK_PLANNED'))
            continue
        for ref,forming,parts in ((first,second,b),(second,first,a)):
            if not all(x[j]!=MASK for j in ref):
                continue
            pending=[j for j in forming if x[j]==MASK]
            if not pending or not set(pending)&set(positions):
                continue
            remask=sorted({j for _,ps in parts if all(x[k]!=MASK for k in ps) for j in ps})
            available.append(dict(kind=kind,words=list(words),first=list(first),second=list(second),ref=list(ref),forming=list(forming),
                k=len(remask),remask=remask,pending=pending,observed_components=[j for j in forming if x[j]!=MASK],
                status='B_PARTIAL_COMMITTED' if remask else 'K0_SCHEDULE_ONLY',
                component_positions=[[term,list(ps)] for term,ps in parts]))
    return available,bad
