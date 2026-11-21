"""Existing R1/R2/R3 definition, verbatim function snapshot."""
import collections,re

def content_metrics(text):
    # Lexical repetition proxy. Preserve numbers; punctuation/newlines/masks are
    # boundaries, rather than deleting them and joining unrelated code/text.
    text=text.casefold()
    word=r"[^\W_]+(?:['’\-][^\W_]+)*"
    units=[];current=[];previous=0
    for m in re.finditer(word,text.casefold(),re.UNICODE):
        gap=text[previous:m.start()]
        if current and any(not c.isspace() or c in '\n\r' for c in gap):
            units.append(current);current=[]
        current.append(m.group());previous=m.end()
    if current:units.append(current)
    n=sum(map(len,units));covered=set();offset=0;r1=False;r2=False
    for ws in units:
        for i in range(1,len(ws)):
            if ws[i]==ws[i-1]:r1=True;covered.update((offset+i-1,offset+i))
        for k in range(2,min(16,len(ws)//2)+1):
            for i in range(len(ws)-2*k+1):
                a=ws[i:i+k]
                if len(set(a))>1 and a==ws[i+k:i+2*k]:
                    r2=True;covered.update(range(offset+i,offset+i+2*k))
        offset+=len(ws)
    sentences=[]
    for s in re.split(r'[.!?。！？\n\r]+',text):
        ws=re.findall(word,s.casefold(),re.UNICODE)
        if len(ws)>=4:sentences.append(tuple(ws))
    repeated={s for s,c in collections.Counter(sentences).items() if c>1}
    # Coverage R1/R2 only; R3 sentence matching has a separate denominator.
    return dict(R1=r1,R2=r2,R3=bool(repeated),content_words=n,
                repeat_coverage_R1_R2=len(covered)/n if n else None,
                empty_content=n==0)
