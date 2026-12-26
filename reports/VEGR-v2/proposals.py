"""Frozen rule-based candidate selection and word-aligned anchor construction."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
WORD=re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
VERB=re.compile(r"\b(is|are|has|have|wears?|holds?|stands?|sits?|leans?|rests?|lies?|walks?|runs?|faces?|looks?|hangs?|carries|rides?|contains?|supports?)\b",re.I)
REL=re.compile(r"\b(next to|near|beside|behind|under(?:neath)?|above|below|on top of|in front of|to the (?:left|right) of|over|on|inside|toward|between|at)\b",re.I)
COLOR=re.compile(r"\b(red|blue|yellow|green|orange|pink|purple|black|white|brown|grey|gray|beige|silver)\b",re.I)
STOP=set("a an the of to in and for by at this that image picture photo scene visible front background foreground left right is are has have it they he she there with on as very side middle middle part".split())

def norm(text):
    return ' '.join(WORD.findall(text.casefold()))

def components(sentence):
    if not sentence.endswith('.') or not 4<=len(WORD.findall(sentence))<=34:
        return None
    if re.search(r"\b(?:maybe|possibly|probably|apparently|appears?|seems?|suggests?|likely|might|could|unclear|unknown|answer|question|description|image shows|can see)\b",sentence,re.I):
        return None
    if re.search(r"[,;:]|\b(?:but|because|which|while)\b",sentence,re.I):
        return None
    v=VERB.search(sentence)
    if not v:
        return None
    subject=sentence[:v.start()]
    if not subject.strip() or re.match(r"^(?:It|They|There|He|She|This|That|These|Those|I|We|You)\b",subject):
        return None
    entities=[m for m in WORD.finditer(subject) if m[0].lower() not in STOP and not COLOR.fullmatch(m[0])]
    if not entities:
        return None
    entity=entities[0]
    r=REL.search(sentence,v.end())
    col=COLOR.search(sentence,v.end()) or COLOR.search(subject)
    after=[m for m in WORD.finditer(sentence,v.end()) if m[0].lower() not in STOP]
    if not after and not col:
        return None
    key=col or (after[-1] if after else None)
    if r:
        cue=next(m for m in WORD.finditer(sentence,r.start()) if m.end()<=r.end())
        kind='Relation'
        objects=[m for m in after if m.start()>=r.end()]
        if objects:
            key=objects[-1]
    elif v[0].lower() not in {'is','are','has','have'}:
        cue=v
        kind='Action'
    else:
        cue=after[0] if after else col
        kind='Attribute'
    if key is None or cue is None:
        return None
    core=(key.start(),key.end())
    return dict(type=kind,entity=entity[0],single=[core],
                joint=list(dict.fromkeys([core,(entity.start(),entity.end()),(cue.start(),cue.end())])),
                color=col[0] if col else None)

def select(text,visible):
    visible_text=' '.join(v['text'] for v in visible)
    seen=set(norm(visible_text).split())
    for raw in re.findall(r'[^.!?\n]+[.!?]',text):
        sentence=re.sub(r'^\s*(?:[-*]\s*|Answer:\s*)','',raw,flags=re.I).strip()
        units=components(sentence)
        if not units or units['entity'].lower() not in seen:
            continue
        if f" {norm(sentence)} " in f" {norm(visible_text)} ":
            continue
        return sentence,units
    return None,None

def layout(tok,c,sentence,units):
    left=' ' if c['native_text'][c['lo']:c['hi']].startswith(' ') else ''
    enc=tok.encode(left+sentence,add_special_tokens=False)
    span=c['positions']['D']
    if len(enc.ids)>len(span) or tok.decode(enc.ids,skip_special_tokens=False)!=left+sentence:
        return None
    def indices(unit):
        b,e=(v+len(left) for v in unit)
        selected=[i for i,(lo,hi) in enumerate(enc.offsets) if lo<e and hi>b]
        if not selected or not all(lo>=b or (left+sentence)[lo:b].isspace() for lo,hi in (enc.offsets[i] for i in selected)):
            return []
        if any(enc.offsets[i][1]>e for i in selected):
            return []
        return selected
    def hard(groups):
        out={}
        for unit in groups:
            positions=indices(unit)
            if not positions:
                return {}
            out.update({span[i]:enc.ids[i] for i in positions})
        return out
    d,e=hard(units['single']),hard(units['joint'])
    if not d or not d.keys()<e.keys() or len(e)>=len(span) or any(x in {126080,126081,126336,126346,126347,126348} for x in e.values()):
        return None
    return dict(single=d,joint=e,ids=enc.ids)

def read_jsonl(path):
    return [json.loads(line) for line in path.open() if line.strip()]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--qa',type=Path,required=True)
    p.add_argument('--review',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    base=json.loads((HERE/'freeze.json').read_text())['cases']
    qa={x['image_id']:x for x in read_jsonl(a.qa)}
    verdicts={}
    if a.review:
        verdicts={int(r['image_id']):r for r in csv.DictReader(a.review.open())}
    import sys
    sys.path.insert(0,str(HERE.parent/'EXP13-A'))
    from build import TOK
    rows=[]
    for c in base:
        i=c['image_id']
        answer=qa.get(i)
        sentence,units=select(answer['text'],c['visible']) if answer else (None,None)
        anchors=layout(TOK,c,sentence,units) if units else None
        direct=None; grid=False
        if sentence:
            previous=c['native_text']
            direct=previous[:c['lo']]+(' ' if previous[c['lo']:c['hi']].startswith(' ') else '')+sentence+previous[c['hi']:]
            d=TOK.encode(direct,add_special_tokens=False).ids
            n=TOK.encode(previous,add_special_tokens=False).ids
            s=c['positions']['D']
            grid=len(d)==len(n) and d[:s[0]]==n[:s[0]] and d[s[-1]+1:]==n[s[-1]+1:]
        rows.append(dict(image_id=i,case=c,sentence=sentence,components=units,layout=anchors,direct=direct,grid=grid,
                         review=verdicts.get(i),qa_status=answer.get('status') if answer else 'NOT_RUN'))
    payload=dict(protocol_sha=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),rows=rows)
    with a.out.open('x') as out:
        json.dump(payload,out,ensure_ascii=False,indent=2)

if __name__=='__main__':
    main()
