"""Offline M0–M4 replay of the eleven archived QA paths."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path[:0]=[str(R/'VEGR-v2'),str(R/'EXP13-A')]
from build import TOK
from proposals import COLOR,WORD,components,layout,norm,read_jsonl,select

def entity_key(word):
    return re.sub(r"['’]s$", "",word.casefold())

def lexical_options(text,visible,normalize):
    ctx=' '.join(x['text'] for x in visible)
    seen={entity_key(m[0]) if normalize else m[0].lower() for m in WORD.finditer(ctx)}
    for m in re.finditer(r'[^.!?\n]+[.!?]',text):
        sentence=re.sub(r'^\s*(?:[-*]\s*|Answer:\s*)','',m[0],flags=re.I).strip()
        units=components(sentence)
        if units and (entity_key(units['entity']) if normalize else units['entity'].lower()) in seen:
            if f' {norm(sentence)} ' not in f' {norm(ctx)} ':
                yield dict(sentence=sentence,components=units,source='QA_FULL_SENTENCE',
                           evidence=[sentence],qa_chars=[m.start(),m.end()])

def short_answer(text,prompt,visible):
    answer=re.search(rf'(?im)^\s*(?:\*\*)?(?:(?:simple|final|short)\s+)?answer(?:\*\*)?\s*:\s*(?:\*\*)?({COLOR.pattern})\s*[.!]?\s*$',text)
    if not answer:
        return None
    reasoning=text[:answer.start()]
    matches=list(re.finditer(r'(?i)\b(?:colou?r) of the ([A-Za-z][A-Za-z -]{0,36}?)(?=[.,!?\n])',reasoning))
    if not matches:
        return None
    slot=matches[-1]
    entity=norm(slot[1])
    focus=prompt.split('Focus observation:',1)[-1].split('Already committed description:',1)[0]
    if len(entity.split())>3 or f' {entity} ' not in f' {norm(focus)} ':
        return None
    if not any(f' {entity} ' in f' {norm(v["text"])} ' for v in visible):
        return None
    sentence=f'The {entity} is {answer[1].lower()}.'
    units=components(sentence)
    if not units:
        return None
    return dict(sentence=sentence,components=units,source='QA_COLOR_SLOT_BOUND_TO_FOCUS',
                evidence=[slot[0],answer[0].strip()],qa_chars=[[slot.start(),slot.end()],[answer.start(),answer.end()]])

def semantic_duplicate(proposal,visible):
    candidate=proposal['sentence']
    units=proposal['components']
    entity=entity_key(units['entity'])
    color=units.get('color')
    if color:
        c=norm(candidate)
        owner=rf'(?:{re.escape(entity)} s hair color|{re.escape(entity)})'
        attribute=re.search(rf'\b{owner} (?:is|are) {re.escape(color.lower())}\b',c)
        if attribute:
            hair='hair color' in attribute[0]
            for row in visible:
                t=norm(row['text'])
                if f' {attribute[0]} ' in f' {t} ':
                    return 'SEMANTIC_COLOR_SAME_ENTITY',row['text']
                noun=rf'(?:{re.escape(entity)} s hair|hair of the {re.escape(entity)})' if hair else re.escape(entity)
                if re.search(rf'\b{re.escape(color.lower())} {noun}\b',t):
                    return 'SEMANTIC_ATTRIBUTIVE_COLOR_SAME_ENTITY',row['text']
    relation=re.search(rf"\b{re.escape(entity)} (?:is|stands|sits|rests) (?:positioned |located )?(beside|next to|near|under|below|behind) (?:the |a )?([a-z]+)\b",norm(candidate))
    if relation:
        location,noun=relation.groups()
        aliases={'beside':'(?:beside|next to)','next to':'(?:beside|next to)','under':'(?:under|below)','below':'(?:under|below)'}
        rel=aliases.get(location,location)
        for row in visible:
            if re.search(rf'\b{re.escape(entity)} (?:is|stands|sits|rests) (?:positioned |located )?{rel} (?:the |a )?{noun}\b',norm(row['text'])):
                return 'SEMANTIC_RELATION_SAME_ENTITIES',row['text']
    return None,None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cases=json.loads((R/'VEGR-v2/freeze.json').read_text())['cases']
    qa={r['image_id']:r for r in read_jsonl(R/'VEGR-v2/evidence/qa_results.jsonl')}
    assert len(cases)==len(qa)==11
    results=[]
    for c in cases:
        i=c['image_id']
        answer=qa[i]
        text=answer['text']
        visible=c['visible']
        exact=list(lexical_options(text,visible,False))
        lemma=list(lexical_options(text,visible,True))
        first,_=select(text,visible)
        assert first==(exact[0]['sentence'] if exact else None)
        slot=short_answer(text,answer['prompt'],visible)
        accumulated=lemma+([slot] if slot else [])
        for arm,options in [('M0',exact),('M1',lemma),('M2',accumulated),('M3',accumulated),('M4',accumulated)]:
            evaluated=[]
            accepted=None
            for proposal in options:
                coords=layout(TOK,c,proposal['sentence'],proposal['components'])
                blocked,duplicate=semantic_duplicate(proposal,visible) if arm in {'M3','M4'} else (None,None)
                reason=blocked or ('LAYOUT_ILLEGAL' if arm=='M4' and not coords else None)
                entry=dict(proposal,layout=coords,decision=reason or 'USABLE_BY_RULE',matched_visible_clause=duplicate)
                evaluated.append(entry)
                if not reason and accepted is None:
                    accepted=entry
            results.append(dict(image_id=i,stage=arm,selected=accepted,proposals=evaluated,
                                outcome='CANDIDATE' if accepted else ('ALL_CANDIDATES_REJECTED' if evaluated else 'NO_PARSE')))
    with a.out.open('x') as out:
        for row in results:
            out.write(json.dumps(row,ensure_ascii=False)+'\n')
    with a.out.with_suffix('.csv').open('x') as out:
        fields=('image_id','stage','outcome','candidate','source','layout_valid','rejected','other_candidates')
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        for r in results:
            chosen=r['selected'] or {}
            w.writerow(dict(image_id=r['image_id'],stage=r['stage'],outcome=r['outcome'],candidate=chosen.get('sentence'),
                            source=chosen.get('source'),layout_valid=bool(chosen.get('layout')),
                            rejected=' | '.join(v['decision'] for v in r['proposals'] if v['decision']!='USABLE_BY_RULE'),
                            other_candidates=len(r['proposals'])-(1 if chosen else 0)))

if __name__=='__main__':
    main()
