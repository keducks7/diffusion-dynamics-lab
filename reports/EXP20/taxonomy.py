"""Classify archived facts before any method result is consulted."""
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
R=H.parent
ARCH=R/'EXP4_EXP6_COCO100'
CLOSED=re.compile(r'[.!?][\s"”\')\]]*$')
DEPENDENT=re.compile(r'^(?:he|she|it|they|his|her|its|their|these|those|this|that|which|therefore|however|also|then|again)\b',re.I)
DETERMINATE={'supported','contradicted'}

def jl(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt') as f:
        return [json.loads(x) for x in f if x.strip()]

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def key(a):
    return a['visual_status'],a['fact']

def inventory(rows):
    return Counter(key(a) for row in rows for a in row['atoms'] if a['visual_status'] in DETERMINATE)

def load():
    native={r['image_id']:r for r in jl(R/'EXP13-A/native_projection.jsonl.gz')}
    atoms=defaultdict(list)
    for r in jl(ARCH/'atomic_mentions.jsonl'):
        atoms[r['image_id'],r['sentence']].append(r)
    docs={}
    for r in json.loads((ARCH/'review_text_index.json').read_text()):
        i=r['image_id']
        assert r['text']==native[i]['text']
        keys=set()
        spans=[]
        for j,s in enumerate(r['sent']):
            aa=atoms[i,j]
            assert aa and all(a['context']==s for a in aa)
            lo,hi=aa[0]['char_start'],aa[0]['char_end']
            assert r['text'][lo:hi]==s
            distinct=[a for a in aa if a['visual_status'] in DETERMINATE]
            repeats=[a for a in distinct if a['novelty']=='repeat']
            new=[a for a in aa if a['visual_status'] in {'supported','unverifiable'} and a['novelty']=='first']
            necessary=any(a['visual_status']=='necessary' for a in aa)
            unverifiable_missing=[a for a in new if a['visual_status']=='unverifiable']
            protected=[a for a in new if a['visual_status']=='supported']
            complete=bool(CLOSED.search(s.strip()))
            exact=s.strip().casefold() in keys
            has_error=any(a['visual_status']=='contradicted' for a in aa)
            opaque=any(a['visual_status'] in {'unparsed','non_visual'} for a in aa)
            safe_content=complete and not (new or necessary or opaque)
            if repeats and has_error:
                kind='T5'
            elif repeats and protected:
                kind='T3'
            elif repeats and safe_content:
                kind='T1' if exact else 'T2'
            elif necessary and (repeats or not protected):
                kind='T4'
            elif repeats:
                kind='UNRESOLVED_REPEAT'
            elif necessary:
                kind='T4'
            else:
                kind='NO_DETERMINATE_REPEAT'
            spans.append(dict(image_id=i,clause=j,start=lo,end=hi,text=s,atoms=aa,type=kind,
                              exact=exact,closed=complete,repeated_determinate=len(repeats),
                              repeated_keys=[key(a) for a in repeats],protected=[a['fact'] for a in protected],
                              unresolved_novel=[a['fact'] for a in unverifiable_missing],
                              necessary=necessary,safe_content=safe_content and bool(repeats),has_error=has_error))
            keys.add(s.strip().casefold())
        docs[i]=dict(text=r['text'],source_sha=native[i]['sha'],sentences=spans)
    assert len(docs)==100
    return docs

def main():
    ds=load()
    output=[]
    lines=[]
    for i,r in ds.items():
        for row in r['sentences']:
            output.append({k:v for k,v in row.items() if k!='atoms'})
            lines.append(row)
    write_csv(H/'EXP-A/clause_types.csv',output)
    (H/'EXP-A/clause_types.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in lines))
    counts=[]
    for k in ('T1','T2','T3','T4','T5','UNRESOLVED_REPEAT','NO_DETERMINATE_REPEAT'):
        rows=[r for r in lines if r['type']==k]
        counts.append(dict(type=k,images=len({r['image_id'] for r in rows}),clauses=len(rows),
                           determinate_repeated=sum(r['repeated_determinate'] for r in rows),
                           protected_supported=sum(len(r['protected']) for r in rows),
                           contains_necessary=sum(r['necessary'] for r in rows),
                           semantic_safe_delete_candidates=sum(r['safe_content'] for r in rows)))
    write_csv(H/'EXP-A/type_counts.csv',counts)
    totals=json.loads((ARCH/'semantic_totals.json').read_text())
    assert sum(x['determinate_repeated'] for x in counts)==totals['repeated_determinate']

if __name__=='__main__':
    main()
