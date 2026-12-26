"""Attach separately sourced Oracle and matched wrong-color diagnostics."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from proposals import HERE,COLOR,components,layout,read_jsonl

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--proposals',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(HERE.parent/'EXP13-A'))
    from build import TOK
    human={r['image_id']:r for r in read_jsonl(HERE.parent/'EXP12/extra_controls.jsonl') if r.get('oracle')}
    review={int(r['image_id']):r for r in csv.DictReader(a.review.open())}
    plan=json.loads(a.proposals.read_text())
    for r in plan['rows']:
        r['review']=review.get(r['image_id'])
        r['diagnostic_status']={'F':'UNAVAILABLE_NO_ALIGNED_ARCHIVED_ORACLE','H':'UNAVAILABLE_NO_MATCHED_WRONG_COLOR'}
        if (r['review'] or {}).get('eligible')!='YES' or not r['layout']:
            continue
        c=r['case']
        oracle=human.get(r['image_id'])
        if oracle and oracle['frame']==c['frame']:
            sentence=oracle['alternative_sentence']
            units=components(sentence)
            f=layout(TOK,c,sentence,units) if units else None
            if f and len(f['ids'])==len(c['positions']['D']):
                r['F']=f['joint']
                r['diagnostic_status']['F']='ALIGNED_HISTORICAL_ORACLE'
        color=r['components'].get('color')
        if color and r['review'].get('wrong_color_absent')=='YES':
            replacement='blue' if color.casefold()=='red' else 'red'
            wrong=COLOR.sub(replacement,r['sentence'],count=1)
            units=components(wrong)
            h=layout(TOK,c,wrong,units) if units else None
            if h:
                e={int(j):v for j,v in r['layout']['joint'].items()}
                if h['joint'].keys()==e.keys() and h['joint']!=e:
                    r['H']=h['joint']
                    r['wrong_color_sentence']=wrong
                    r['diagnostic_status']['H']='SAME_COORDINATE_WRONG_ATTRIBUTE'
    with a.out.open('x') as out:
        json.dump(plan,out,indent=2,ensure_ascii=False)

if __name__=='__main__':
    main()
