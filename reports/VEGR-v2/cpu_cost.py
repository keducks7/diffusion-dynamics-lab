"""Measure the frozen selector and layout without changing either rule."""
import csv
import json
import sys
from time import perf_counter

from proposals import HERE, layout, read_jsonl, select

sys.path.insert(0,str(HERE.parent/'EXP13-A'))
from build import TOK

def main():
    archive={r['image_id']:r for r in read_jsonl(HERE/'evidence/qa_results.jsonl')}
    frozen=json.loads((HERE/'EXP-A/proposals.json').read_text())['rows']
    rows=[]
    for row in frozen:
        i=row['image_id']
        case=row['case']
        start=perf_counter()
        sentence,units=select(archive[i]['text'],case['visible'])
        screening=perf_counter()-start
        constructed=None
        layout_s=0.0
        if units:
            start=perf_counter()
            constructed=layout(TOK,case,sentence,units)
            layout_s=perf_counter()-start
        assert sentence==row['sentence']
        assert json.loads(json.dumps(constructed))==row['layout']
        rows.append(dict(image_id=i,screening_s=screening,anchor_layout_s=layout_s,layout_attempted=bool(units)))
    with (HERE/'EXP-A/candidate_cpu_cost.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
