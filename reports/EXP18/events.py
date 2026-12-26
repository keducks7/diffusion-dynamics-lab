"""Map reviewed narrative events to actual commit coordinates."""
import csv
from archive import H, TOK, get_positions, history, jl, panel, write_csv

def main():
    panel_rows=panel()
    hist={r['image_id']:r for r in history() if r['arm']=='B'}
    virtual=jl(H/'EXP-C/virtual_candidates.jsonl')
    details=[]
    for entry in csv.DictReader((H/'EXP-A/event_annotations.csv').open()):
        i=int(entry['image_id'])
        r=hist[i]; case=panel_rows[i]['case']
        s=set(case['positions']['D'])
        frame=case['frame']
        phrase=entry['phrase']
        text=r['text']
        lo=text.rindex(phrase)
        enc=TOK.encode(text,add_special_tokens=False)
        assert enc.ids==r['ids']
        ps=get_positions(enc,(lo,lo+len(phrase)))
        hard={int(j):t for j,t in r['hard'].items()}
        first={j:(frame-1,'EXPLICIT_ANCHOR') for j in hard}
        for k,z in enumerate(r['trace'],frame):
            for j,t in z['writes']:
                first[j]=(k,'NATURAL')
        natural=[first[j][0] for j in ps if j in first and j not in hard]
        unknown=[j for j in ps if j not in first]
        blocks=sorted({j//32 for j in ps})
        seen=[x['clock'] for x in virtual if x['arm']=='B' and x['image_id']==i and phrase.casefold() in x['target_text'].casefold()]
        details.append(dict(entry,positions=ps,anchor_positions=sorted(set(ps)&hard.keys()),natural_positions=sorted(set(ps)&first.keys()-hard.keys()),
                            blocks=blocks,span_overlap=len(s.intersection(ps)),span_n=len(ps),
                            first_exact_target_virtual_forward=min(seen) if seen else 'NO_EXACT_OBSERVATION',
                            first_natural_write=min(natural) if natural else None,
                            completion_forward=max(first[j][0] for j in ps) if not unknown else None,
                            location='TARGET' if set(ps)<=s else 'CROSSES_TARGET' if s.intersection(ps) else 'OUTSIDE'))
    write_csv(H/'EXP-A/fact_timeline.csv',details)

if __name__=='__main__':
    main()
