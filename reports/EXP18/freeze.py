"""Freeze EXP18's seven unchanged Oracle assignments and offline edit controls."""
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK

VARIABLE_OLD={
    261757:'Red patches show through the pale melted toppings near the center.',
    386912:'At the left edge of the photo, a lamp with a warm yellow shade sits beside the computer.',
    405444:'The left pizza has green toppings, while the right one has red and orange toppings.',
}
SOURCE_V0=R/'VEGR-v0/freeze.json'
SOURCE_17=R/'EXP17/EXP-A/frozen_plan.json'

def encode(s):
    return TOK.encode(s,add_special_tokens=False).ids

def main():
    rows=[]
    for source in (SOURCE_V0,SOURCE_17):
        for r in json.loads(source.read_text())['rows']:
            c=r['case']
            span=c['positions']['D']
            native=c['native_text']
            ni=encode(native)
            assert span==list(range(span[0],span[-1]+1))
            assert set(span)<=set(range(c['block_start'],c['block_end']))
            if source==SOURCE_V0:
                lo,hi=c['native_span_chars']
                fact=r['witness']
                sep=' ' if native[lo:hi].startswith(' ') else ''
                fixed=native[:lo]+sep+fact+native[hi:]
                variable=native[:lo]+sep+VARIABLE_OLD[c['image_id']]+native[hi:]
                hard={str(j):t for part in r['anchors'] for j,t in zip(part['positions'],part['ids'],strict=True)}
            else:
                lo,hi=c['lo'],c['hi']
                fact=r['oracle_fact']
                fixed=r['grid_edit']
                variable=r['direct_edit']
                hard=r['E']
            nw=encode(fixed)
            assert len(nw)==len(ni)==255 and ni[:span[0]]==nw[:span[0]] and ni[span[-1]+1:]==nw[span[-1]+1:]
            assert [nw[j] for j in span]==r['oracle_ids']
            assert all(nw[int(j)]==t for j,t in hard.items())
            assert 0<len(hard)<len(span)
            target=fixed[lo:len(fixed)-(len(native)-hi)].strip()
            rows.append(dict(case=c,source='VEGR-v0' if source==SOURCE_V0 else 'EXP17',old_ids=r['old_ids'],
                             oracle_ids=r['oracle_ids'],hard=hard,oracle_fact=fact,fixed_text=fixed,variable_text=variable,
                             fixed_target=target,variable_target=variable[lo:len(variable)-(len(native)-hi)].strip(),
                             char_range=[lo,hi],local_mask_after_anchor=len(span)-len(hard)))
    with (H/'frozen_panel.json').open('x') as out:
        json.dump(dict(rows=rows,source_sha={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in (SOURCE_V0,SOURCE_17)}),out,ensure_ascii=False,indent=2)

if __name__=='__main__':
    main()
