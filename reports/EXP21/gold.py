"""Development calibration targets and post-run evaluation mapping only."""
import sys
from pathlib import Path

from common import H,R,jl

sys.path.insert(0,str(R/'EXP20'))
from taxonomy import load

def mapped(doc,r):
    touched=[s for s in doc['sentences'] if max(s['start'],r['start'])<min(s['end'],r['end'])]
    ns=doc['text']
    if not touched:
        return []
    if ns[touched[0]['start']:r['start']].strip() or ns[r['end']:touched[-1]['end']].strip():
        return []
    return touched

def calibrate_labels():
    from common import dump
    docs=load()
    rows=jl(H/'evidence/runtime_candidates.jsonl')
    keep=[]
    for r in rows:
        if r['split']!='dev':
            continue
        s=mapped(docs[r['image_id']],r)
        safe=bool(s) and all(x['safe_content'] for x in s)
        keep.append(dict(image_id=r['image_id'],j=r['j'],safe=safe,scope='DEVELOPMENT_ONLY'))
    dump(H/'EXP-A/development_labels.jsonl',keep)

if __name__=='__main__':
    calibrate_labels()
