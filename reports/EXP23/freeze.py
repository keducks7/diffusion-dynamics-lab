"""Freeze verified equal-grid candidates without reading intervention outputs."""
import argparse
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
REPORTS = HOME.parent
sys.path.insert(0, str(REPORTS / 'EXP13-A'))
from build import TOK, MASK, EOT, rows

smoke = next(r for r in json.loads((REPORTS / 'EXP22/EXP-A-Span-Audit/frozen_panel.json').read_text())['rows'] if r['key'] == '139623:11')
panel = json.loads((REPORTS / 'EXP18/frozen_panel.json').read_text())['rows']
native = {r['image_id']: r for r in rows(REPORTS / 'EXP13-A/native_projection.jsonl.gz')}
reviews = {
    'Y1': smoke['F_grid_witness'],
    'Y2': 'The station is centrally placed, and the train stands immediately in front of it.',
    'Y3': 'The train station occupies the middle of the scene and is built entirely of glass.',
}

def make(i, span, bounds, edits, frame):
    n = native[i]
    original = n['text']
    lo, hi = bounds
    lead = original[lo:hi][:len(original[lo:hi])-len(original[lo:hi].lstrip())]
    base = TOK.encode(original, add_special_tokens=False).ids
    assert base == n['ids'] and len(base) == 255 and [*range(span[0], span[-1]+1)] == span
    grid = {'Y0': {'text': original[lo:hi].strip(), 'ids': [base[j] for j in span]}}
    for k, text in edits.items():
        rewritten = original[:lo] + lead + text.strip() + original[hi:]
        got = TOK.encode(rewritten, add_special_tokens=False).ids
        assert len(got) == len(base) and got[:span[0]] == base[:span[0]] and got[span[-1]+1:] == base[span[-1]+1:], (i,k)
        assert TOK.decode(got) == rewritten and not any(t in (MASK,EOT) for t in got)
        grid[k] = {'text': text, 'ids': [got[j] for j in span]}
    changed = [j for j,a,b in zip(span,grid['Y0']['ids'],grid['Y1']['ids'],strict=True) if a!=b]
    if i == 139623:
        strengths = {'key':[204, 207], 'partial':list(range(204,210)), 'full':span}
    else:
        # Freeze a pair of differing interior tokens and a contiguous middle third. No outcome-based location choice.
        mid = (span[0]+span[-1])//2
        anchors = sorted(changed, key=lambda j: (abs(j-mid),j))
        width = min(len(span)-2,max(3,len(span)//3))
        start = max(span[0], mid-width//2)
        strengths = {'key':sorted(anchors[:2]), 'partial':list(range(start,start+width)), 'full':span}
    assert all(any(j not in p for j in changed) for k,p in strengths.items() if k!='full')
    return dict(image_id=i, target=span, source_sha=n['sha'], image_sha=n['image_sha'],
                budget=len(span), frame=frame, candidates=grid, missing=[k for k in ('Y2','Y3') if k not in grid],
                strengths=strengths)

p = argparse.ArgumentParser()
p.add_argument("--expand", action="store_true")
expand = p.parse_args().expand
variants = json.loads((HOME / "expansion_candidates.json").read_text()) if expand else {}
out = [make(139623, smoke['scope'], smoke['char_range'], reviews, smoke['selected']['frame'])]
for r in panel:
    c=r['case']
    edits = {'Y1': r['fixed_target']}
    for k,t in variants.get(str(c['image_id']),{}).items():
        try:
            make(c['image_id'],c['positions']['D'],r['char_range'],{'Y1':r['fixed_target'],k:t},c['frame'])
        except AssertionError as error:
            print('CONTROL_MISSING', c['image_id'], k, error)
        else:
            edits[k]=t
    try:
        out.append(make(c['image_id'],c['positions']['D'],r['char_range'],edits,c['frame']))
    except AssertionError as error:
        print('EXCLUDED',c['image_id'],str(error))
(HOME/('frozen_expanded.json' if expand else 'frozen.json')).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print([(r['image_id'],r['budget'],r['missing']) for r in out])
