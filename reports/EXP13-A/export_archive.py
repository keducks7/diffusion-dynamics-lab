"""Export source-verified native states without invoking the model."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
MASK = 126336
group = 'block32_threshold_090'
summary = json.loads((ROOT/'summaries_20261212/per_image.json').read_bytes())
for entry in summary[group]:
    path = ROOT/'run100/groups'/group/'measured'/(entry['path']+'.json.gz')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == entry['record_sha256']
    with gzip.open(path, 'rt') as stream:
        source = json.load(stream)
    previous = [MASK]*source['L']
    frames = []
    for t, frame in enumerate(source['trace'], 1):
        before, after, virtual = (frame[k] for k in ('before','after','virtual'))
        assert frame['forward'] == t and before == previous
        assert len(before) == len(after) == len(virtual) == source['L']
        assert all(x == MASK or x == y == z for x,y,z in zip(before, after, virtual))
        writes = [[j, y] for j,(x,y) in enumerate(zip(before,after)) if x == MASK and y != MASK]
        eligible = frame['eligible']
        prediction = {p['pos']:p for p in frame.get('predictions', [])}
        assert all(before[j] == MASK and frame['block_start'] <= j < frame['block_start']+32 for j in eligible)
        assert all(p['native_top1'] == virtual[j] and before[j] == MASK for j,p in prediction.items())
        assert all(j in eligible and virtual[j] == value for j,value in writes)
        frames.append(dict(t=t,block=frame['block_start']//32,virtual=virtual,eligible=eligible,writes=writes,
                           stats=[(j,p['p_max'],p['entropy']) for j in eligible if (p:=prediction.get(j))]))
        previous = after
    assert len(frames)==source['nfe'] and previous==source['raw_ids']
    print(json.dumps(dict(image_id=entry['image_id'], image_sha=source['image_sha256'], sha=sha,
                          text=source['text'], ids=source['ids'], raw_ids=previous, frames=frames),
                     separators=(',',':')),flush=True)
