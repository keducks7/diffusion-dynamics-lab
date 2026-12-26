"""Join original sparse MASK-query statistics to online-frozen query keys."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

keys=defaultdict(set)
for line in sys.stdin:
    image,step,positions=json.loads(line)
    keys[image].update((step,p) for p in positions)
root=Path.cwd()/'run100/groups/block32_threshold_090/measured'
prefix=re.compile(rb'\{"forward":(\d+),"query":(\d+),')
def read_image(item):
    image, want=item
    path=root/f'block32_threshold_090__{image}.json.gz'
    with gzip.open(path,'rt') as source:
        digest=json.load(source)['attention_sha256']
    path=path.with_name(path.name.replace('.json.gz','.attention.jsonl.gz'))
    with path.open('rb') as source:
        d=hashlib.sha256()
        for b in iter(lambda:source.read(1024*1024),b''):d.update(b)
    assert d.hexdigest()==digest
    records=[]
    with gzip.open(path,'rb') as source:
        for line in source:
            found=prefix.match(line)
            if found:
                key=tuple(map(int,found.groups()))
                if key not in want:continue
                row=json.loads(line)
            else:
                row=json.loads(line)
                if (row['forward'],row['query']) not in want:continue
            if row['state']!='MASK':continue
            agg=lambda k: statistics.fmean(row[k]) if row.get(k) else None
            records.append([row['forward'],row['query'],row['layer'],agg('mass'),agg('visual_entropy'),agg('top05'),agg('drift')])
    return dict(image_id=image,source_sha=digest,queries=records)
with ThreadPoolExecutor(4) as pool:
    for result in pool.map(read_image,keys.items()):
        print(json.dumps(result,separators=(',',':')),flush=True)
