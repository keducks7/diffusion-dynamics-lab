"""Add reviewed unique outputs by immutable text hash prefix."""
import csv,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
raw=list(csv.DictReader((root/'review_queue.csv').open()))
dst=root/'quality_annotations.csv'
with dst.open() as f:before={r['text_sha256'] for r in csv.DictReader(f)}
with dst.open('a',newline='') as f:
    w=csv.DictWriter(f,['image_id','text_sha256','quality','note'])
    for line in sys.stdin:
        h,quality,note=line.rstrip('\n').split('\t',2)
        [r]=[x for x in raw if x['text_sha256'].startswith(h)]
        if r['text_sha256'] not in before:
            w.writerow(dict(image_id=r['image_id'],text_sha256=r['text_sha256'],quality=quality,note=note))
