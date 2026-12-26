"""Flag sentence pairs for visual review using the archived CPU M0-M4 models."""
from pathlib import Path
import gzip
import json
import sys

H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'EXP24'),str(H.parent/'EXP13-A')]
from semantic_screen import screen

with (H/'review_queue.jsonl').open() as f:
    pending=[x for line in f if (x:=json.loads(line))['review_status']=='PENDING']
target=H/'semantic_sentence_candidates.jsonl.gz'
tmp=target.with_suffix('.partial')
with gzip.open(tmp,'wt',compresslevel=3) as out:
    for start in range(0,len(pending),48):
        chunk=pending[start:start+48]
        adapted=[dict(config=x['review_key'],image_id=x['image_id'],text=x['text'],
                      panel='EXP25-A',output_status='COMPLETE') for x in chunk]
        for r in screen(adapted):
            r['review_key']=r.pop('config')
            out.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        print('CPU candidate screening',min(start+48,len(pending)),len(pending),flush=True)
tmp.replace(target)
