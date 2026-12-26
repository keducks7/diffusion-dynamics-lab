"""Extract actual historical trajectory fields without transferring attention matrices."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

def main(root):
    groups=Path(root)/'groups'
    for name in ('full_top1','full_fixed_s128','block32_top1','block32_threshold_090'):
        for p in sorted((groups/name/'measured').glob('*.json.gz')):
            with gzip.open(p,'rt') as f:
                r=json.load(f)
            frames=[]
            for f in r['trace']:
                predictions=f.get('predictions') or []
                frames.append(dict(t=f['forward'],block=f['block_start'],before=f['before'],after=f['after'],
                                   virtual=f.get('virtual'),plan=f.get('selected'),eligible=f.get('eligible'),
                                   writes=f['writes'],fallback=f['fallback'],p=[(q['pos'],q['p_max']) for q in predictions],
                                   entropy=[(q['pos'],round(q['entropy'],6)) for q in predictions],eot_after=f.get('eot_after')))
            subset={k:r.get(k) for k in ('L','B','S','tau','image_id','image_sha256','text','ids','raw_ids','nfe','geometry','runtime',
                                         'attention_sha256','generation_seconds','prefill_seconds','peak_reserved_mib')}
            data=dict(config=name,original_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),frames=frames,**subset)
            print(json.dumps(data,separators=(',',':')))
if __name__=='__main__':
    main(sys.argv[1])
