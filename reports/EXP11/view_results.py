import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer

p=argparse.ArgumentParser()
p.add_argument('result',type=Path)
p.add_argument('--arms-only',action='store_true')
args=p.parse_args()
root=Path.cwd()
tok=Tokenizer.from_file(str(root/'profile/paper_model/tokenizer.json'))
config=json.loads((root/'EXP11/experiment_config.json').read_text())
cases={c['image_id']:c for c in config['cases']}
for line in args.result.open():
    row=json.loads(line)
    if 'arm' not in row or args.arms_only and row['arm']=='A':
        continue
    cond=row.get('condition','Real')
    case=cases[row['image_id']]
    print(f"{row['image_id']} {row['arm']} {cond} {row['status']} {row.get('nfe')}F")
    if 'ids' not in row:
        continue
    positions=row['requested_span'] or case['positions']
    lo,hi=min(positions),max(positions)+1
    ids=row['ids']
    print('Span:',tok.decode(ids[lo:hi],skip_special_tokens=False))
    print('Context:',tok.decode(ids[max(0,lo-10):hi+18],skip_special_tokens=False))
    print('Outside:',len(row['changes_outside_span']),'EOT:',row['eot'],'MASK:',row['remaining_mask'])
