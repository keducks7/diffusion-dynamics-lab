"""Verify every executed write and preserve forced versus model-produced token IDs."""
import csv
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'EXP13-A'))
from build import EOT,MASK,TOK

def main():
    plan={x['case']['image_id']:x for x in json.loads((H/'EXP-A/frozen_plan.json').read_text())['rows']}
    source=H/'evidence/reconstruction_results.jsonl'
    rows=[]; measures=[]
    for line in source.open():
        r=json.loads(line)
        i=r['image_id']
        arm=r['arm']
        item=plan[i]
        c=item['case']
        span=c['positions']['D']
        hard={int(j):t for j,t in (r.get('hard') or {}).items()}
        state=c['before'].copy()
        if arm!='Native':
            for j in c['remasked']['D']:
                assert state[j]!=MASK
                state[j]=MASK
            for j,t in hard.items():
                assert state[j]==MASK
                state[j]=t
            assert r['start_state']==state
        assert len(r['trace'])==r['nfe']<=c['remaining_nfe']
        per_block={c['block_start']:c['used_in_active_block']}
        actual={}
        for n,step in enumerate(r['trace'],1):
            block=step['block_start']
            per_block[block]=per_block.get(block,0)+1
            assert per_block[block]<=32
            if 'before' in step:
                assert step['before']==state
            eot=state.index(EOT) if EOT in state else 256
            for j,t in step['writes']:
                assert state[j]==MASK and block<=j<block+32 and j<=eot
                actual[j]=n
                state[j]=t
        assert state==r['raw_ids']
        assert sum(t==MASK for t in r['ids'])==r.get('body_masks',r.get('mask_count'))
        text=TOK.decode(r['ids'],skip_special_tokens=True)
        assert text==r['text']
        old=TOK.encode(c['native_text'],add_special_tokens=False).ids
        outside=[j for j in range(max(len(old),len(r['ids']))) if j not in span and old[j:j+1]!=r['ids'][j:j+1]]
        for j in span:
            if arm=='Native':
                continue
            n=actual.get(j)
            rows.append(dict(image_id=i,arm=arm,position=j,preforce_id=c['before'][j],native_final_id=item['old_ids'][j-span[0]],
                             hard_write=j in hard,explicit_id=hard.get(j),natural_forward=n,final_id=state[j],
                             token=TOK.decode([state[j]],skip_special_tokens=False),oracle_reference_id=item['oracle_ids'][j-span[0]]))
        measures.append(dict(image_id=i,arm=arm,logical_remaining_budget=c['remaining_nfe'],physical_forwards=r['nfe'],
                             body_masks=sum(t==MASK for t in r['ids']),hard_writes=len(hard),natural_writes=len(actual),
                             beyond_target_changed=outside,archive_match=text==c['native_text']))
    for file,records in [('token_writes.csv',rows),('branch_validation.csv',measures)]:
        with (H/'EXP-A'/file).open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    print('Verified',len(measures),'live branches and',len(rows),'target token records.')

if __name__=='__main__':
    main()
