"""Freeze state selection before any GPU output for EXP26–28."""
import csv,gzip,hashlib,json,random
from pathlib import Path
H=Path(__file__).resolve().parent.parent
B=H/'EXP25-B'
A=B/'evidence/native_archive/paths/C6'
with (H/'EXP25-A/overlap.csv').open() as f:
    historical={int(x['image_id']) for x in csv.DictReader(f) if x['seen_in_coco100']=='True'}
with (B/'event_timeline.csv').open() as f:
    events=[x for x in csv.DictReader(f) if x['config']=='C6' and int(x['image_id']) not in historical]
cache={}
def native(r):
    i=int(r['image_id'])
    if i not in cache:
        path=A/f'{i}.json.gz'
        blob=path.read_bytes()
        assert hashlib.sha256(blob).hexdigest()==r['trace_sha256']
        cache[i]=json.loads(gzip.decompress(blob))
    return cache[i]
def coords(r,name):
    return json.loads(r[name+'_positions'])
def row(r,frame,kind):
    n=native(r)
    tgt=coords(r,'target')
    fr=n['trace'][frame-1]
    return dict(image_id=int(r['image_id']),kind=kind,frame=frame,block=fr['block_start']//32,
                reference=coords(r,'reference'),target=tgt,target_text=r['target_text'],reference_text=r['reference_text'],
                source=n['host'],sha=r['trace_sha256'],remaining_actual=n['nfe']-frame+1,
                state_sha=hashlib.sha256(json.dumps(fr['before'],separators=(',',':')).encode()).hexdigest(),
                original_ids=[n['ids'][j] for j in tgt],target_first=int(r['first_actual']),target_complete=int(r['target_complete']))
def save(name, data):
    (H/name/'frozen_panel.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
rng=random.Random(252728)
rng.shuffle(events)
# Counterbalance suffix lengths while limiting runtime of this initial mechanism panel.
# Screen only locations and native remaining budget; never inspect an intervention output.
qualified=[]
for r in events:
    end=int(r['target_complete'])
    positions=coords(r,'target')
    n=native(r)
    if end<n['nfe'] and len({j//32 for j in positions})==1:
        fr=n['trace'][end]
        if positions[0]//32==fr['block_start']//32:
            qualified.append(row(r,end+1,'ACTIVE_POST_COMMIT'))
unique={x['image_id']:x for x in sorted(qualified,key=lambda c:c['remaining_actual'],reverse=True)}
panel=sorted(unique.values(),key=lambda x:x['remaining_actual'])[:9]
assert len(panel)>=3
save('EXP27',dict(panel=panel,smoke=[x['image_id'] for x in panel[:3]],qualified_independent=len(unique),
                  source_r3_images=len(cache),seed=252728,rule='new COCO500, entire span active after commit; nearest to natural endpoint, at most 9',
                  native_threshold=.9,soft_penalty=2.0,adaptive_margin_epsilon=.01))
selected=[]
seen=set()
for r in sorted(events,key=lambda r:int(r['nfe'])-int(r['target_complete'])):
    i=int(r['image_id'])
    if i in seen or i in {x['image_id'] for x in panel}:
        continue
    n=native(r)
    first=int(r['first_actual']);done=int(r['target_complete'])
    if not (int(r['first_online_match'])<first<done<n['nfe']):
        continue
    closed=next((f['forward'] for f in n['trace'][done:]
                 if f['block_start']//32>max(j//32 for j in coords(r,'target'))),None)
    if closed is None:
        continue
    variants={'precommit':int(r['first_online_match']), 'partial':first+1, 'complete':done+1,'closed':closed}
    selected.append(dict(image_id=i,states={k:row(r,v,k) for k,v in variants.items()}))
    seen.add(i)
    if len(selected)==6:
        break
save('EXP28',dict(panel=selected,seed=252728,rule='new COCO500 disjoint from EXP27, supports all four timing stages; shortest native suffix first',
                  native_threshold=.9,hard_budget='same-image native actual NFE'))
# Nearest same-size ordinary committed span, excluding reference and target.
probe=[]
for chosen in panel[:3]:
    i=chosen['image_id']
    r=next(r for r in events if int(r['image_id'])==i and coords(r,'target')==chosen['target'])
    n=native(r)
    t=int(r['first_actual'])
    rec=row(r,t,'PRE_FIRST_TARGET_WRITE')
    state=n['trace'][t-1]['before']
    blocked=set(rec['target']+rec['reference'])
    k=len(rec['reference'])
    match=[list(range(j,j+k)) for j in range(257-k) if not (set(range(j,j+k))&blocked)
           and all(state[q] not in (126336,126348) for q in range(j,j+k))]
    if match:
        rec['ordinary']=min(match,key=lambda x:abs(x[0]-rec['reference'][0]))
    else:
        rec['ordinary']=[]
    rec['steps']=sorted({f for f in (max(1,t-1),t,min(n['nfe'],t+1),int(r['target_complete'])) if f<=n['nfe']})
    probe.append(rec)
save('EXP26',dict(panel=probe,seed=252728,rule='first 3 predeclared EXP27 smoke images, pre-first-write with archived ground truth and ordinary equal-count text span'))
for name in ('EXP26','EXP27','EXP28'):
    z=json.loads((H/name/'frozen_panel.json').read_text())
    print(name,[(x['image_id'],x.get('target_text'),x.get('frame'),x.get('remaining_actual')) for x in z['panel']])
