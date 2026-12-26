"""Freeze causal triggers and branch snapshots from verified EXP25–27 archives."""
import csv,gzip,hashlib,json,random,sys
from collections import Counter
from pathlib import Path
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP25-B'))
import replay as replay
replay.initialize()
MASK=replay.MASK
def js(p):
    return json.loads(p.read_text())
def tab(p):
    with p.open() as f:return list(csv.DictReader(f))
def digest(d):
    return hashlib.sha256(json.dumps(d,separators=(',',':')).encode()).hexdigest()
def load(i):
    return replay.read_jsonl if i is None else replay_archive(i)
def replay_archive(i):
    p=replay.ARCHIVE/'paths/C6'/f'{i}.json.gz'
    blob=p.read_bytes()
    return json.loads(gzip.decompress(blob)),hashlib.sha256(blob).hexdigest()
cache={}
def asset(i):
    if i not in cache:cache[i]=replay_archive(i)
    return cache[i]
STOP=set('the a an to of is was were are and or with in on at it that this from as for by be which who its their he she they appears there can have of may has'.split())
def word(t):
    s=replay.TOK.decode([t],skip_special_tokens=False)
    if s.startswith(' ') and s.strip().isalpha() and s.strip().lower() not in STOP:
        return s.strip()
def visible_sentences(state):
    return replay.parse(state)[0]
def ordinary(state,ref,target):
    sentences=visible_sentences(state)
    counts=Counter(s.signature for s in sentences)
    allowed=[]
    for s in sentences:
        q=set(s.positions)
        if counts[s.signature]!=1 or q.intersection(ref+target):continue
        if any(state[j]==MASK for j in q):continue
        allowed.extend(s.positions)
    unique=sorted(set(allowed),key=lambda p:(abs(p-ref[0]),p))
    return sorted(unique[:len(ref)]) if len(unique)>=len(ref) else []
old_ids={int(r['image_id']) for r in tab(R/'EXP25-A/overlap.csv') if r['seen_in_coco100']=='True'}
previous={x['image_id'] for n in ('EXP27','EXP28') for x in js(R/n/'frozen_panel.json')['panel']}
all_courses=[]
candidate_ids=[]
for c in replay.read_jsonl(R/'EXP25-B/online_candidates.jsonl.gz'):
    if c['config']!='C6' or c['status']!='PERSISTENT_R3':continue
    i=c['image_id']
    if i in old_ids|previous:continue
    target=c['positions']
    possible=[o for o in c['observations'] if o[0]<c['target_first_write'] and len(o[3])==len(target)
              and len(o[4]) and len({q//32 for q in target})==1]
    if not possible:continue
    o=possible[0]
    t,block,ref=o[:3]
    n,sha=asset(i)
    fr=n['trace'][t-1]
    assert all(fr['before'][j]==MASK for j in target)
    assert all(fr['before'][j]!=MASK for j in ref)
    ctl=ordinary(fr['before'],ref,target)
    if not ctl:continue
    scope=dict(image_id=i,frame=t,block=block,reference=ref,target=target,ordinary=ctl,
               original_ids=[fr['virtual'][j] for j in target],online=True,
               target_text=c['target_text'],sha=sha,state_sha=digest(fr['before']),
               remaining_native=n['nfe']-t+1,scope_title='first eligible warning before first target write')
    all_courses.append(scope)
# Native-positive development selection. Trigger/IDs originate entirely from the current frame.
rng=random.Random(293001);rng.shuffle(all_courses)
seen=set();B=[]
for x in sorted(all_courses,key=lambda x:x['remaining_native']):
    if x['image_id'] in seen:continue
    seen.add(x['image_id'])
    B.append(x)
assert len(B)>=10,len(B)
B=B[:10]
raw={}
for p in sorted((R/'EXP27/evidence').glob('attempt*/raw.jsonl')):
    for t in replay.read_jsonl(p):raw[t['image_id'],t['arm']]=t
A=[]
for rec in js(R/'EXP27/frozen_panel.json')['panel']:
    i=rec['image_id']
    if i not in (374505,249623,264968,96048):continue
    n,sha=asset(i);assert rec['sha']==sha
    t=rec['target'];r=rec['reference']
    assert len(r)==len(t)
    original=n['ids'];f=raw[i,'F'];b=raw[i,'B']
    assert r and f['status']==b['status']=='MEASURED_COMPLETE'
    pairs=[]
    for tr,rr in zip(t,r):
        native_word=word(original[tr])
        if native_word and original[tr]==original[rr] and word(f['ids'][tr]):
            pairs.append((rr,tr,original[tr]!=f['ids'][tr]))
    queries=sorted(pairs,key=lambda d:(not d[2],abs(d[1]-(t[0]+t[-1])/2)))[:3]
    assert queries
    aligned=[]
    native_trace=n['trace']
    for rr,tr,changed in queries:
        group=[]
        for arm,j in (('REFERENCE',rr),('A',tr),('B',tr),('F',tr)):
            if arm in ('REFERENCE','A'):
                fr=next(fr for fr in native_trace if j in dict(fr['writes']))
                x=fr['before']; writes=fr['writes'];block=fr['block_start']; step=fr['forward']
            else:
                d=raw[i,arm]
                x=native_trace[d['frame']-1]['before'].copy()
                for p in d['revoked']:x[p]=MASK
                for k,fr in enumerate(d['trace']):
                    writes=fr['writes'];block=fr['block_start'];step=d['frame']+k
                    if j in dict(writes):break
                    for p,v in writes:x[p]=v
                assert j in dict(writes)
            assert x[j]==MASK
            group.append(dict(arm=arm,query=j,step=step,state=x,state_sha=digest(x),block=block,
                              written_id=dict(writes)[j],token=replay.TOK.decode([dict(writes)[j]],skip_special_tokens=False),
                              writes=writes,archived_reconstruction=arm in ('B','F')))
        aligned.append(dict(target=tr,reference=rr,changed=changed,states=group))
    A.append(dict(image_id=i,sha=sha,case=rec,queries=aligned,
                  endpoint_ids={a:raw[i,a]['ids'] for a in ('A','B','F')}))
panel=dict(A=A,B=B,C=[x['image_id'] for x in B[:3]],eligible_B_images=len(seen),
  cpu_sources=['EXP25-B/online_candidates.jsonl.gz','EXP27/verified branch logs'],
  B_qualification='new COCO500, persistent R3 chosen for development only, current Online repeat with all target yet MASK and at least one eligible, target in one block, exact-size non-target available',
  selection='shortest archived native suffix, fixed seed to break ties; archived cost not a deployable trigger',
  parameters=dict(layers=[16,24,31],observed_layers=[8,16,24,31],visual=1.,reference=-1.,control=-1.,
                  guided_active_forwards=2,coverage_seed=293001,coverage_temperature=1.0))
(H/'panel.json').write_text(json.dumps(panel,ensure_ascii=False,separators=(',',':'))+'\n')
print('A',[(x['image_id'],[(q['target'],q['changed']) for q in x['queries']]) for x in A],
      'B',[(r['image_id'],r['remaining_native'],r['target_text']) for r in B],'eligible',len(seen))
