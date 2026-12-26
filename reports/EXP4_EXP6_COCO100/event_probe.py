"""CPU-only. Compact candidate features and R3 event windows from native records."""
import sys,gzip,json,hashlib,statistics
from pathlib import Path
from collections import defaultdict
R=Path.cwd()
sys.path.insert(0,str(R/'checkout/experiments/postcommit_remask_20261118/DVLM-Repetition'))
import analyze as a
G='block32_threshold_090'
det=a.Detector(R/'profile/paper_model/tokenizer.json',a.read(R/'run100/model_revision.json')['tokenizer_sha256'])
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
mean=a.finite_mean
for base in a.read(R/'summaries_20261212/per_image.json')[G]:
 i=base['image_id'];dest=out/f'{i}.gz'
 if dest.exists():continue
 f=R/'run100/groups'/G/'measured'/(base['path']+'.json.gz')
 r=a.read(f);a.validate_path(r);_,events,_,cands,_,_=a.events_and_candidates(r,det,[])
 cand=[c for c in cands if c['task']=='B' and c['kind'] in ('R3','PARTIAL_PHRASE') and c['candidate_status']!='UNRESOLVED']
 windows=defaultdict(list)
 for e in events:
  if e['kind']!='R3' or e['group']!='G4' or e['t_real'] is None:continue
  for t in range(max(1,e['t_real']-4),min(r['nfe'],e['t_real']+4)+1):
   for q in e['target']: windows[t,q].append([e['event_id'],t-e['t_real']])
 needed=set(windows)|{(c['forward'],q) for c in cand for q in c['query_positions']}
 af=f.with_name(base['path']+'.attention.jsonl.gz');assert a.sha(af)==r['attention_sha256']
 vis=defaultdict(list); windowrows=[]
 with gzip.open(af,'rt') as s:
  for line in s:
   v=json.loads(line);k=(v['forward'],v['query'])
   if k not in needed:continue
   vals={n:mean(v[n]) for n in a.VISUAL};vis[k].append(vals)
   if k in windows:
    windowrows.append(dict(t=k[0],q=k[1],state=v['state'],layer=v['layer'],events=windows[k],**{n:v[n] for n in a.VISUAL}))
 rows=[]
 for c in cand:
  t=c['forward'];frame=r['trace'][t-1];pos=c['query_positions'];ps={p['pos']:p for p in frame['predictions']}
  vs=[v for q in pos for v in vis[t,q]];active=[p for p in pos if p in ps]
  h={n:mean(ps[q].get(n) for q in active) for n in a.DYNAMICS}
  h.update({n:mean(v[n] for v in vs) for n in a.VISUAL})
  h.update(progress=(t-1)/256,block_mask=len(frame['eligible'])/32,mask_ratio=frame['mask_ratio'],lexical=c['lexical'])
  rows.append(dict(c,features=h,image_id=i))
 ww=[]
 for (t,q),es in windows.items():
  fr=r['trace'][t-1];p=next((p for p in fr['predictions'] if p['pos']==q),{})
  ww.append(dict(t=t,q=q,events=es,state='COMMIT' if q in fr['positions'] else 'PRE_MASK' if fr['before'][q]==a.MASK else 'POST_COMMIT',**{n:p.get(n) for n in a.DYNAMICS}))
 with gzip.open(dest.with_suffix('.tmp'),'wt') as s:json.dump(dict(candidates=rows,attention=windowrows,uncertainty=ww),s,separators=(',',':'))
 dest.with_suffix('.tmp').replace(dest)
