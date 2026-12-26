from pathlib import Path
import csv,json,gzip,collections,math
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,precision_recall_curve,roc_auc_score
P=Path(__file__).resolve().parent
plots=P/'figures';plots.mkdir(exist_ok=True)
def table(name,rows):
 if not rows:return
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def fig(n,y):
 plt.ylabel(y);plt.tight_layout();plt.savefig(plots/(n+'.png'),dpi=140);plt.close()
def summary(v):
 a=np.array(list(v),float);a=a[np.isfinite(a)]
 if not len(a):return [0,None,None,None,None]
 z=np.random.default_rng(20261213).choice(a,(2000,len(a))).mean(1)
 return [len(a),a.mean(),np.median(a),*np.quantile(z,[.025,.975])]
def val(v):return [x for x in v if x is not None and np.isfinite(x)]
def avg(v):
 xs=val(v);return float(np.mean(xs)) if xs else None
def avgby(v):return avg(avg(x) for x in v.values())
raw=P/'events'
curves={};hits=[];waves=collections.defaultdict(lambda:collections.defaultdict(list));heads=collections.defaultdict(lambda:collections.defaultdict(list));scatter=[];cands=[]
for f in sorted(raw.glob('*.gz')):
 img=int(f.stem);d=json.load(gzip.open(f));u={(v['t'],v['q']):v for v in d['uncertainty']}
 first={}
 for c in sorted(d['candidates'],key=lambda x:x['forward']):first.setdefault(c['event_id'],c)
 cands+=list(first.values())
 for v in d['uncertainty']:
  for e,delta in v['events']:
   for name in ('entropy','p_max','stable_4'):
    if v[name]!=None:waves[name,delta,v['state']][img].append(v[name])
 for a in d['attention']:
  t,q=a['t'],a['q'];pred=u[t,q];state=pred['state']
  for name in ('mass','visual_entropy','top01','top05','top10','drift','effective_visual_tokens'):
   metric=avg(a[name])
   if metric is None:continue
   for e,dt in a['events']:
    waves[name,dt,state][img].append(metric)
    if name in ('mass','visual_entropy'):
     for h,x in enumerate(a[name]):
      if x is not None:heads[name,a['layer'],h,dt,state][img].append(x)
  if state in ('COMMIT','PRE_MASK') and pred['entropy']!=None:scatter.append([img,pred['entropy'],avg(a['visual_entropy'])])
def grouped(dictionary,names):
 out=[]
 for key,v in dictionary.items():
  n,m,med,lo,hi=summary(avg(a) for a in v.values());out.append(dict(zip(names,key),images=n,mean=m,median=med,lo95=lo,hi95=hi,rows=sum(map(len,v.values()))))
 return out
wrows=grouped(waves,['metric','dt','state']);table('r3_event_windows.csv',wrows)
# Per-head table, avoid unneeded bootstrap allocation for every cell.
hrows=[]
for (name,l,h,dt,s),v in heads.items():
 vals=[avg(x) for x in v.values()];hrows.append(dict(metric=name,layer=l,head=h,dt=dt,state=s,images=len(vals),mean=np.mean(vals),median=np.median(vals)))
table('r3_layer_head.csv',hrows)
for name,num in [('entropy','05'),('mass','06'),('visual_entropy','07')]:
 for state in ('PRE_MASK','COMMIT','POST_COMMIT'):
  rr=sorted([r for r in wrows if r['metric']==name and r['state']==state],key=lambda r:r['dt'])
  if rr:plt.plot([r['dt'] for r in rr],[r['mean'] for r in rr],marker='.',label=state)
 plt.xlabel('Forward relative to first observed committed R3');plt.legend();fig(num+'_'+name,name+' (image mean)')
layers=sorted({r['layer'] for r in hrows})
arr=[[avg(r['mean'] for r in hrows if r['metric']=='visual_entropy' and r['state']=='PRE_MASK' and r['layer']==l and r['dt']==dt) for dt in range(-4,5)] for l in layers]
plt.imshow(np.array(arr,dtype=float),aspect='auto');plt.yticks(range(len(layers)),layers);plt.xticks(range(9),range(-4,5));plt.xlabel('Relative Forward');plt.ylabel('Layer');plt.colorbar(label='Normalized visual entropy');plt.tight_layout();plt.savefig(plots/'08_layer.png',dpi=140);plt.close()
if scatter:
 plt.hexbin([x[1] for x in scatter],[x[2] for x in scatter],gridsize=32,mincnt=1,bins='log');plt.colorbar(label='Observed layer-query rows');plt.xlabel('Predictive entropy (nat)');fig('10_entropy_joint','Visual entropy')
o=list(csv.DictReader(open(P/'output_review.csv')));counts=collections.Counter(x['category'] for x in o);psem=sum(counts[k] for k in 'BCD')
plt.bar(list('ABCDE'),[counts[k] for k in 'ABCDE']);fig('02_categories','Threshold images / 100')
plt.bar(np.arange(4)-.18,[15,17,17,26],width=.36,label='Formal R3');plt.bar([.18+1,.18+2],[psem,psem],width=.36,label='Semantic screen');plt.xticks(range(4),['B256/S256','B32/S256','B32/t.90','B256/S128']);plt.legend();fig('01_rates','Positive images / 100 (absent bar = not reviewed)')
sp=list(csv.DictReader(open(P/'span_statistics.csv')));dspan=collections.defaultdict(dict)
for a in sp:dspan[a['image_id']][a['role']]=a
for role in ('repeat','other'):
 plt.hist([float(x['p_max']) for x in sp if x['role']==role],density=True,bins=np.linspace(0,1,16),histtype='step',label=role)
plt.legend();plt.xlabel('Mean commitment confidence in reviewed span');fig('03_confidence','Density (one span per role per image)')
pair=list(csv.DictReader(open(P/'matched_commitments.csv')))
if pair:
 plt.scatter([float(x['dt']) for x in pair],[float(x['entropy']) for x in pair]);plt.xlabel('Absolute Forward mismatch');fig('04_matched_entropy','Target minus ordinary entropy (nat)')
srows=[]
for k in ('entropy','p_max','stable_4','temporal_js','margin_probability','margin_logit'):
 for roles in [('repeat','first'),('repeat','other')]:
  vec=[]
  for im,arms in dspan.items():
   if not all(r in arms and arms[r][k] for r in roles):continue
   a,b=[arms[r] for r in roles]
   if roles[1]=='first' and int(a['last_write'])==int(b['last_write']):continue
   if roles[1]=='first' and int(a['last_write'])<int(b['last_write']):a,b=b,a
   vec.append(float(a[k])-float(b[k]))
  n,m,med,lo,hi=summary(vec);srows.append(dict(metric=k,pair='/'.join(roles),images=n,mean_delta=m,median_delta=med,lo95=lo,hi95=hi))
table('witness_image_effects.csv',srows)
# Candidate-first online predictors; endpoint labels only as targets. All comparisons share available rows.
base=['progress','block_mask','mask_ratio','lexical','p_max','entropy','stable_4']; models={'progress+lexical':base[:4],'confidence':['p_max'],'entropy':['entropy'],'stability':['stable_4'],'baseline':base,'baseline+mass':base+['mass'],'baseline+visual entropy':base+['visual_entropy'],'joint':base+['mass','visual_entropy','top05']}
pool=[c for c in cands if all(c['features'].get(n)!=None for n in models['joint'])]
images=sorted({c['image_id'] for c in cands});np.random.default_rng(20261213).shuffle(images);fold={i:j%5 for j,i in enumerate(images)}
perf=[];curveout=[];directions=[]
for kind in ['R3','PARTIAL_PHRASE']:
 for horizon in [1,2,4]:
  rows=[c for c in pool if c['kind']==kind and c['horizons'][str(horizon)]!=None]
  if not rows:continue
  ids=np.array([c['image_id'] for c in rows]);y=np.array([int(c['horizons'][str(horizon)]) for c in rows]);folds=np.array([fold[i] for i in ids])
  for model,cols in models.items():
   scores=[];truth=[];predictions=[];testids=[];leads=[];X=np.array([[c['features'][k] for k in cols] for c in rows])
   for f in range(5):
    tr=folds!=f;te=folds==f
    if not te.any() or len(set(y[tr]))<2:continue
    g=StandardScaler().fit(X[tr]);cnt=collections.Counter(ids[tr]);wt=np.array([1/cnt[i] for i in ids[tr]]);wt*=len(wt)/sum(wt)
    m=LogisticRegression(max_iter=500).fit(g.transform(X[tr]),y[tr],sample_weight=wt)
    pp=m.predict_proba(g.transform(X[te]))[:,1];pt=m.predict_proba(g.transform(X[tr]))[:,1];pr,rec,th=precision_recall_curve(y[tr],pt);thr=max(th[rec[:-1]>=.8],default=0)
    for ix,s in zip(np.flatnonzero(te),pp):
     scores.append(s);truth.append(y[ix]);predictions.append(s>=thr);testids.append(ids[ix])
     if y[ix] and s>=thr:leads.append(rows[ix]['label_time']-rows[ix]['forward'])
   if len(set(truth))<2:continue
   actual=np.array(truth,dtype=bool);called=np.array(predictions);ti=np.array(testids);sc=np.array(scores)
   pr,rec,th=precision_recall_curve(actual,sc);ap=average_precision_score(actual,sc)
   perf.append(dict(kind=kind,horizon=horizon,model=model,images=len(set(testids)),rows=len(sc),positive=sum(actual),base_rate=np.mean(actual),AUROC=roc_auc_score(actual,sc),AUPRC=ap,precision=np.mean(actual[called]) if called.any() else None,recall=np.mean(called[actual]),FPR=np.mean(called[~actual]),mean_lead=np.mean(leads) if leads else None))
   if horizon==4 and model in ['baseline','joint'] and kind=='R3':plt.plot(rec,pr,label=f'{model} AP={ap:.2f}')
   curveout.extend(dict(kind=kind,horizon=horizon,model=model,precision=x,recall=z) for x,z in zip(pr,rec))
table('detection.csv',perf);table('pr_curves.csv',curveout);plt.legend();plt.xlabel('Recall');fig('13_PR','Precision (R3, 4-Forward horizon)')
for kind in ['R3','PARTIAL_PHRASE']:
 group=collections.defaultdict(lambda:collections.defaultdict(list))
 for c in cands:
  if c['kind']!=kind:continue
  for k in base[4:]+['mass','visual_entropy','top05','drift']:
   if c['features'].get(k)!=None:group[k,c['candidate_status']][c['image_id']].append(c['features'][k])
 for (k,s),v in group.items():
  if s!='PERSISTENT':continue
  w=group[k,'NATURALLY_DISAPPEARED'];v2=[avg(v[i])-avg(w[i]) for i in v.keys()&w.keys()]
  n,m,med,lo,hi=summary(v2);directions.append(dict(kind=kind,metric=k,images=n,mean=m,median=med,lo95=lo,hi95=hi))
table('candidate_effects.csv',directions)
print('candidate counts',collections.Counter((r['kind'],r['candidate_status']) for r in cands))
