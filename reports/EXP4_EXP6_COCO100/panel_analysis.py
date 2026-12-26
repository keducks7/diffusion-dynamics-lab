from pathlib import Path
import re,json,gzip,csv,hashlib,html,collections
from tokenizers import Tokenizer
from statistics import mean
import numpy as np
P=Path(__file__).resolve().parent
G='block32_threshold_090'
R=Path.cwd()
origin=R/'summaries_20261212'
def read(p):return json.loads(p.read_text())
def save(name,data):(P/name).write_text(json.dumps(data,indent=1,ensure_ascii=False))
def csvout(name,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
data=[json.loads(l) for l in gzip.open(P/'paths.jsonl.gz')]; panel=read(P/'review_text_index.json')
raw=read(origin/'per_image.json')
lex={g:{int(r['image_id']):r for r in rows} for g,rows in raw.items()}
T=Tokenizer.from_file(str(R/'profile/paper_model/tokenizer.json'))
decisions=[l.split('|') for l in (P/'review_decisions.tsv').read_text().splitlines()]
spans={int(n):[a,b,int(j),c] for n,a,b,j,c in [l.split('|') for l in (P/'fact_spans.tsv').read_text().splitlines()]}
facts=[]; outputs=[]; cases=[];match=[]; bins=collections.Counter();r3_known=collections.Counter();allstats=[];states=[]
stats=['entropy','p_max','margin_logit','margin_probability','stable_2','stable_4','stable_8','consecutive','temporal_js']
for ix,(p,d) in enumerate(zip(panel,decisions,strict=True)):
 image=p['image_id'];id0=int(image);sents=p['sent'];r=data[ix];assert r['image_id']==image and r['text']==p['text'] and r['config']==G
 jpg=R/'images'/f'COCO_val2014_{id0:012d}.jpg';assert hashlib.sha256(jpg.read_bytes()).hexdigest()==r['image_sha256']
 dec=lex[G][id0];label='A' if d[4]=='none' else 'B' if d[4]=='exact_only' else 'D' if dec['R3'] else 'C'
 assert (label in 'BD')==bool(dec['R3'])
 ids=r['ids'];txt=r['text'];enc=T.encode(txt,add_special_tokens=False);valid=enc.ids==ids and '\ufffd' not in txt
 commits=r['commits'];annot=[];ranges=[];cursor=0
 for s in sents:
  lo=txt.index(s,cursor);cursor=lo+len(s);ranges.append(lo)
 if ix in spans:
  a,b,j,c=spans[ix]
  for role,si,ph in [('first',int(d[1]),a),('repeat',int(d[2]),b),('other',j,c)]:
   lo=ranges[si]+sents[si].lower().index(ph.lower());hi=lo+len(ph)
   pos=[k for k,(x,y) in enumerate(enc.offsets) if x<hi and y>lo and x<y] if valid else []
   if pos and (txt[enc.offsets[pos[0]][0]:lo].strip() or txt[hi:enc.offsets[pos[-1]][1]].strip()):pos=[]
   if any(str(k) not in commits for k in pos):pos=[]
   writes=[commits[str(k)] for k in pos]
   row=dict(image_id=image,role=role,fact_id=f'{image}:'+('alt' if role=='other' else 'target'),meaning=c if role=='other' else d[3],visual=d[4] if role!='other' else 'see_image',sentence=si,quote=txt[lo:hi],start=lo,end=hi,positions=pos,ids=[ids[k] for k in pos],write_f=[w[0] for w in writes],p=[w[2] for w in writes],fallback=[w[3] for w in writes],last_span_write=max((w[0] for w in writes),default=None),mapping='EXACT' if pos else 'MISSING')
   annot.append(row);facts.append(row)
   if writes:
    agg={k:mean([w[4][k] for w in writes if w[4].get(k)!=None]) if any(w[4].get(k)!=None for w in writes) else None for k in stats}
    allstats.append(dict(image_id=image,role=role,**agg,words=len(pos),last_write=row['last_span_write']))
  if all(z['positions'] for z in annot):
   ref,rep,alt=annot
   if rep['last_span_write']<ref['last_span_write']:rep,ref=ref,rep
   candidates=[]
   for q in rep['positions']:
    for k in alt['positions']:
     u,v=commits[str(q)],commits[str(k)]
     if q==k or k in set(rep['positions']+ref['positions']) or any(k in e['later'] or k in e['reference'] for e in dec['aligned_R3']):continue
     if q//32!=k//32 or abs(q-k)>32 or abs(u[0]-v[0])>4 or u[3]!=v[3]:continue
     def wordrole(k):
      x,y=enc.offsets[k];piece=txt[x:y].strip().lower()
      if not piece.isalpha():return 'OTHER'
      return 'FUNCTION' if piece in 'the a an is are in on at and of its with it his her to as they by'.split() else 'CONTENT'
     if wordrole(q)!=wordrole(k) or wordrole(q)!='CONTENT' or abs(u[2]-v[2])>.1:continue
     candidates.append((abs(u[0]-v[0]),abs(q-k),abs(u[2]-v[2]),q,k))
   used=set()
   for dt,dx,dp,q,k in sorted(candidates):
    if q in used or k in used:continue
    used.update([q,k]);u,v=commits[str(q)],commits[str(k)];match.append(dict(image_id=image,q=q,ordinary=k,dt=dt,dx=dx,dp=dp,group=label,**{name:u[4][name]-v[4][name] for name in stats if u[4].get(name)!=None and v[4].get(name)!=None}))
   # Freeze both positions before either has been written. Only literal whole-word content tokens.
   if d[4]=='supported' and label in ('C','D'):
    for q in rep['positions']:
     for k in alt['positions']:
      if q==k or k in rep['positions']+ref['positions'] or q//32!=k//32 or abs(q-k)>24:continue
      if any(not txt[enc.offsets[h][0]:enc.offsets[h][1]].strip().isalpha() or len(txt[enc.offsets[h][0]:enc.offsets[h][1]].strip())<4 for h in (q,k)):continue
      states.append(dict(image_id=image,path=f'{G}__{image}',forward=min(commits[str(q)][0],commits[str(k)][0]),positions=[q,k],fact=rep['quote'],ordinary=alt['quote'],qword=txt[slice(*enc.offsets[q])],cword=txt[slice(*enc.offsets[k])],distance=abs(q-k)))
 rpos={j for e in dec['aligned_R3'] for j in e['later']};missing=dec['r3_pairs']>len(dec['aligned_R3'])
 for k in range(len(ids)):
  v=commits[str(k)]; b=next(i for i,h in enumerate((.3,.5,.7,.9,.95,1.000001)) if v[2]<h)
  bins[b,'total']+=1;bins[b,'unknown' if missing else 'known']+=1; bins[b,'positive']+=k in rpos
  mode='fallback' if v[3] else 'passed';r3_known[mode,'total']+=1;r3_known[mode,'unknown']+=missing;r3_known[mode,'positive']+=k in rpos
 outputs.append(dict(image_id=image,category=label,R3=dec['R3'],decision=d[3],visual=d[4],exact_roundtrip=valid,length=len(ids),nfe=r['nfe']))
 cases.append('<article><h2>'+str(image)+' · '+label+'</h2><img width="360" src="images/'+jpg.name+'"><p>'+html.escape(d[3])+'</p><pre>'+html.escape(txt)+'</pre>'+''.join('<p>'+html.escape(str((u['role'],u['quote'],u['positions'],u['write_f'])))+'</p>' for u in annot)+'</article>')
for g in lex:assert set(lex[g])==set(lex[G]) and len(lex[g])==100
save('witness_facts.json',facts);save('cf_candidate_pool.json',states);csvout('output_review.csv',outputs);csvout('span_statistics.csv',allstats);csvout('matched_commitments.csv',match)
csvout('confidence_bins.csv',[dict(interval=b,total=bins[i,'total'],known=bins[i,'known'],unmapped=bins[i,'unknown'],later_R3=bins[i,'positive']) for i,b in enumerate(['[0,.3)','[.3,.5)','[.5,.7)','[.7,.9)','[.9,.95)','[.95,1]'])])
csvout('fallback_counts.csv',[dict(mode=m,total=r3_known[m,'total'],unmapped=r3_known[m,'unknown'],later_R3=r3_known[m,'positive']) for m in ['fallback','passed']])
(P/'review.html').write_text('<meta charset="utf-8"><style>body{max-width:850px;margin:auto;font:16px system-ui}pre{white-space:pre-wrap}article{border-bottom:1px solid #ccc}</style><h1>100 图全文复核与代表命题轨迹</h1><p>first / repeat 表示阅读顺序；列表给出各位置实际写入轮次。代表跨度最后写入是片段时刻，可能仍需先行词或外部实体才能解读。</p>'+''.join(cases))
print(collections.Counter(x['category'] for x in outputs),len(facts),sum(bool(x['positions']) for x in facts),len(match),len(set(r['image_id'] for r in match)),len(states))
