"""Native uncertainty audit and causal decision replay, without model forwards."""
from collections import Counter,defaultdict
import csv,gzip,json,math
from pathlib import Path
from statistics import mean,median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'EXP25-B'))
import replay as b
H=b.HERE.parent
C=H/'EXP25-C';D=H/'EXP25-D'
def avg(xs):
    z=[x for x in xs if x is not None]
    return mean(z) if z else None
def raw(name):
    with (b.HERE/name).open() as f:return list(csv.DictReader(f))
def observations(native,groups,candidates):
    frames=list(b.read_frames(native))
    raw_frames=native.get('frames',native.get('trace'))
    entropy=[]; margin=[]
    for r,f in zip(raw_frames,frames):
        entropy.append(dict(zip(r['mask'],r['entropy'],strict=True)) if 'mask' in r else dict(r['entropy']))
        margin.append({p['pos']:p['margin_logit'] for p in r.get('predictions',[]) if p.get('margin_logit') is not None})
    if 'frames' in native:
        path=H/'EXP4_EXP6_COCO100/events'/f"{native['image_id']}.gz"
        if path.exists():
            with gzip.open(path,'rt') as stream:
                sparse=json.load(stream)['uncertainty']
            for s in sparse:
                t,j=s['t']-1,s['q']
                actual=frames[t].probability.get(j)
                if (s['margin_logit'] is not None and s['p_max'] is not None and actual is not None
                        and abs(actual-s['p_max'])<1e-5 and frames[t].before[j]==b.MASK):
                    margin[t][j]=s['margin_logit']
    times={j:f.step for f in frames for j in f.written}
    parsed,align=b.endpoint(native)
    frequent=Counter(s.signature for s in parsed or [])
    groups += [dict(kind='ordinary_unrepeated_sentence',positions=list(s.positions),seen=None,text=s.text)
               for s in parsed or [] if frequent[s.signature]==1]
    e=[]
    for group in groups:
        pos=set(group['positions'])
        first=min(times[i] for i in pos);last=max(times[i] for i in pos)
        for anchor,step in (('virtual_r3',group['seen']),('first_write',first),('full_write',last)):
            if step is None:continue
            for offset in (-8,-4,-2,-1,0):
                t=step+offset
                if t<1:continue
                f=frames[t-1]
                masks=[j for j in pos if f.before[j]==b.MASK]
                previous=frames[t-2] if t>1 else None
                shared=[j for j in masks if previous and previous.before[j]==b.MASK]
                e.append(dict(kind=group['kind'],event=group['positions'][0],span=group['positions'],text=group['text'],
                    anchor=anchor,offset=offset,forward=t,block=f.block,scope_masks=len(masks),window_masks=f.before.count(b.MASK),
                    score_n=sum(j in f.probability for j in masks),entropy_n=sum(j in entropy[t-1] for j in masks),
                    margin_n=sum(j in margin[t-1] for j in masks),agreement_n=len(shared),
                    confidence=avg([f.probability.get(j) for j in masks]),entropy=avg([entropy[t-1].get(j) for j in masks]),
                    margin=avg([margin[t-1].get(j) for j in masks]),
                    written_confidence=avg([f.probability.get(j) for j in pos&f.written.keys()]),
                    written_entropy=avg([entropy[t-1].get(j) for j in pos&f.written.keys()]),
                    written_margin=avg([margin[t-1].get(j) for j in pos&f.written.keys()]),
                    agreement=avg([int(previous.virtual[j]==f.virtual[j]) for j in shared]),
                    all_planned=len(f.planned),all_writes=len(f.written),target_planned=len(pos&f.planned),
                    target_writes=len(pos&f.written.keys())))
    scored=[]
    for c in candidates:
        consecutive=0;previous=None
        triggered={}
        tracks=[]
        for o in c['observations']:
            t,_,_,masks,writable,plans,complete,p,_=o
            f=frames[t-1]
            both=[j for j in masks if previous and previous.before[j]==b.MASK]
            same=avg([int(f.virtual[j]==previous.virtual[j]) for j in both])
            consecutive=consecutive+1 if previous and previous.step==t-1 else 1
            rules={'first':True,'consecutive2':consecutive>=2,'consecutive4':consecutive>=4,
                   'confidence80':p is not None and p>=.80,
                   'consecutive2_conf70_agree90':consecutive>=2 and p is not None and p>=.70 and same is not None and same>=.90,
                   'writable':bool(writable),'planned_touch':bool(plans),'planned_complete':complete}
            for k,v in rules.items():
                if v and k not in triggered:triggered[k]=t
            tracks.append(dict(step=t,confidence=p,agreement=same,consecutive=consecutive,writable=len(writable),planned=len(plans),
                               candidate_ids=[f.virtual[j] for j in c['positions']]))
            previous=f
        scored.append({k:c[k] for k in ('config','image_id','status','target_text','positions','episodes','n_steps',
                 'target_first_write','target_complete','onset_mask_actual_writes')}|dict(triggers=triggered,tracks=tracks))
    return e,scored

with gzip.open(b.ARCHIVE/'C6_history.json.gz','rt') as f:
    historical={r['image_id']:r for r in json.load(f)}
events=defaultdict(dict)
for r in raw('event_timeline.csv'):
    key=(r['config'],int(r['image_id']))
    for prefix,kind,s in [('reference','first_R3_copy',None),('target','later_R3_copy',int(r['first_complete_virtual']))]:
        p=json.loads(r[prefix+'_positions'])
        events[key][kind,p[0]]=dict(kind=kind,positions=p,seen=s,text=r[prefix+'_text'])
# Only use image-reviewed semantic repetitions. Sentence containers are explicitly labeled.
for x in b.read_jsonl(H/'EXP25-A/sample_bank/pure_semantic.jsonl'):
    for r in x['per_trajectory']:
        if r['target']['token_positions']:
            p=r['target']['token_positions']
            events[r['config'],x['image_id']]['pure_semantic_sentence_container',p[0]]=dict(
                kind='pure_semantic_sentence_container',positions=p,seen=None,text=r['target']['text'])
cands=defaultdict(list)
for x in b.read_jsonl(b.HERE/'online_candidates.jsonl.gz'):
    cands[x['config'],x['image_id']].append(x)

b.initialize()
indexed=defaultdict(list)
scores=[]
metrics=('confidence','entropy','margin','agreement','written_confidence','written_entropy','written_margin',
         'all_planned','all_writes','target_planned','target_writes')
with gzip.open(C/'event_signals.jsonl.gz','wt') as fo:
    for idx,r in enumerate(raw('path_audit.csv'),1):
        c=r['config'];i=int(r['image_id'])
        if c=='C6' and i in historical:
            native=historical[i]
        else:
            n=b.ARCHIVE/'paths'/c/f'{i}.json.gz'
            with gzip.open(n,'rt') as f:native=json.load(f)
        e,s=observations(native,list(events[c,i].values()),cands[c,i])
        scores.extend(s)
        per_image=defaultdict(list)
        for row in e:
            fo.write(json.dumps(dict(config=c,image_id=i,**row),ensure_ascii=False,separators=(',',':'))+'\n')
            per_image[row['kind'],row['anchor'],row['offset']].append(row)
        for k,r in per_image.items():
            indexed[c,*k].append(dict(image_id=i,n_events=len(r),**{n:avg([e[n] for e in r]) for n in metrics},
                **{n:sum(e[n] for e in r) for n in ('score_n','entropy_n','margin_n','agreement_n')}))
        if idx%200==0:print('CPU paths',idx,flush=True)
rows=[];image=[]
for (config,kind,anchor,offset),values in sorted(indexed.items()):
    tag=dict(config=config,kind=kind,anchor=anchor,offset=offset)
    rows.append(dict(**tag,images=len(values),events=sum(x['n_events'] for x in values),
                     **{n:avg([x[n] for x in values]) for n in metrics},
                     **{n+'_images':sum(x[n] is not None for x in values) for n in metrics},
                     **{n:sum(x[n] for x in values) for n in ('score_n','entropy_n','margin_n','agreement_n')}))
    image.extend(dict(**tag,**x) for x in values)
b.tables(C/'image_signals.csv',image)
b.tables(C/'signal_summary.csv',rows)
with gzip.open(D/'replay_decisions.jsonl.gz','wt') as f:
    for r in scores:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
rows=[]
for c in ('C6','C7'):
    z=[x for x in scores if x['config']==c]
    for rule in sorted({k for x in z for k in x['triggers']}):
        yes=[x for x in z if rule in x['triggers']]
        good=[x for x in yes if x['status']=='PERSISTENT_R3']
        lead=[x for x in good if x['triggers'][rule]<x['target_complete']]
        pre=[x for x in good if x['triggers'][rule]<x['target_first_write']]
        rows.append(dict(config=c,rule=rule,all_candidates=len(z),triggered=len(yes),images=len({x['image_id'] for x in yes}),
                         persistent=len(good),transient=len(yes)-len(good),
                         precision=len(good)/len(yes),persistent_before_first=len(pre),persistent_before_complete=len(lead),
                         median_positive_lead=median(x['target_complete']-x['triggers'][rule] for x in lead) if lead else None))
b.tables(D/'rule_comparison.csv',rows)
print('COMPLETE CPU',len(scores),flush=True)
