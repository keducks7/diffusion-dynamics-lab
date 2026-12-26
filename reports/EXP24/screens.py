"""Screen endpoint output and project real event times without fabricating traces."""
from collections import Counter,defaultdict
import csv
from itertools import combinations
from math import sqrt
from pathlib import Path
import random
import re
from statistics import mean
import sys
import json

from audit import A,B,H,R,KEY,histories,read,rows,csvout
from build import MASK,EOT,TOK,content_metrics

E=H/'EXP-E-Repetition-Metrics'
G=H/'EXP-G-Event-Bank'
J=H/'EXP-H-Step-Analysis'
WORD=re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
FRAG=re.compile(r'[^.!?。！？\n\r]+')
END=re.compile(r'[.!?。！？]+')

def contents(text):
    sentences={}
    for m in FRAG.finditer(text):
        end=END.match(text,m.end())
        w=tuple(x.casefold() for x in WORD.findall(m.group()))
        if end and len(w)>=4 and end.group()!='...':
            sentences.setdefault(w,[]).append((m.start(),end.end()))
    lexical=content_metrics(text)
    result=[]
    for seq, locs in sentences.items():
        for target in locs[1:]:
            result.append(('R3',locs[0],target,len(seq)))
    units=[]
    block=[]
    previous=0
    for m in WORD.finditer(text):
        gap=text[previous:m.start()]
        if block and any(not c.isspace() or c in '\n\r' for c in gap):
            units.append(block)
            block=[]
        block.append(m)
        previous=m.end()
    if block:
        units.append(block)
    for ms in units:
        words=[m.group().casefold() for m in ms]
        for k in range(1,min(16,len(ms)//2)+1):
            p=0
            while p+2*k<=len(ms):
                v=words[p:p+k]
                if (k!=1 and len(set(v))<=1) or words[p+k:p+2*k]!=v:
                    p+=1
                    continue
                j=p+2*k
                while words[j:j+k]==v:
                    j+=k
                result.append((f'R{1 if k==1 else 2}',(ms[p].start(),ms[p+k-1].end()),(ms[p+k].start(),ms[j-1].end()),k))
                p=j
    assert lexical['R1']==any(x[0]=='R1' for x in result)
    assert lexical['R2']==any(x[0]=='R2' for x in result)
    return lexical,sentences,result

def exact_ids(enc,span):
    return [j for j,(a,b) in enumerate(enc.offsets) if b>a and a<span[1] and b>span[0]]

def draw(a,b):
    pair=sorted(a.keys()&b.keys())
    differences=[int(a[i])-int(b[i]) for i in pair]
    if not pair:
        return 0,None,None,None
    rng=random.Random(240501)
    distribution=sorted(mean(rng.choices(differences,k=len(differences))) for _ in range(2000))
    return len(pair),mean(differences),distribution[49],distribution[1949]

def main():
    reuse=read(A/'reuse_ids.json')
    groups=list(histories())
    main_panel=read(B/'sample_manifest.json')['panel']
    by_img={x['image_id']:x for x in main_panel}
    semantic_scope={x['image_id'] for x in main_panel if x['reserved_semantic100']}
    old_to_new={v:k for k,v in KEY.items()}
    endpoints=[]; event_rows=[]; candidates=[]; by_image={}
    for config,p,rr,source,_ in groups:
        if p!='legacy_COCO100':
            yield_rows(config,p,rr,endpoints,event_rows,candidates,semantic_scope,source)
        else:
            yield_rows(config,p,rr,endpoints,event_rows,candidates,semantic_scope,source)
            new=old_to_new.get(config)
            if new:
                for r in rr:
                    if r['image_id'] in reuse[new]:
                        by_image[new,r['image_id']]=r
    dataset=H/'EXP-C-Generation/paths'
    for f in sorted(dataset.glob('C*/*.json.gz')):
        r=read(f)
        assert r['image_sha256']==by_img[r['image_id']]['image_sha256']
        key=(r['config'],r['image_id'])
        assert key not in by_image
        by_image[key]=r
    for (c,i),r in sorted(by_image.items()):
        yield_rows(c,'EXP24_final500',[r],endpoints,event_rows,candidates,semantic_scope,'ARCHIVED_COCO100' if i in reuse[c] else 'EXP24_NATIVE')
    csvout(E/'endpoint_results.csv',endpoints)
    counts=[]
    grouped=defaultdict(list)
    for r in endpoints:
        grouped[r['panel'],r['config']].append(r)
    for (p,c),g in grouped.items():
        valid=[x for x in g if x['status']=='COMPLETE']
        eligible=[x for x in valid if x['r3_evaluable']]
        counts.append(dict(panel=p,config=c,complete=len(valid),all_output=len(g),raw_adjacent=sum(x['raw_adjacent'] for x in valid),
                           R1=sum(x['R1'] for x in valid),R1_n=sum(x['content_words']>0 for x in valid),
                           R2=sum(x['R2'] for x in valid),R2_n=sum(x['content_words']>0 for x in valid),
                           R3=sum(x['R3'] for x in eligible),R3_n=len(eligible),
                           semantic_review='NOT_INFERRED_FROM_WORD_MATCHES',
                           nfe_n=sum(isinstance(x['nfe'],int) for x in valid),
                           actual_nfe_mean=mean(x['nfe'] for x in valid if isinstance(x['nfe'],int)) if any(isinstance(x['nfe'],int) for x in valid) else None))
    csvout(E/'group_results.csv',counts)
    pairs=[]
    for a,b in combinations(reuse,2):
        for k in ('R1','R2','R3'):
            aa={x['image_id']:x[k] for x in grouped['EXP24_final500',a] if x['status']=='COMPLETE' and (x['r3_evaluable'] if k=='R3' else x['content_words']>0)}
            bb={x['image_id']:x[k] for x in grouped['EXP24_final500',b] if x['status']=='COMPLETE' and (x['r3_evaluable'] if k=='R3' else x['content_words']>0)}
            n,d,l,h=draw(aa,bb)
            pairs.append(dict(a=a,b=b,indicator=k,n=n,a_positive=sum(aa[i] for i in aa.keys()&bb.keys()),
                              b_positive=sum(bb[i] for i in aa.keys()&bb.keys()),a_minus_b=d,ci_low=l,ci_high=h,
                              analysis_status='FULL_PANEL_COMPLETED' if len(grouped['EXP24_final500',a])==len(grouped['EXP24_final500',b])==500 else 'PARTIAL_DESCRIPTIVE'))
    csvout(J/'paired_lexical.csv',pairs)
    csvout(H/'EXP-F-Semantic-Review/review_queue.csv',candidates)
    by_path=defaultdict(list)
    for ev in event_rows:
        by_path[ev['config'],ev['image_id']].append(ev)
    archived=H/'EXP-D-Native-Traces/history_projected.jsonl.gz'
    if archived.exists():
        for r in rows(archived):
            keys=[(r['config'],r['image_id'])]
            new=old_to_new.get(r['config'])
            if new is not None and r['image_id'] in reuse[new]:
                keys.append((new,r['image_id']))
            for key in keys:
                add_times(r,by_path.get(key,[]))
    for key,r in by_image.items():
        if isinstance(r.get('trace'),list):
            add_times(r,by_path.get(key,[]))
    csvout(G/'lexical_events.csv',event_rows)

def yield_rows(config,panel,rr,endpoints,events,candidates,holdout,source):
    for r in rr:
        i=r.get('image_id')
        if i is None:
            i=int(Path(r['image']).stem.split('_')[-1])
        status='COMPLETE' if r.get('status','COMPLETE')=='COMPLETE' and MASK not in r['ids'] else 'INCOMPLETE'
        txt=r['text']
        ids=r['ids']
        body=ids[:ids.index(EOT)] if EOT in ids else ids
        lex,ss,ev=contents(txt)
        cnt=Counter(x[0] for x in ev)
        endpoints.append(dict(config=config,panel=panel,image_id=i,status=status,nfe=r.get('nfe'),
                              effective_tokens=len(body),raw_adjacent=sum(a==b for a,b in zip(body,body[1:])),
                              r3_evaluable=sum(len(v) for v in ss.values())>=2,
                              R1=lex['R1'],R2=lex['R2'],R3=cnt['R3']>0,content_words=lex['content_words'],
                              R1_events=cnt['R1'],R2_events=cnt['R2'],R3_events=cnt['R3'],source=source))
        if (panel=='EXP24_final500' and i in holdout) or (panel=='legacy_COCO100' and config in KEY.values() and config!='block32_threshold_090'):
            candidates.append(dict(config=config,panel=panel,image_id=i,output_status=status,review_status='PENDING',text=txt))
        if status!='COMPLETE' or not ev:
            continue
        enc=TOK.encode(txt,add_special_tokens=False)
        exact = enc.ids==body
        for j,(kind,ref,target,period) in enumerate(ev):
            refs=exact_ids(enc,ref) if exact else []
            tgts=exact_ids(enc,target) if exact else []
            events.append(dict(config=config,panel=panel,image_id=i,event=j,type=kind,period_or_words=period,
                               ref_text=txt[slice(*ref)],target_text=txt[slice(*target)],
                               ref_span=refs,target_span=tgts,lexical_status='AUTOMATIC_LEXICAL',
                               semantic_status='UNREVIEWED',trajectory_status='NO_ORIGINAL_DYNAMIC_MATCH' if exact else 'TOKEN_ROUNDTRIP_FAILED',
                               remask_status='UNVERIFIED'))

def add_times(r, events):
    if not events:
        return
    frames=r.get('frames') or r['trace']
    written={}
    for n,f in enumerate(frames,1):
        for j,t in f['writes']:
            written[j]=(n,f)
    for ev in events:
        targets=ev['target_span']
        refs=ev['ref_span']
        if not targets or not all(j in written for j in targets+refs):
            continue
        first=min(written[j][0] for j in targets)
        last=max(written[j][0] for j in targets)
        before=frames[last-1]['before']
        original=r['ids']
        visible=next((n for n,f in enumerate(frames[:last],1) if f.get('virtual') and
                      all(f['virtual'][j]==original[j] for j in targets+refs)),None)
        block=frames[last-1].get('block',frames[last-1].get('block_start'))
        block_size=r['B']
        block_prefix=sum(f.get('block',f.get('block_start'))==block for f in frames[:last-1])
        max_steps=(r['S'] or 256)//(256//block_size)
        same=all(block<=j<block+block_size for j in targets)
        all_ref=all(before[j]!=MASK for j in refs)
        repl_budget=max_steps-block_prefix
        reversible=sum(before[j]!=MASK for j in targets)
        ev.update(trajectory_status='ARCHIVED_REPLAY_COORDINATES',first_target_write=first,full_target_write=last,
                  first_virtual_exact_id_witness=visible,actual_commits_at_completion=len(frames[last-1]['writes']),
                  block=block,single_active_block=same,reference_precommitted=all_ref,remaining_block_budget=repl_budget,
                  precommitted_target_tokens=reversible,
                  remask_status='GEOMETRY_CANDIDATE_UNREVIEWED' if same and all_ref and reversible and repl_budget>1 else
                  'NOT_QUALIFIED_AT_COMPLETION_FRAME')

if __name__=='__main__':
    main()
