"""Measure formal R3 copies in real denoising order, with within-image controls."""
import argparse
from collections import Counter,defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean
from tokenizers import Tokenizer

from threshold500 import EOT,MASK,WORD,END,FRAGMENT,read,write_atomic

def sentences(text,enc):
    out=[]
    for piece in FRAGMENT.finditer(text):
        end=END.match(text,piece.end())
        signature=tuple(v.casefold() for v in WORD.findall(piece.group()))
        if not end or len(signature)<4 or (len(end[0])>=3 and set(end[0])=={'.'}):
            continue
        lo=piece.start()+len(piece.group())-len(piece.group().lstrip())
        hi=end.end()
        coords=[j for j,(a,b) in enumerate(enc.offsets) if b>a and b>lo and a<hi]
        if coords:
            out.append(dict(signature=signature,positions=coords,text=text[lo:hi],index=len(out)))
    return out

def build_writes(frames):
    record={}
    for i,frame in enumerate(frames,1):
        writes=frame['writes']
        raw_prob=frame.get('commit_probabilities')
        if raw_prob is not None:
            p=dict(zip([j for j,_ in writes],raw_prob,strict=True))
        else:
            p=dict(frame['p'])
        for j,t in writes:
            assert j not in record
            record[j]=dict(t=i,token=t,p=p.get(j),global_parallel=len(writes),fallback=bool(frame['fallback']))
    return record

def stats(section,writes,last_nfe,tau):
    positions=section['positions']
    w=[writes[j] for j in positions]
    counts=Counter(x['t'] for x in w)
    full=max(counts)
    probs=[x['p'] for x in w]
    ok=all(p is not None for p in probs)
    last=[x for x in w if x['t']==full]
    return dict(tokens=len(w),first=min(counts),completed=full,normalized_phase=full/last_nfe,
                distinct_commit_rounds=len(counts),mean_p=mean(probs) if ok else None,
                high_p90=mean(p>=.9 for p in probs) if ok else None,
                pass_arm_tau=mean(p>=tau for p in probs) if ok else None,
                fallback_token_share=mean(x['fallback'] for x in w),
                own_last=counts[full],total_last=last[0]['global_parallel'],
                own_multi_token_share=mean(counts[x['t']]>1 for x in w),
                total_multi_token_share=mean(x['global_parallel']>1 for x in w),
                joint_same_frame=mean(x['p']>=.9 and counts[x['t']]>1 for x in w) if ok else None,
                joint_at_completion=counts[full]>1 and all(x['p']>=.9 for x in last) if ok else None,
                body_block=int((positions[-1])//32))

def match_normal(late,writes,normals):
    target=late['stats']
    compatible=[]
    for other in normals:
        m=other['stats']
        if (m['body_block']!=target['body_block'] or
            abs(m['tokens']-target['tokens'])>max(2,round(.2*target['tokens'])) or
            abs(m['completed']-target['completed'])>8):
            continue
        compatible.append((abs(m['completed']-target['completed']),abs(m['tokens']-target['tokens']),other['index'],other))
    return min(compatible,key=lambda x:x[:3])[-1] if compatible else None

def comparisons(paths,tok,tau):
    events=[]; audit=[]; token_controls=[]
    for r in paths:
        text=r['text']
        ids=r['ids']
        i=r['image_id']
        if MASK in ids or r.get('status','COMPLETE')!='COMPLETE':
            audit.append(dict(image_id=i,alignment='INCOMPLETE',multiple_groups=0,events=0))
            continue
        enc=tok.encode(text,add_special_tokens=False)
        if enc.ids!=ids:
            audit.append(dict(image_id=i,alignment='TOKEN_ROUNDTRIP_FAILED',multiple_groups=0,events=0))
            continue
        closed=sentences(text,enc)
        w=build_writes(r.get('frames') or r['trace'])
        if not all(j in w and w[j]['token']==ids[j] for s in closed for j in s['positions']):
            audit.append(dict(image_id=i,alignment='MISSING_OR_NONMATCHING_WRITE',multiple_groups=0,events=0))
            continue
        groups=defaultdict(list)
        for s in closed:
            s['stats']=stats(s,w,r['nfe'],tau)
            groups[s['signature']].append(s)
        normals=[ss[0] for ss in groups.values() if len(ss)==1]
        normal_pos={j for s in normals for j in s['positions']}
        normal_by_f=defaultdict(list)
        for j in normal_pos:
            x=w[j]
            if x['p'] is not None:
                normal_by_f[x['t']].append(x['p'])
        done=0
        for copies in (ss for ss in groups.values() if len(ss)>=2):
            earliest=min(s['stats']['completed'] for s in copies)
            first=[s for s in copies if s['stats']['completed']==earliest]
            for late in copies:
                if len(first)!=1 or late['stats']['completed']==earliest:
                    if len(first)!=1:
                        events.append(dict(image_id=i,status='TIED_EARLIEST_COMPLETION',index=late['index'],text=late['text']))
                    continue
                early=first[0]
                done+=1
                control=match_normal(late,w,normals)
                loose=[]
                for j in late['positions']:
                    x=w[j]
                    m=normal_by_f[x['t']]
                    if x['p'] is not None and m:
                        loose.append(x['p']-mean(m))
                if loose:
                    token_controls.extend((i,d) for d in loose)
                events.append(dict(image_id=i,status='ORDERED',index=late['index'],early_index=early['index'],
                                   text=late['text'],late_on_page=late['index']>early['index'],
                                   ref_complete_before_target_start=early['stats']['completed']<late['stats']['first'],
                                   same_forward_ordinary_count=len(loose),
                                   same_forward_ordinary_mean_p_difference=mean(loose) if loose else None,
                                   **{f'early_{k}':v for k,v in early['stats'].items()},
                                   **{f'late_{k}':v for k,v in late['stats'].items()},
                                   **({f'ordinary_{k}':v for k,v in control['stats'].items()} if control else {})))
        audit.append(dict(image_id=i,alignment='OK',multiple_groups=sum(len(x)>=2 for x in groups.values()),events=done))
    return events,audit,token_controls

def paired(events,left,right,metric):
    by=defaultdict(list)
    for r in events:
        a,b=r.get(left+'_'+metric),r.get(right+'_'+metric)
        if a is not None and b is not None:
            by[r['image_id']].append(float(a)-float(b))
    d=[mean(x) for x in by.values()]
    if not d:
        return dict(independent_images=0,paired_difference=None,ci_low=None,ci_high=None)
    if len(d)==1:
        return dict(independent_images=1,paired_difference=d[0],ci_low=None,ci_high=None)
    rng=random.Random(248090)
    b=sorted(mean(rng.choices(d,k=len(d))) for _ in range(3000))
    return dict(independent_images=len(d),paired_difference=mean(d),ci_low=b[74],ci_high=b[2924])

def cells(events,prefix,key):
    by=defaultdict(list)
    for r in events:
        v=r.get(f'{prefix}_{key}')
        if v is not None:
            by[r['image_id']].append(float(v))
    return mean(mean(a) for a in by.values()) if by else None

def csvout(path,rows):
    if not rows:
        return
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--tokenizer',required=True,type=Path)
    cli.add_argument('--config',required=True,choices=('C6','C7'))
    a=cli.parse_args()
    tau=.9 if a.config=='C6' else .8
    base=a.root
    root=base/'C6-results' if a.config=='C6' else base/'C7-results'
    root.mkdir(exist_ok=True)
    t=Tokenizer.from_file(str(a.tokenizer))
    def trajectories():
        if a.config=='C6':
            yield from read(base/'C6_history.json.gz')
        for p in sorted((base/'paths'/a.config).glob('*.json.gz')):
            yield read(p)
    ev,audit,controls=comparisons(trajectories(),t,tau)
    m=[x for x in ev if x['status']=='ORDERED']
    panels=[]
    for phase,g in [('ALL_ORDERED',m),('REFERENCE_ALREADY_COMPLETE',[x for x in m if x['ref_complete_before_target_start']])]:
        for k in ['mean_p','high_p90','pass_arm_tau','own_last','total_last','own_multi_token_share',
                  'total_multi_token_share','joint_same_frame','joint_at_completion']:
            for right in ('early','ordinary'):
                paired_rows=[x for x in g if x.get('late_'+k) is not None and x.get(right+'_'+k) is not None]
                panels.append(dict(config=a.config,panel=phase,comparison=f'late_minus_{right}',metric=k,
                                   late=cells(paired_rows,'late',k),control=cells(paired_rows,right,k),
                                   **paired(paired_rows,'late',right,k)))
    csvout(root/'repeat_commit_events.csv',ev)
    csvout(root/'repeat_commit_alignment.csv',audit)
    csvout(root/'repeat_commit_matched.csv',panels)
    by=defaultdict(list)
    for i,v in controls:
        by[i].append(v)
    summary=dict(config=a.config,completed_paths=len(audit),aligned_paths=sum(x['alignment']=='OK' for x in audit),
                 ordered_events=len(m),independent_images=len({x['image_id'] for x in m}),
                 later_is_later_in_text=sum(x['late_on_page'] for x in m),
                 strictly_preformed_reference=sum(x['ref_complete_before_target_start'] for x in m),
                 same_forward_ordinary_images=len(by),
                 same_forward_ordinary_p_delta=mean(mean(xs) for xs in by.values()) if by else None)
    write_atomic(root/'repeat_commit_summary.json',json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
