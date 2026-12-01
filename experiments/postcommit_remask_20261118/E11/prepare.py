"""Audit only currently committed words, and freeze matched E11 states before inference."""
from collections import Counter
from csv import DictWriter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/'E10'))
from prepare_e10 import TK,MASK,EOS,SPECIAL,e1,ids_sha,sha,read,quotas
from native import runs
from soft import lexical
from audit_trajectory import committed_runs

PRIMARY={('007','full_phrase'),('066','full_sentence'),('022','full_phrase'),('059','full_sentence')}
FINGERPRINTS={'E9-R':'e9r_manifest.json','E10':'e10_manifest.json','E9':'e9_manifest.json'}


def write(name,data,immutable=False):
    dst=HERE/name
    text=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if immutable and dst.exists():
        assert dst.read_text()==text
    else:
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(text)
        tmp.replace(dst)


def csv_out(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=DictWriter(f,keys)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def token_text(ids,positions):
    return TK.decode([ids[p] for p in positions],skip_special_tokens=False)


def words(text):
    return tuple(w.casefold() for w in re.findall(e1.WORD,text))


@lru_cache(maxsize=2000)
def scanned(x):
    return runs(x)


def within_one_edit(a,b):
    if len(a)==len(b):
        return sum(x!=y for x,y in zip(a,b,strict=True))<=1
    longer,shorter=(a,b) if len(a)>len(b) else (b,a)
    return len(longer)==len(shorter)+1 and any(longer[:i]+longer[i+1:]==shorter for i in range(len(longer)))


def visible(x,signature):
    phrase,sentence,rejected=scanned(tuple(x))
    exact={}
    for kind,source in [('EXACT_PHRASE',phrase),('EXACT_SENTENCE',sentence)]:
        for v in source.get(tuple(signature),[]):
            exact[tuple(v['positions'])]=dict(kind=kind,positions=v['positions'],words=list(signature))
    keys=list(exact)
    exact=[exact[p] for p in keys if not any(set(p)<set(q) for q in keys)]
    target_sub={tuple(signature[l:r]) for l in range(len(signature)) for r in range(l+3,len(signature)+1)
                if any(w not in e1.FUNCTION for w in signature[l:r])}
    others={}
    for sig,items in sentence.items():
        if sig!=tuple(signature) and within_one_edit(sig,tuple(signature)):
            for item in items:
                pos=tuple(item['positions'])
                others[pos]=dict(kind='VISIBLE_SENTENCE_ONE_EDIT',positions=list(pos),words=list(sig))
    for group in lexical(x):
        for l in range(len(group)):
            for r in range(l+3,min(l+len(signature),len(group))+1):
                seq=tuple(w for w,_,_ in group[l:r])
                if seq in target_sub:
                    kind='PARTIAL_EXACT'
                elif len(seq)>=4 and (
                    len(seq)==len(signature) and within_one_edit(seq,tuple(signature))
                    or tuple(signature[:3])==('on','the','left') and len(seq)==4 and
                    seq[:2]==('on','the') and seq[-1]=='side' and seq[2] in ('left','right','the')
                ):
                    kind='VISIBLE_ONE_WORD_VARIANT'
                else:
                    continue
                pos=tuple(sorted({p for _,ids,_ in group[l:r] for p in ids}))
                if any(set(pos)<=set(v['positions']) for v in exact):
                    continue
                others[pos]=dict(kind=kind,positions=list(pos),words=list(seq))
    keys=list(others)
    return exact+[others[p] for p in keys if not any(set(p)<set(q) for q in keys)],rejected


def role_profile(text):
    # Explicit lexical proxies, not a POS model. Retain a punctuation count to
    # avoid matching a complete sentence to a fragment without reporting it.
    ws=words(text)
    return dict(function=sum(w in e1.FUNCTION for w in ws),content=sum(w not in e1.FUNCTION for w in ws),
                number=len(re.findall(r'\b\d+\b',text)),punctuation=len(re.findall(r'[.!?,;:]',text)),
                word_count=len(ws),adjacent_word_duplicates=sum(a==b for a,b in zip(ws,ws[1:])))


def primitive_meta(s,coords):
    old=s['born']
    middle=lambda v:mean(v)
    lo,hi=coords[0],coords[-1]
    legal=[p for p in range(max(0,lo-4),min(s['gen_len']-1,hi+5)) if not lo<=p<=hi]
    return dict(center_distance=abs(middle(coords)-middle(s['B'])),
                signed_center_distance=middle(coords)-middle(s['B']),
                mean_age=mean(s['forward']-old[p][0] for p in coords),mean_confidence=mean(old[p][1] for p in coords),
                nearby_committed=sum(s['state'][p] not in SPECIAL for p in legal)/max(1,len(legal)),
                position_center=middle(coords),**role_profile(token_text(s['state'],coords)))


def match_controls(s,candidates):
    x=s['state']; a=s['A']; k=len(a)
    blocked=set(a+s['B'])
    for item in candidates:
        # Exclude all discovered exact or locally overlapping current templates.
        blocked.update(item['positions'])
    # A different substring of the same reference sentence preserves the
    # event's own context and is unsuitable as ordinary context.
    _,sentences,_=scanned(tuple(x))
    for items in sentences.values():
        for item in items:
            contained=set(item['positions'])
            if set(a)<=contained or set(s['B'])<=contained:
                blocked.update(contained)
    ref=primitive_meta(s,a)
    scored=[]
    for lo,hi,terminal in committed_runs(x,SPECIAL):
        t=TK.decode(x[lo:hi],skip_special_tokens=False)
        enc=TK.encode(t,add_special_tokens=False)
        if enc.ids!=x[lo:hi] or '\ufffd' in t:
            continue
        for start in range(lo,hi-k+1):
            end=start+k
            poss=list(range(start,end))
            if blocked.intersection(poss):
                continue
            ca=enc.offsets[start-lo][0]; cb=enc.offsets[end-1-lo][1]
            if ca==0 and lo!=0:
                continue
            if cb==len(t) and not terminal and t[-1] not in '.!?;:,':
                continue
            if ca and (t[ca-1].isalnum() and t[ca].isalnum() or t[ca-1] in "'’-"):
                continue
            if cb<len(t) and (t[cb-1].isalnum() and t[cb].isalnum() or t[cb] in "'’-"):
                continue
            text=token_text(x,poss)
            if TK.encode(text,add_special_tokens=False).ids!=x[start:end] or not words(text):
                continue
            ordinary=primitive_meta(s,poss)
            if not ordinary['content']:
                continue
            diff={k:ordinary[k]-ref[k] for k in ordinary}
            d=diff
            # Unitless predeclared score with deterministic ties.
            score=(abs(d['center_distance'])/s['gen_len']+abs(d['mean_age'])/s['limit']
                   +abs(d['mean_confidence'])+abs(d['nearby_committed'])
                   +sum(abs(d[v]) for v in ('function','content','punctuation','number'))/(2*k)
                   +abs(d['position_center'])/(2*s['gen_len'])+ordinary['adjacent_word_duplicates']/k)
            scored.append(dict(positions=poss,ids=x[start:end],text=text,reference=ref,ordinary=ordinary,
                               imbalance=diff,score=score))
    scored.sort(key=lambda c:(c['score'],c['positions'][0]))
    return scored


def read_history():
    p=read(BASE/'E10/plan.json')
    s={}
    for entry in p['main']:
        case=entry['case']; stage=entry['stage']; f=entry['f']
        orig=next(r for r in p['original_cases'] if r['case']==case)
        spec=next(v for v in orig['stages'] if v['stage']==stage)
        archived=read(BASE/'E10/evidence/run'/f'{case}_{stage}_C.json')['arms']
        branches={r['name']:r for r in archived if r['name'] in ('C0','C1')}
        if stage=='full_phrase':
            h=read(BASE/'E9-R/evidence/run'/f'{case}_R2.json')['branches']
            hold=next(v for v in h if v['name']=='hold_3')
            branches['E9R_hold3']=dict(hold,frames=hold['trace'])
        s[(case,stage)]=dict(meta=orig,stage=stage,forward=f,gen_len=128,limit=32,
            state=entry['base_state'],A=entry['reference'],B=entry['scope'],words=spec['words'],
            all_trace=orig['trace'],branches=branches,orig=entry['original_ids'],source=orig['archive_trace_sha256'],
            first_diag=entry['historical_reuse']['C0']['trace'][0]['diagnostics'])
    a9=read(BASE/'E9/archived_traces.json')
    for entry in p['D']:
        case=entry['case']; stage='full_sentence'
        archived=read(BASE/'E10/evidence/run'/f'{case}_D.json')['arms']
        s[(case,stage)]=dict(meta=entry,stage=stage,forward=entry['forward'],gen_len=256,limit=64,
            state=entry['base_state'],A=entry['reference'],B=entry['span'],words=entry['words'],
            all_trace=a9[case]['64']['trace'],branches={r['name']:r for r in archived if r['name']!='partial_span'},
            orig=entry['original_ids'],source=entry['source_sha256'],
            first_diag=next(r for r in archived if r['name']=='full_span')['frames'][0]['watched'])
    return p,s


def audit_recovery(prefix,s):
    rows=[]
    for arm,r in s['branches'].items():
        first=True
        prior={}
        left_old=set()
        for f in r.get('frames',[]):
            shown,_=visible(f['before'],s['words'])
            # Commit candidates can be observed now, but future tokens may not.
            after,_=visible(f['after'],s['words'])
            before_keys={(v['kind'],tuple(v['positions'])) for v in shown}
            just=[v for v in after if (v['kind'],tuple(v['positions'])) not in before_keys
                  and not set(v['positions'])&set(s['B'])]
            new_context=[(p,id) for p,id in zip(f['positions'],f['ids'],strict=True) if p not in s['B']]
            diag=f.get('watched')
            if diag is None:
                diag={d['pos']:dict(old_probability=d['original_probability'],old_rank=d['original_rank'],
                                     top1=d['top1'],topk_ids=d['top5_ids'],margin=d['margin'],entropy_nats=d['entropy'])
                      for d in f.get('diagnostics',[])}
            diag={int(k):v for k,v in diag.items()}
            for p in s['B']:
                if p not in diag:
                    continue
                v=diag[p]
                old=s['state'][p]; top=v['top1']
                if top!=old:
                    left_old.add(p)
                recovered=top==old and prior.get(p,old)!=old and p in left_old
                prior[p]=top
                committed=f['after'][p] if f['after'][p]!=MASK else None
                rows.append(dict(prefix,source_arm=arm,forward=f['forward'],position=p,old_id=old,top1=top,
                    top1_text=TK.decode([top]),old_probability=v['old_probability'],old_rank=v['old_rank'],
                    margin=v['margin'],entropy_nats=v['entropy_nats'],top5_ids=v['topk_ids'],
                    flipped_to_old_after_nonold=recovered,commit_id=committed,commit_restored=committed==old if committed is not None else None,
                    is_first=first,context_commits=new_context,context_commit_pieces=[TK.decode([v]) for _,v in new_context],
                    new_visible_context_templates=just,outside_copy_count=sum(not set(k['positions'])&set(s['B']) for k in shown)))
            first=False
    return rows


def main():
    p,sources=read_history()
    hist={}
    for directory,manifest in FINGERPRINTS.items():
        f=BASE/directory/manifest
        hist[directory]=sha(f)
        if directory in ('E9-R','E10'):
            for name,h in read(f)['deliverable_sha256'].items():
                assert sha(f.parent/name)==h
    excluded=[];audit=[];recovery=[];matched=[];frozen=[]
    for (case,stage),s in sources.items():
        x=s['state']; f=s['forward']; meta=s['meta']
        start=dict(case=case,stage=stage,forward=f,image_id=str(meta['image_id']))
        assert s['all_trace'][f-1]['after']==x and len(s['all_trace'])==s['limit']
        assert all(x[j] not in SPECIAL for j in s['A']+s['B'])
        s['born']={pos:(fr['forward'],float(c)) for fr in s['all_trace'][:f]
                   for pos,c in zip(fr['positions'],fr.get('confidence',fr.get('commit_confidence')),strict=True)}
        copies,rejected=visible(x,s['words'])
        exact=[v for v in copies if v['kind'].startswith('EXACT')]
        assert any(v['positions']==s['A'] for v in exact)
        assert any(v['positions']==s['B'] for v in exact)
        old={str(k):x[k] for k in s['B']}
        a_hist=primitive_meta(s,s['A'])
        b_hist=primitive_meta(s,s['B'])
        attn=read(BASE/'E9-R/evidence/run'/f'{case}_R3_R5.json')['attention'] if s['gen_len']==128 and stage=='full_phrase' else []
        same_attn=[r for r in attn if r['condition']=='anchor_free' and r['query'] in s['B']]
        exact_attn={}
        if same_attn:
            exact_attn=dict(availability='ARCHIVE_same_target_only_first_forward',layers=sorted({r['layer'] for r in same_attn}),
                            query_heads_mean_reference_mass=mean(r['reference_mean_head_mass'] for r in same_attn),
                            query_heads_mean_image_mass=mean(r['image_mean_head_mass'] for r in same_attn),
                            ordinary_mass=None,aggregation='Mean over available query × layer rows; each archived row had mean over heads.')
        else:
            exact_attn=dict(availability='NOT_RECORDED_same_state',ordinary_mass=None)
        other=[v for v in copies if not set(v['positions'])&set(s['A']+s['B'])]
        for item in copies:
            pos=item['positions']
            audit.append(dict(start,**item,role='frozen_reference_A' if pos==s['A'] else 'frozen_target_B' if pos==s['B']
                              else 'other_visible',token_ids=[x[j] for j in pos],text=token_text(x,pos),context_commit_rate=(len(x)-x.count(MASK))/len(x),
                              visible_full_alternative_count=sum(v['kind'].startswith('EXACT') for v in other),
                              visible_other_template_count=len(other),rejected_unaligned_runs=rejected,
                              commit_forward=[s['born'][j][0] for j in pos],commit_probability=[s['born'][j][1] for j in pos],
                              attention=exact_attn if pos==s['B'] else None))
        recovery.extend(audit_recovery(start,s))
        if (case[-3:],stage) not in PRIMARY:
            excluded.append(dict(start,status='ARCHIVE_ONLY'))
            continue
        assert len(s['A'])==len(s['B'])
        candidates=match_controls(s,copies)
        for index,control in enumerate(candidates,1):
            matched.append(dict(start,rank=index,chosen=index==1,match_scope='LEGAL_WEAK_MATCH',reference_positions=s['A'],
                                reference_text=token_text(x,s['A']),**control))
        if not candidates:
            matched.append(dict(start,chosen=False,match_scope='NO_LEGAL_SAME_K_CONTIGUOUS_SPAN',reference_positions=s['A']))
        K=len(s['B']); m=x.count(MASK); R=s['limit']-f
        natural=quotas(m+K,R)
        joint=quotas(m+2*K,R)
        c=candidates[0]['positions'] if candidates else None
        feasibility=dict(native_mask=m,natural_target_only=natural,matched_joint=joint,matched_asym_natural=natural,
                         asym_explicit_restore=K,asym_can_finish_before_last=sum(natural[:-1])>=K,
                         rank_selection='Unmodified native confidence ranking over eligible positions; no low-confidence forcing.',
                         asym_rule='Reveal only when target B fully naturally committed; require a later native Forward.',
                         dynamic_guarantee=False)
        native=[dict(forward=r['forward'],before=r['before'],after=r['after'],positions=r['positions'],proposed=r['proposed'],
                     commit_confidence=r.get('confidence',r.get('commit_confidence'))) for r in s['all_trace'][f:]]
        c0=s['branches'].get('C0') or s['branches']['full_span']
        historical=dict(final_ids=c0['final_ids'],logical_nfe=c0['logical_nfe'],scope=K,frames=c0['frames'],raw_source=c0['status'])
        frozen.append(dict(start,**{k:meta[k] for k in ('image','image_sha256','prompt','conv_template','expanded_prompt_tokens')},
            gen_len=s['gen_len'],limit=s['limit'],state=x,state_sha256=ids_sha(x),A=s['A'],B=s['B'],C=c,words=s['words'],
            native=native,orig=s['orig'],archival_trace_sha256=s['source'],from_e5e=meta.get('e5e_validation'),
            normal_status='LEGAL_WEAK_MATCH' if c else 'NO_LEGAL_NORMAL',remaining_templates=other,
            feasibility=feasibility,archive_C0=historical,first_diag=s['first_diag'],
            old_ids=old,A_profile=a_hist,B_profile=b_hist))
    csv_out('e11_visible_reference_audit.csv',audit)
    csv_out('e11_recovery_timeline.csv',recovery)
    csv_out('e11_normal_span_matching.csv',matched)
    plan=dict(states=frozen,archive_only=excluded,source_manifests=hist,seed=p['seed'],environment=p['environment'],
              tokenizer_sha256=p['tokenizer_sha256'],source_lock=p['source_lock'],
              gate={'numerical_tolerance':1e-6,'rule':'Reference-specific delta and reduction versus B1 must both exceed tolerance, per image.',
                    'if_no_c':'B3 and C comparisons NOT_RUN; no extra fallback positions.',
                    'extra_copy_rule':'Only frozen A is removed. Other visible variants remain.'})
    write('plan.json',plan,immutable=True)
    write('seal.json',dict(plan_sha256=sha(HERE/'plan.json')),immutable=True)
    print([(r['case'],r['stage'],len(r['B']),r['C'],len(r['remaining_templates'])) for r in frozen])
    print(f'{len(audit)} current-visible spans; {len(recovery)} archived position/Forward rows; {len(matched)} controls')

if __name__=='__main__':
    main()
