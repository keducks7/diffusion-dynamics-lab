"""Inference from final generated text, archived predictions, and frozen EXP13 models."""
from collections import Counter,defaultdict
import hashlib
import math
import re
from time import perf_counter

import numpy as np
import spacy

from common import H,NATIVE_PATH,ATT_PATH,SPLIT_PATH,TOK,STOP,GUARD_WORDS,GENERIC,SENTENCE,avg,jl,dump,read,signature
from score import Encoder,atomic,chunks,lexical,proposition_match

def parse_doc(doc):
    base=atomic(doc)
    # Include typed noun modifiers and signed predicates even when EXP13 atomic coverage is sparse.
    tokens={x.lemma_.casefold() for x in doc if (x.pos_ in {'NOUN','PROPN','VERB','ADJ','ADV','NUM'} and not x.is_stop
            or x.lemma_.casefold() in GUARD_WORDS) and x.lemma_.casefold() not in GENERIC}
    guards={x.lemma_.casefold() for x in doc if x.lemma_.casefold() in GUARD_WORDS or x.like_num}
    return dict(atoms=base,content=tokens,guards=guards)

def guard(candidate,ref,exact):
    if exact:
        return True,[]
    a,b=candidate['atoms'],ref['atoms']
    reasons=[]
    for group in a:
        if a[group]-b[group]:
            reasons.append('UNMATCHED_'+group.upper())
    if not a['entity'] or not any(a[k] for k in a if k!='entity'):
        reasons.append('NO_BOUND_PROPOSITION_COVERAGE')
    if candidate['guards']!=ref['guards']:
        reasons.append('NEGATION_NUMBER_OR_MODALITY_DIFFERS')
    if candidate['content']-ref['content']:
        reasons.append('UNMATCHED_CONTENT_LEMMAS')
    return not reasons,reasons

def sentences(d):
    enc=TOK.encode(d['text'],add_special_tokens=False)
    aligned=enc.ids==d['ids']
    out=[]
    for match in SENTENCE.finditer(d['text']):
        raw=match[0]
        if len(signature(raw))<4:
            continue
        a=match.start()+len(raw)-len(raw.lstrip());b=match.end()
        text=d['text'][a:b]
        pos=[j for j,(x,y) in enumerate(enc.offsets) if x<y and x<b and y>a]
        assert pos
        out.append(dict(j=len(out),text=text,start=a,end=b,positions=pos if aligned else [],token_roundtrip=aligned))
    return out

def split_clause(text,doc):
    # Both pieces need an explicit subject and finite/lexical verb; no invented subject or connector.
    options=list(re.finditer(r',\s*(?:and|but)\s+',text,re.I))
    if len(options)!=1:
        return None
    m=options[0]
    parts=[text[:m.start()].strip(),text[m.end():].strip().rstrip('.!?')]
    if any(len(signature(x))<4 or STOP.match(x) for x in parts):
        return None
    indices=[(0,m.start()),(m.end(),len(text))]
    for lo,hi in indices:
        children=[t for t in doc if lo<=t.idx<hi]
        if not any(t.dep_ in {'nsubj','nsubjpass'} and t.pos_ in {'NOUN','PROPN'} for t in children):
            return None
        if not any(t.pos_ in {'VERB','AUX'} for t in children):
            return None
    return [v.rstrip('.')+'.' for v in parts],[[0,m.start()],[m.end(),len(text)]]

def scored_pair(text,ref,emb,facts):
    a,b=text,ref['text']
    return dict(ref=ref,lex=lexical(a,b),
                emb=float(np.clip(emb[a]@emb[b],0,1)),
                atom=proposition_match(facts[a]['atoms'],facts[b]['atoms']),
                exact=' '.join(a.casefold().split())==' '.join(b.casefold().split()))

def main():
    t0=perf_counter()
    cost={}
    t=perf_counter();docs=jl(NATIVE_PATH);cost['native_archive_read_s']=perf_counter()-t
    panels=read(SPLIT_PATH)
    split={i:k for k in ('dev','test') for i in panels[k]}
    assert len(split)==len(docs)==100
    sentences_by={d['image_id']:sentences(d) for d in docs}
    texts=list(dict.fromkeys(x['text'] for seq in sentences_by.values() for x in seq))
    t=perf_counter()
    parser=spacy.load('en_core_web_sm',disable=['ner'])
    embedding=Encoder('embedding');nli=Encoder('nli')
    cost['model_load_s']=perf_counter()-t
    t=perf_counter()
    parsed=dict(zip(texts,parser.pipe(texts,batch_size=64),strict=True))
    fragments={}
    for text in texts:
        f=split_clause(text,parsed[text])
        if f:
            fragments[text]=f
    add=list(dict.fromkeys(a for parts,_ in fragments.values() for a in parts if a not in parsed))
    parsed.update(zip(add,parser.pipe(add,batch_size=64),strict=True))
    facts={x:parse_doc(doc) for x,doc in parsed.items()}
    cost['dependency_atoms_s']=perf_counter()-t
    emb={}
    t=perf_counter()
    for batch in chunks(list(parsed),48):
        emb.update(zip(batch,embedding.infer(batch),strict=True))
    cost['embedding_s']=perf_counter()-t
    requests={}
    NLI={}
    t=perf_counter()
    for i,ss in sentences_by.items():
        for x in ss:
            prior=ss[:x['j']]
            full=[dict(j=y['j'],text=y['text'],part=None) for y in prior]
            prior_parts=full+[dict(j=y['j'],text=z,part=k) for y in prior
                             for k,z in enumerate(fragments.get(y['text'],([],[]))[0])]
            work=[('full',x['text'],full)]
            if x['text'] in fragments:
                work.extend((str(k),z,prior_parts) for k,z in enumerate(fragments[x['text']][0]))
            for key,text,refs in work:
                all_pairs=[scored_pair(text,y,emb,facts) for y in refs]
                if all_pairs:
                    short=sorted(all_pairs,key=lambda q:-q['emb'])[:2]
                    for name in ('lex','atom'):
                        p=max(all_pairs,key=lambda q:q[name])
                        if p not in short:
                            short.append(p)
                    for r in short:
                        NLI.setdefault((text,r['ref']['text']),None)
                else:
                    short=[]
                requests[i,x['j'],key]=(text,all_pairs,short)
    cost['pair_search_s']=perf_counter()-t
    t=perf_counter()
    for batch in chunks(list(NLI),20):
        scores=nli.infer(batch+[(b,a) for a,b in batch])
        for pair,p,q in zip(batch,scores[:len(batch)],scores[len(batch):],strict=True):
            NLI[pair]=(float(p),float(q))
    cost['bidirectional_nli_s']=perf_counter()-t
    resolved={}
    for key,(text,pairs,short) in requests.items():
        for r in short:
            rr=r['ref']['text']
            r['nli_pair']=NLI[text,rr]
            r['nli']=min(r['nli_pair'])
            r['hybrid']=(r['lex']+r['emb']+r['atom']+r['nli'])/4
        bests={}
        for name,score in [('M0','lex'),('M1','emb'),('M2','nli'),('M3','atom'),('M4','hybrid')]:
            group=short if score in {'nli','hybrid'} else pairs
            if not group:
                continue
            # First maximize score, then use earliest preceding evidence.
            r=max(group,key=lambda p:(p[score],-p['ref']['j']))
            ref=r['ref']
            eligible,reasons=guard(facts[text],facts[ref['text']],r['exact'])
            bests[name]=dict(score=r[score],reference=ref,exact=r['exact'],guard=eligible,guard_failures=reasons,
                             novel_lemmas=sorted(facts[text]['content']-facts[ref['text']]['content']),
                             missing_bound_slots={k:sorted(map(str,a-facts[ref['text']]['atoms'][k])) for k,a in facts[text]['atoms'].items() if a-facts[ref['text']]['atoms'][k]},
                             pair_signals=dict(embedding=r['emb'],lexical=r['lex'],atomic=r['atom'],nli=r.get('nli_pair')))
        resolved[key]=bests
    observed=[];snapshots={};snap_texts=set()
    t=perf_counter()
    for d in docs:
        i=d['image_id']; ss=sentences_by[i]
        first={j:(f['t'],f) for f in d['frames'] for j,_ in f['writes']}
        for x in ss:
            k=(i,x['j'],'full')
            found=resolved[k]
            row=dict(image_id=i,split=split[i],source_sha=d['sha'],**x,best=found,
                     dependent_start=bool(STOP.match(x['text'])),
                     atom_types={name:sorted(map(str,v)) for name,v in facts[x['text']]['atoms'].items()})
            if x['text'] in fragments:
                clauses,bounds=fragments[x['text']]
                row.update(split_fragments=clauses,fragment_offsets=bounds,
                           split_best=[resolved[i,x['j'],str(j)] for j in range(2)])
            observed.append(row)
            if not found or not x['token_roundtrip']:
                continue
            ref=ss[found['M4']['reference']['j']]
            a,b=x['positions'],ref['positions']
            ta,tb=[first[j][0] for j in a],[first[j][0] for j in b]
            row['dynamic']=dict(commit=(avg(ta)-avg(tb))/len(d['frames']),
                                target_commit_mean=avg(ta),reference_commit_mean=avg(tb))
            pa=[];pb=[];ha=[];hb=[]
            for target,ps,es in [(a,pa,ha),(b,pb,hb)]:
                for j in target:
                    stats=next((z for z in first[j][1]['stats'] if z[0]==j),None)
                    if stats:
                        ps.append(stats[1]);es.append(stats[2])
            row['dynamic'].update(confidence=avg(pa)-avg(pb) if pa and pb else None,
                                  entropy=avg(hb)-avg(ha) if ha and hb else None,
                                  target_stats_n=len(pa),ref_stats_n=len(pb),commit_confidence=avg(pa),commit_entropy=avg(ha))
            frames=[f for f in d['frames'] if max(tb)<f['t']<=max(ta) and set(a)&set(f['eligible'])]
            if len(frames)>4:
                frames=[frames[j*(len(frames)-1)//3] for j in range(4)]
            pairs=[]
            for f in frames:
                ids=[f['virtual'][j] for j in a]
                virtual=TOK.decode(ids,skip_special_tokens=False)
                if any(x in virtual for x in ('<|','[MASK]')) or not virtual.strip():
                    continue
                pairs.append((f['t'],virtual))
                snap_texts.add(virtual)
            snapshots[i,x['j']]=(ref['text'],pairs)
    cost['commit_confidence_and_virtual_extract_s']=perf_counter()-t
    t=perf_counter()
    add=sorted(snap_texts-emb.keys())
    for batch in chunks(add,48):
        emb.update(zip(batch,embedding.infer(batch),strict=True))
    for row in observed:
        key=(row['image_id'],row['j'])
        if key not in snapshots:
            continue
        ref,pairs=snapshots[key]
        stats=[dict(frame=f,ref_cosine=float(np.clip(emb[v]@emb[ref],0,1)),virtual=v) for f,v in pairs]
        row['dynamic'].update(persistence=avg([x['ref_cosine']>=.85 for x in stats]),persistence_samples=stats)
    cost['virtual_embedding_and_matching_s']=perf_counter()-t
    t=perf_counter()
    visual={}
    for obj in jl(ATT_PATH):
        visual[obj['image_id']]={(t,j):(m,e) for t,j,l,m,e,_,_ in obj['queries'] if l==24}
    for row in observed:
        dyn=row.get('dynamic')
        if not dyn:
            continue
        i=row['image_id'];src=visual.get(i,{})
        a=row['positions'];ref=sentences_by[i][row['best']['M4']['reference']['j']]
        b=ref['positions']
        at=[(m,e) for (t,j),(m,e) in src.items() if j in a and t<=dyn['target_commit_mean']+4]
        bt=[(m,e) for (t,j),(m,e) in src.items() if j in b and t<=dyn['reference_commit_mean']+4]
        ma,mb=avg([x[0] for x in at]),avg([x[0] for x in bt])
        ea,eb=avg([x[1] for x in at]),avg([x[1] for x in bt])
        dyn.update(visual_mass=mb-ma if ma is not None and mb is not None else None,
                   visual_entropy=ea-eb if ea is not None and eb is not None else None,
                   visual_target_query_obs=len(at),visual_ref_query_obs=len(bt))
    cost['visual_reads_and_matching_s']=perf_counter()-t
    dump(H/'evidence/runtime_candidates.jsonl',observed)
    cost.update(total_s=perf_counter()-t0,text_inputs=len(texts),fragment_inputs=len(parsed)-len(texts),
                virtual_embedded=len(add),nli_directed_pairs=2*len(NLI),embedding_batch=48,nli_pairs_per_batch=20,
                candidate_count=len(observed),dependent_clauses=sum(r['dependent_start'] for r in observed),
                gpu_forward=0,external_network_calls=0)
    (H/'evidence/runtime_cost.json').write_text(__import__('json').dumps(cost,indent=2)+'\n')
    print(cost,flush=True)

if __name__=='__main__':
    main()
