"""Freeze the E10 native/Oracle same-position panel and independent controls."""
from collections import Counter
import csv,hashlib,json,re,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
# E6's freeze has the immutable archive gate. Use a distinct module name
# because this file itself is a standalone entry point.
sys.path[:0]=[str(BASE/'E9-R'),str(BASE/'E9'),str(BASE/'E8'),str(BASE/'E7'),str(BASE/'E6')]
from native import TK,MASK,EOS,SPECIAL,e1
from analyze_a import lexical_observation
from soft import lexical,phrases

def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def save(name,value):
    p=HERE/name
    raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if p.exists() and name in ('plan.json','seal.json'):
        assert p.read_text()==raw
    else:
        p.write_text(raw)
def csv_out(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def single(word):
    text=' '+word
    v=TK.encode(text,add_special_tokens=False).ids
    assert len(v)==1 and TK.decode(v,skip_special_tokens=False)==text
    assert v[0] not in SPECIAL
    return v[0]

def quotas(n,steps):
    q,r=divmod(n,steps)
    assert q>0
    return [q+int(i<r) for i in range(steps)]

def archive_reviews():
    stage_defs=[
        ('Vanilla_S32_022','full_phrase',91,'sky','arches','structure',
         '发光拱形开口清晰可见。单个复数名词放在名词槽位，对应可见结构，功能词和关联谓词仍待模型生成。'),
        ('Vanilla_S32_022','full_sentence',91,'sky','arches','scene',
         '同一图同一单 Token 槽位。完整句撤销后诊断能否由 arches 诱导照明或位置等未强制事实。'),
        ('Vanilla_S32_007','full_phrase',40,'street','lane','scene',
         '画面右侧可见由白线划出的自行车道。lane 作为名词兼容 of the 槽位。具体关系和对应实体必须由其余位置生成。')]
    by={(c,stage):(pos,b2,b3,b4,note) for c,stage,pos,b2,b3,b4,note in stage_defs}
    source=read(BASE/'E9-R/plan.json')
    reviews=[]
    panels=[]
    for s in source['states']:
        case=s['case']
        r1=read(BASE/'E9-R/evidence/run'/(case+'_R1.json'))
        r2=read(BASE/'E9-R/evidence/run'/(case+'_R2.json'))
        proof=read(BASE/'E9-R/evidence/run'/(case+'_validation.json'))
        assert proof['final_ids_exact'] and proof['status']=='passed'
        k={('full_phrase' if r['name']=='full_phrase' else 'full_sentence'):r
           for r in r1 if r['name'] in ('full_phrase','full_sentence')}
        for stage in s['stages']:
            name=stage['stage']
            branch=k[name]
            assert branch['status']=='MEASURED'
            first=branch['trace'][0]
            scope=stage['span']
            baseline_words={w.casefold() for w in stage['words']}
            for f in branch['trace']:
                view=f['same_position_risk']['provisional_ids']
                for q in f['diagnostics']:
                    p=q['pos']
                    index=scope.index(p)
                    for rank,(token,prob) in enumerate(zip(q['top5_ids'],q['top5_p'],strict=True),1):
                        word=TK.decode([token],skip_special_tokens=False)
                        stripped=word.strip().casefold()
                        seq=view.copy();seq[index]=token
                        preview=TK.decode(seq,skip_special_tokens=False)
                        full_word=word.startswith(' ') and bool(re.fullmatch(e1.WORD,stripped)) and (
                            index==len(seq)-1 or TK.decode([seq[index+1]],skip_special_tokens=False).startswith((' ','\n','.','!','?',',',';',':')))
                        exact=TK.encode(preview,add_special_tokens=False).ids==seq
                        category='UNKNOWN'
                        reason='片段或预测上下文不足以确认完整语义'
                        if token==q['original_id'] or full_word and stripped in baseline_words:
                            category,reason='A','旧位置 ID 或原重复结构词'
                        elif full_word and stripped in ({'structure','scene','image'} if case.endswith('022') else
                                                        {'positioned','situated','found','towards','near','at','in','another','side','edge','part','scene'}):
                            category,reason='B','可维持原有泛化对象或改写原方位模板，未形成新事实'
                        elif full_word and ((case.endswith('022') and stripped in {'sky','dark','blue','glow'}) or
                                          (case.endswith('007') and stripped in {'street','road','bus'})):
                            category,reason='C','候选所指可能有图像依据，仍需完整句确认'
                        part='function' if stripped in e1.FUNCTION else 'possible_content' if re.fullmatch(e1.WORD,stripped) else 'unknown_or_punctuation'
                        reviews.append(dict(case=case,stage=name,budget=branch['budget'],forward=f['forward'],position=p,
                            old_id=q['original_id'],old_probability=q['original_probability'],old_rank=q['original_rank'],
                            rank=rank,token_id=token,token=word,probability=prob,top1_margin=q['margin'],entropy=q['entropy'],
                            single_word_in_provisional_context=full_word,provisional_span_roundtrip=exact,
                            lexical_role=part,category=category,reason=reason,provisional_text=preview))
            if (case,name) not in by:continue
            pos,b2,b3,b4,note=by[case,name]
            anchors={'B0':None,'B1':stage['after'][pos],'B2':single(b2),'B3':single(b3),'B4':single(b4)}
            assert len(set(anchors.values()))==5
            diag=next(x for x in first['diagnostics'] if x['pos']==pos)
            assert anchors['B2'] in diag['top5_ids'] and anchors['B4'] in diag['top5_ids']
            # The slot is a full noun confirmed by context and padded by a
            # real punctuation token. Alternative candidates preserve the slot.
            r=stage['after']
            assert pos in scope and TK.decode([r[pos+1]],skip_special_tokens=False) in ('.',',')
            assert TK.decode([r[pos]],skip_special_tokens=False).startswith(' ')
            for k0,v in anchors.items():
                if v is None:continue
                candidate=r[pos:pos+2].copy()
                candidate[0]=v
                assert TK.encode(TK.decode(candidate,skip_special_tokens=False),add_special_tokens=False).ids==candidate
            old_reuse={'C0':branch}
            if name=='full_phrase':old_reuse['C1']=next(r for r in r2['branches'] if r['name']=='hold_1')
            panels.append(dict(case=case,stage=name,f=stage['forward'],scope=scope,reference=stage['reference'],base_state=r,
                               initial_masked_state=first['before'],position=pos,anchor_ids=anchors,oracle_reason=note,
                               quotas=stage['quotas']['quotas'],target=s['target'],original_ids=s['original_ids'],
                               original_text=s['original_text'],initial_top5_archived=diag,source_state_sha256=stage['sha256'],
                               before_mask_sha256=ids_sha(first['before']),historical_reuse=old_reuse))
    csv_out('e10_topk_revision_analysis.csv',reviews)
    book=[]
    for p in panels:
        for k,id in p['anchor_ids'].items():
            book.append(dict(case=p['case'],stage=p['stage'],arm=k,position=p['position'],id=id,
                 token=TK.decode([id],skip_special_tokens=False) if id is not None else None,
                 same_position=True,tokens=0 if id is None else 1,source=('No anchor' if k=='B0' else 'Original ID' if k=='B1'
                    else 'Archived first masked Top-5' if k=='B2' else 'Frozen real-image Oracle' if k=='B3' else 'Generic noun from archived Top-5'),
                 oracle_reason=p['oracle_reason'] if k=='B3' else None))
    csv_out('e10_anchor_frozen_candidates.csv',book)
    return source,panels,book

def independent():
    e8=read(BASE/'E8/panel.json')['panel']
    source={r['case']:r for r in e8}
    raw=read(BASE/'E9/archived_traces.json')
    by=[r for r in read(BASE/'E8/length_stats.json')['tables'] if r['config']=='L256_S64' and r['sentence_pairs'] and not r['case'].endswith(('022','007'))]
    selected=[]
    audit=[]
    for x in by:
        case=x['case']
        if not x['roundtrip']:
            audit.append(dict(case=case,status='INELIGIBLE_terminal_token_roundtrip'))
            continue
        r=raw[case]['64']
        # Earliest observable pair that is also exactly validated at the
        # native endpoint. No preview-only event enters this panel.
        orig={e for e in lexical_observation(tuple(r['raw_ids']))[0] if e[0]=='Sentence_R3'}
        first=None
        for f in r['trace']:
            es=sorted(orig&lexical_observation(tuple(f['after']))[0],key=lambda q:(q[2],q[3]))
            if es:first=(f,es[0]);break
        if not first:
            audit.append(dict(case=case,status='INELIGIBLE_no_current_grounded_repeat'));continue
        f,(k,w,left,right)=first
        n=64-f['forward']
        ids=f['after']
        assert f['forward']+n==64 and r['actual_nfe']==64
        assert len(set(left)&set(right))==0 and all(ids[i] not in SPECIAL for i in left+right)
        birth={p:s['forward'] for s in r['trace'][:f['forward']] for p in s['positions']}
        copies=sorted((left,right),key=lambda a:(max(birth[p] for p in a),a[0]))
        ref,span=map(list,copies)
        eligible=[list(p) for _,p,_ in phrases(list(lexical(ids)),1,4)
                  if 2<=len(p)<=4 and set(p)<=set(span) and list(p)==list(range(p[0],p[-1]+1))]
        partial=max(eligible,key=lambda p:(len(p),p[0]),default=None)
        if not partial or n<2 or ids.count(MASK)<quotas(ids.count(MASK)+len(span),n)[0]:
            audit.append(dict(case=case,status='INELIGIBLE_span_or_budget'));continue
        meta={k:source[case][k] for k in ('case','image_id','image','image_sha256','prompt','conv_template','expanded_prompt_tokens')}
        selected.append(dict(meta,forward=f['forward'],span=span,reference=ref,words=list(w),partial=partial,base_state=ids,
             before_state_hash=ids_sha(ids),remaining=n,original_ids=r['raw_ids'],advance=r['trace'][f['forward']:],
             source_sha256=r['original_artifact_sha256'],original_text=TK.decode(r['ids'],skip_special_tokens=True),
             quotas_full=quotas(ids.count(MASK)+len(span),n),quotas_partial=quotas(ids.count(MASK)+len(partial),n)))
    selected.sort(key=lambda x:(-x['remaining'],x['image_id']))
    audit.extend(dict(case=x['case'],status='FROZEN_FOR_D' if j<4 else 'ELIGIBLE_OUTSIDE_FIXED_CAP',
                      forward=x['forward'],K=len(x['span']),partial_K=len(x['partial']),remaining=x['remaining'],
                      source_sha256=x['source_sha256']) for j,x in enumerate(selected))
    save('independent_eligibility.json',audit)
    return selected[:4]

def main():
    history=read(BASE/'E9-R/e9r_manifest.json')
    for k,h in history['deliverable_sha256'].items():assert sha(BASE/'E9-R'/k)==h
    source,panels,book=archive_reviews()
    d=independent()
    plan=dict(main=panels,D=d,seed=0,source_lock=source['source_lock'],environment=source['environment'],
         tokenizer_sha256=source['tokenizer_sha256'],original_cases=source['states'],
         methodology=dict(A='E9-R artifact only. UNKNOWN unless role and provisional token boundary defensible. C is a possible referent, not a verified claim.',
             B='One frozen slot. Verify two-token roundtrip and original punctuation. All fixed arms differ only by one slot; all other target masks identical.',
             C='One-step protection of all other remasked positions, no forced second anchor. Force slot plus complement within same native first quota, using the same current first masked logits for predicted complement.',
             D='Top four by remaining original S64 budget from exact terminal and readable early R3 outside 022 and 007; choose newly completed copy, ties later coordinate. Partial is rightmost longest legal 2–4 Token complete-word span. Hold one. Anchor generalization requires new supported visual proposition outside the forced token and quality-preserving repair.',
             causal_bound='No Anchor compared separately since it contains one more MASK. Old, native, Oracle and ordinary use exact same one-token slot. Oracle is external.',
             historical_s36='007 post-generation revision is archive-only in A and not pooled with the native-budget B/C.'),
         preserved_sha256={k:sha(BASE/path) for k,path in [('E9R','E9-R/e9r_manifest.json'),('E8','E8/e8_manifest.json'),('E9','E9/e9_manifest.json')]})
    save('plan.json',plan);save('seal.json',dict(plan_sha256=sha(HERE/'plan.json')))
    print('anchors',[(r['case'],r['stage'],r['position'],r['anchor_ids']) for r in panels])
    print('independent',[(r['case'],r['forward'],r['remaining'],len(r['span']),r['partial']) for r in d])

if __name__=='__main__':main()
