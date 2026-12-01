"""Pass-through SDPA instrumentation. Store only selected rows and bounded summaries."""
from contextlib import contextmanager
import math

MASK=126336
SPECIAL={126080,126081,126346,126347,126348}


def probability_rows(torch, query, key, mask, positions, scale=None, enable_gqa=False):
    """Reconstruct the retained rows from the actual post-RoPE kernel inputs."""
    assert query.shape[0]==key.shape[0]==1
    heads=query.shape[1]
    if key.shape[1]!=heads:
        assert enable_gqa and heads%key.shape[1]==0
        key=key.repeat_interleave(heads//key.shape[1],dim=1)
    selected=torch.as_tensor(positions,device=query.device,dtype=torch.long)
    with torch.autocast(device_type=query.device.type,enabled=False):
        score=(query[0].index_select(1,selected).float()@key[0].float().transpose(-1,-2))
        score*=scale if scale is not None else query.shape[-1]**-.5
        accessible=torch.ones_like(score,dtype=torch.bool)
        if mask is not None:
            m=mask.expand(1,heads,query.shape[-2],key.shape[-2])[0].index_select(1,selected)
            if m.dtype==torch.bool:
                accessible=m
            else:
                accessible=torch.isfinite(m)&(m!=torch.finfo(m.dtype).min)
                score=score+m.float()
        score=score.masked_fill(~accessible,-torch.inf)
        assert bool(accessible.any(dim=-1).all())
        prob=score.softmax(dim=-1)
        assert bool(torch.isfinite(prob).all())
        assert float((prob.sum(-1)-1).abs().max())<2e-6
    return prob.cpu(),accessible.cpu()


def token_groups(x,g0,vision_start,vision_count,query,entry,is_copy):
    end=g0+len(x)
    # Query itself is retained in the denominator and shown as a separate cell.
    groups={key:[] for key in ('OTHER_COPY','SAME_COPY','LOCAL_CONTEXT','OTHER_TEXT',
                             'UNCOMMITTED_MASK','IMAGE','PROMPT_SPECIAL','SELF')}
    i0=vision_start
    i1=vision_start+vision_count
    for key in range(end):
        p=key-g0
        if i0<=key<i1:
            group='IMAGE'
        elif key<g0:
            group='PROMPT_SPECIAL'
        elif p==query:
            group='SELF'
        elif x[p] in SPECIAL:
            group='PROMPT_SPECIAL'
        elif is_copy and p in entry['other_copy']:
            group='OTHER_COPY'
        elif is_copy and p in entry['same_copy']:
            group='SAME_COPY'
        elif abs(p-query)<=4:
            group='LOCAL_CONTEXT'
        elif x[p]==MASK:
            group='UNCOMMITTED_MASK'
        else:
            group='OTHER_TEXT'
        groups[group].append(key)
    return groups


def compact_row(torch, prob, access, groups, controls, x, g0, q, image_span):
    def measure(indices):
        keys=torch.as_tensor(indices,dtype=torch.long)
        available=keys[access[keys]]
        values=prob[available]
        n=len(available)
        mass=float(values.sum()) if n else None
        return dict(count=n,mass=mass,density=mass/n if n else None,
                    enrichment=mass*accessible_count/n if n else None,
                    max_key=float(values.max()) if n else None)
    accessible_count=int(access.sum())
    mask_keys={g0+i for i,t in enumerate(x) if t==MASK}
    vocab_regions={}
    for label,items in groups.items():
        committed=[k for k in items if k>=g0 and k not in mask_keys and x[k-g0] not in SPECIAL]
        result=measure(items)
        result['already_visible']=measure(committed)
        result['mask']=measure([k for k in items if k in mask_keys])
        vocab_regions[label]=result
    matched={}
    for label,control in controls.items():
        keys=[g0+i for i in control['positions']]
        refs=[g0+i for i in control['reference_positions']]
        measure_pair=lambda keys:dict(all=measure(keys),
              already_visible=measure([k for k in keys if k not in mask_keys]),
              mask=measure([k for k in keys if k in mask_keys]))
        matched[label]=dict(control=measure_pair(keys),reference=measure_pair(refs))
    ks=torch.topk(prob,min(8,accessible_count)).indices.tolist()
    key_region={p:label for label,keys in groups.items() for p in keys}
    top=[dict(position=k,weight=float(prob[k]),region=key_region[k],masked=k in mask_keys) for k in ks]
    positive=prob[prob>0]
    distance=(torch.arange(g0,g0+len(x))-(g0+q)).abs().float()
    v0,v1=image_span
    bins=[dict(lo=k,hi=min(k+32,v1),mass=float(prob[k:min(k+32,v1)].sum())) for k in range(v0,v1,32)]
    return dict(accessible_keys=accessible_count,regions=vocab_regions,matched=matched,top_keys=top,
        entropy_nats=float(-(positive*positive.log()).sum()),all_mask_mass=measure(sorted(mask_keys))['mass'],
        generation_distance_weighted_mass=float((prob[g0:]*distance).sum()),
        generation_distance_buckets={f'{lo}–{hi}':float(prob[g0:][(distance>=lo)&(distance<=hi)].sum())
                                     for lo,hi in ((0,0),(1,4),(5,16),(17,32),(33,64),(65,127))},
        generation_keys=prob[g0:].tolist(),image_bins=bins,
        prompt_keys=[[k,float(prob[k])] for k in groups['PROMPT_SPECIAL'] if k<g0])


@contextmanager
def capture(torch, case, step, trace, entries, layers, geometry, out, errors):
    functional=torch.nn.functional
    original=functional.scaled_dot_product_attention
    g0=geometry['expanded_prompt_tokens']
    start=geometry['vision_start']
    n_vision=geometry['vision_tokens']
    x=trace['before']
    row_queries=sorted({g0+q for e in entries for q in (e['query'],e['normal_query']) if q is not None})
    row_index={q:i for i,q in enumerate(row_queries)}
    called=0

    def pass_through(q,k,v,*args,**kwargs):
        nonlocal called
        layer=called
        called+=1
        result=original(q,k,v,*args,**kwargs)
        if layer not in layers or not row_queries or errors:
            return result
        try:
            mask=kwargs.get('attn_mask',args[0] if args else None)
            dropout=kwargs.get('dropout_p',args[1] if len(args)>1 else 0.)
            causal=kwargs.get('is_causal',args[2] if len(args)>2 else False)
            scale=kwargs.get('scale')
            gqa=kwargs.get('enable_gqa',False)
            assert not causal and dropout==0 and q.shape[-2]==k.shape[-2]==g0+len(x)
            p,available=probability_rows(torch,q,k,mask,row_queries,scale,gqa)
            for pair_id,entry in enumerate(entries):
                for kind,position in [('repeat',entry['query']),('normal',entry['normal_query'])]:
                    if position is None:
                        continue
                    groups=token_groups(x,g0,start,n_vision,position,entry,kind=='repeat')
                    if kind=='normal':
                        groups['OTHER_COPY']=[]
                    idx=row_index[g0+position]
                    for head in range(q.shape[1]):
                        metrics=compact_row(torch,p[head,idx],available[head,idx],groups,
                                      entry[kind+'_controls'],x,g0,position,(start,start+n_vision))
                        out.append(dict(case=case,step=step,layer=layer,head=head,q=position,
                           kind=kind,query_role=entry['role'],copy_index=entry['copy_index'],pair_id=pair_id,
                           actual_mask_dtype=str(mask.dtype) if mask is not None else None,
                           dtype=str(q.dtype),scale=scale if scale is not None else 1/math.sqrt(q.shape[-1]),
                           analytical_precision='FP32 from native SDPA input Q/K',
                           **metrics))
        except Exception as exc:
            errors.append(dict(case=case,step=step,layer=layer,error=repr(exc)))
        return result

    functional.scaled_dot_product_attention=pass_through
    try:
        yield
    finally:
        functional.scaled_dot_product_attention=original
        if called!=geometry['layers']:
            errors.append(dict(case=case,step=step,error='SDPA call count mismatch',calls=called))
