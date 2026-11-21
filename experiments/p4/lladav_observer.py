"""Read-only P4 observations. Formal use requires native IDs/NFE replay acceptance."""
import functools,inspect,linecache,math
from contextlib import ExitStack


def block_context(prompt,length,block,index,sequence_length):
    assert length>0 and block>0 and length%block==0 and 0<=index<length//block
    return dict(prompt_length=prompt,gen_length=length,block_length=block,block_index=index,
                active_absolute=[prompt+index*block,prompt+(index+1)*block],
                active_generated=[index*block,(index+1)*block],
                completed_generated=[0,index*block],sequence_length=sequence_length)


class KVTimeline:
    """Track logged K/V writes, independently from attention-output/MLP caching."""
    def __init__(self):self.rows={}
    def update(self,layer,partition,count,forward,positions=None,full=False):
        key=(layer,partition)
        row=self.rows.setdefault(key,[None]*count);assert len(row)==count
        if not full and positions is None:row[:]=[None]*count
        updated=list(range(count)) if full else list(positions or [])
        assert all(0<=i<count for i in updated)
        for i in updated:row[i]=forward
        return updated
    def ages(self,layer,partition,forward):
        return [None if value is None else forward-value for value in self.rows.get((layer,partition),[])]


def sampler_frame():
    frame=inspect.currentframe().f_back
    while frame:
        if frame.f_code.co_name=='generate_with_embeds':return frame
        frame=frame.f_back
    return None


def source_site():
    frame=inspect.currentframe().f_back
    while frame:
        if frame.f_code.co_filename.endswith(('cache_hook_LLaDA_V.py','modeling_llada.py')):
            return frame,dict(file=frame.f_code.co_filename,line=frame.f_lineno,
                              statement=linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip())
        frame=frame.f_back
    return None,None


def tensor_meta(value):
    if isinstance(value,dict):return {k:tensor_meta(v) for k,v in value.items()}
    if hasattr(value,'shape'):
        try:version=value._version
        except RuntimeError:version=None
        return dict(shape=list(value.shape),dtype=str(value.dtype),data_ptr=value.data_ptr(),version=version)
    return dict(type=type(value).__name__)


def mask_summary(mask):
    if mask is None:return dict(present=False,visibility='No mask restriction at this boundary; inspect actual attention implementation')
    result=dict(present=True,shape=list(mask.shape),dtype=str(mask.dtype))
    # Bounds only, never allocate or serialize a quadratic attention matrix.
    if mask.numel():
        lo,hi=float(mask.min()),float(mask.max())
        result.update(min=lo if math.isfinite(lo) else str(lo),max=hi if math.isfinite(hi) else str(hi),all_zero=lo==hi==0)
    else:result['empty']=True
    return result


class LLaDAVObserver:
    def __init__(self,model):
        self.model=model;self.stack=ExitStack();self.timeline=KVTimeline();self.context=None
        self.forwards=[];self.cache_events=[];self.refresh=[];self.projections=[];self.attention=[];self.layer=None
    def patch(self,obj,name,new):
        old=getattr(obj,name);setattr(obj,name,new);self.stack.callback(setattr,obj,name,old);return old
    def hook(self,handle):self.stack.callback(handle.remove)
    def stamp(self):return dict(forward=self.trace.nfe,layer=self.layer,context=dict(self.context) if self.context else None)
    def __enter__(self):
        from common import NativeTrace
        from llava.cache import dLLMCache
        from llava.hooks import cache_hook_LLaDA_V as cache_hook
        import torch.nn.functional as F
        self.trace=NativeTrace('p2')
        try:
            def before_model(module,args,kw):
                self.trace.forward();frame=sampler_frame();assert frame is not None,'Missing native sampler frame'
                d=frame.f_locals;embeds=kw.get('inputs_embeds',args[0] if args else None)
                self.context=block_context(int(d['inputs_embeds'].shape[1]),int(d['gen_length']),int(d['block_length']),int(d['num_block']),int(embeds.shape[-2]))
                self.forwards.append(dict(**self.stamp(),full_input_shape=list(embeds.shape),ids_before=d['x'][0,self.context['prompt_length']:self.context['prompt_length']+self.context['gen_length']].detach().cpu().tolist(),mask_at_model_boundary=mask_summary(kw.get('attention_mask'))))
            self.hook(self.model.model.register_forward_pre_hook(before_model,with_kwargs=True))
            old_sdpa=F.scaled_dot_product_attention
            def sdpa(q,k,v,*args,**kw):
                if self.context is not None:
                    bias=kw.get('attn_mask',args[0] if args else None)
                    self.attention.append(dict(**self.stamp(),implementation='actual_SDPA_call',query_tokens=int(q.shape[-2]),key_tokens=int(k.shape[-2]),is_causal=kw.get('is_causal',args[2] if len(args)>2 else False),mask=mask_summary(bias)))
                return old_sdpa(q,k,v,*args,**kw)
            self.patch(F,'scaled_dot_product_attention',sdpa)
            old_reset=dLLMCache.reset_cache
            @functools.wraps(old_reset)
            def reset(cache,*args,**kw):
                result=old_reset(cache,*args,**kw);self.timeline=KVTimeline()
                self.cache_events.append(dict(**self.stamp(),action='reset',prompt_length=cache.prompt_length));return result
            self.patch(dLLMCache,'reset_cache',reset)
            old_get=dLLMCache.get_cache
            @functools.wraps(old_get)
            def get(cache,layer_id,feature_name,cache_type):
                value=old_get(cache,layer_id,feature_name,cache_type)
                self.cache_events.append(dict(**self.stamp(),action='get',cache_layer=layer_id,feature=feature_name,partition=cache_type,clock=cache.current_step,tensor=tensor_meta(value),kv_age_by_position=self.timeline.ages(layer_id,cache_type,self.trace.nfe) if feature_name=='kv_cache' else None));return value
            self.patch(dLLMCache,'get_cache',get)
            old_set=dLLMCache.set_cache
            @functools.wraps(old_set)
            def set_(cache,layer_id,feature_name,features,cache_type):
                frame,site=source_site();d=frame.f_locals if frame else {};updated=None;basis=None
                if feature_name=='kv_cache' and isinstance(features,dict) and 'k' in features:
                    full=d.get('refresh_gen') if cache_type=='gen' else d.get('refresh_prompt')
                    index=d.get('index_from_attn_transfer') if cache_type=='gen' else None
                    positions=index[0].detach().cpu().tolist() if index is not None else None
                    basis='full_partition_refresh' if full else ('logged_adaptive_indices' if positions is not None else 'unknown_write_scope')
                    updated=self.timeline.update(layer_id,cache_type,int(features['k'].shape[1]),self.trace.nfe,positions,full=bool(full))
                result=old_set(cache,layer_id,feature_name,features,cache_type)
                self.cache_events.append(dict(**self.stamp(),action='set',cache_layer=layer_id,feature=feature_name,partition=cache_type,clock=cache.current_step,tensor=tensor_meta(features),updated_positions=updated,write_scope_basis=basis,source=site));return result
            self.patch(dLLMCache,'set_cache',set_)
            old_refresh=cache_hook.refresh_index
            @functools.wraps(old_refresh)
            def refresh(*args,**kw):
                value=old_refresh(*args,**kw);layer=kw.get('layer_id',args[3] if len(args)>3 else None)
                self.refresh.append(dict(**self.stamp(),cache_layer=layer,generated_positions=value.detach().cpu().tolist()));return value
            self.patch(cache_hook,'refresh_index',refresh)
            for lid,layer in enumerate(self.model.model.layers):
                def before_layer(module,args,kw,lid=lid):self.layer=lid
                self.hook(layer.register_forward_pre_hook(before_layer,with_kwargs=True))
                for label in ['q','k','v']:
                    def projected(module,args,label=label,lid=lid):
                        _,site=source_site();self.projections.append(dict(**self.stamp(),projection=label,projection_layer=lid,input_tokens=int(args[0].shape[-2]),source=site))
                    self.hook(getattr(layer.self_attn,label+'_proj').register_forward_pre_hook(projected))
                if hasattr(layer.self_attn,'attention_forward_for_cache'):
                    original=layer.self_attn.attention_forward_for_cache
                    def cached_attention(*args,_original=original,_lid=lid,**kw):
                        q,k,v=args[:3];q_index=kw.get('q_index');bias=kw.get('attention_bias',args[3] if len(args)>3 else None)
                        self.attention.append(dict(**self.stamp(),attention_layer=_lid,implementation='native_cache_attention_forward_for_cache',query_tokens=int(q.shape[1]),key_tokens=int(k.shape[1]),value_tokens=int(v.shape[1]),query_absolute_positions=q_index.detach().cpu().tolist() if q_index is not None else None,mask=mask_summary(bias)))
                        return _original(*args,**kw)
                    self.patch(layer.self_attn,'attention_forward_for_cache',cached_attention)
                else:
                    def native_attention(module,args,kw,lid=lid):
                        self.attention.append(dict(**self.stamp(),attention_layer=lid,implementation=type(module).__name__,mask=mask_summary(kw.get('attention_mask'))))
                    self.hook(layer.self_attn.register_forward_pre_hook(native_attention,with_kwargs=True))
            self.trace.__enter__();self.stack.callback(self.trace.__exit__,None,None,None)
            return self
        except BaseException:
            self.stack.close();raise
    def __exit__(self,*exc):self.stack.close()
    def result(self):
        return dict(nfe=self.trace.nfe,trace=self.trace.rows,forwards=self.forwards,cache_events=self.cache_events,refresh=self.refresh,projections=self.projections,attention=self.attention,
                    cost_definition='Actual model forwards; Q/K/V projection input-token counts including adaptive selection overhead; full-partition K/V writes and selected refresh indices logged separately. No FLOP or wall-time equivalence assumed.',
                    interpretation='Read-only observations. Cache K/V ages follow logged writes; unknown write scope stays unknown. Completed outputs remain generated-partition positions. No causal intervention performed.')
