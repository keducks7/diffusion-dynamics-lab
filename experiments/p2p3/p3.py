import argparse,inspect,json,os,sys,time,subprocess,re,ast
from pathlib import Path
from common import NativeTrace,metrics,quality,seed,sha,spans,wait_gpu,write
P=Path('/root/lkd/dLLM-dVLM-Phenomena');R=P/'outputs/p3'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,choices=[0,1,2,3],default=3);ap.add_argument('--model',choices=['mini21','mini20'],default='mini21')
    ap.add_argument('--compat-diagnostic',action='store_true');ap.add_argument('--validation-only',action='store_true');ap.add_argument('--continue-compat-formal',action='store_true');a=ap.parse_args()
    if a.compat_diagnostic:
        assert a.model=='mini21' and (a.validation_only or a.continue_compat_formal),'Compatibility formal run requires explicit continuation'
        if a.continue_compat_formal:
            assert not a.validation_only
            assert (R/'mini21_compat_diagnostic/validation20.passed.json').exists()
            assert (R/'mini21_compat_diagnostic/formal_release.json').exists()
        import fcntl
        lockdir=R/'attention_diagnostics';lockdir.mkdir(parents=True,exist_ok=True)
        gpu_lock=(lockdir/f'gpu{a.gpu}.lock').open('a');fcntl.flock(gpu_lock.fileno(),fcntl.LOCK_EX)
    name='LLaDA2.1-mini' if a.model=='mini21' else 'LLaDA2.0-mini';cp=P/'Models'/name
    wait_gpu(a.gpu);os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    conf=transformers.AutoConfig.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
    rope_before=dict(conf.rope_parameters) if a.compat_diagnostic else None
    if a.compat_diagnostic:
        rawconf=json.loads((cp/'config.json').read_text());conf.rope_parameters={**conf.rope_parameters,'rope_theta':rawconf['rope_theta'],'partial_rotary_factor':rawconf['partial_rotary_factor']}
    cls=get_class_from_dynamic_module(conf.auto_map['AutoModelForCausalLM'],str(cp),local_files_only=True)
    module=sys.modules[cls.__module__];compat={'adapted':False}
    # Compatibility only for dependency keyword rename, no mask value changes.
    if hasattr(module,'create_bidirectional_mask'):
        maskfn=module.create_bidirectional_mask;params=inspect.signature(maskfn).parameters
        if 'inputs_embeds' not in params and 'input_embeds' in params:
            def alias(*args,**kw):
                if 'inputs_embeds' in kw:kw['input_embeds']=kw.pop('inputs_embeds')
                return maskfn(*args,**kw)
            module.create_bidirectional_mask=alias;compat={'adapted':True,'mapping':'inputs_embeds -> input_embeds; no value changes'}
    if a.compat_diagnostic:
        from mini21_attention_diagnostic import binary_allow_mask
        base_mask=module.create_bidirectional_mask
        def binary_mask(*args,**kw):
            if kw.get('attention_mask') is not None:kw['attention_mask']=binary_allow_mask(kw['attention_mask'])
            return base_mask(*args,**kw)
        module.create_bidirectional_mask=binary_mask
        compat.update(variant='checkpoint_rope_bool_sdpa',rope_before=rope_before,rope_after=dict(conf.rope_parameters),mask_semantics='Explicit authorized FlowBlock-style boolean allow mask; not original baseline')
    tok=AutoTokenizer.from_pretrained(str(cp),trust_remote_code=True,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(cp),config=conf,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa' if a.compat_diagnostic else 'eager',device_map={'':'cuda:0'});model.eval();model.config.use_cache=False
    root=R/('mini21_compat_diagnostic' if a.compat_diagnostic else a.model);root.mkdir(parents=True,exist_ok=True)
    sampler=inspect.unwrap(model.generate);source=inspect.getsource(sampler)
    if a.model=='mini21':assert 'while True' in source and 'editing_threshold' in source and 'post_steps > max_post_steps' in source
    else:assert 'editing_threshold' not in inspect.signature(sampler).parameters,'Mini2.0 auxiliary must not expose Editing'
    write(root/'environment.json',dict(python=sys.version,executable=sys.executable,prefix=sys.prefix,torch=torch.__version__,transformers=transformers.__version__,model_revision=json.loads((R/(name+'.pin.json')).read_text()),sampler_sha256=sha(inspect.getsourcefile(sampler)),mask_keyword_compatibility=compat,budget_matching='Native steps does not control the while loop. Exact matched-NFE subsets are descriptive only; no forced truncation or claimed causal equal-budget gain.'))
    mask_stats=[]
    def mask_observer(module,args,kw):
        m=kw.get('attention_mask')
        if m is not None and len(mask_stats)<8:
            from common import finite
            mask_stats.append(dict(dtype=str(m.dtype),shape=list(m.shape),min=finite(m.min()),max=finite(m.max()),has_disallowed=bool((~m).any()) if m.dtype==torch.bool else bool((m<-.5).any())))
    layer=model.model.layers[0]
    attention=getattr(layer,'self_attn',None)
    if attention is None:attention=getattr(layer,'attention',None)
    if attention is None:raise RuntimeError('No supported attention module for read-only mask observation')
    handle=attention.register_forward_pre_hook(mask_observer,with_kwargs=True)
    def generate(sample,cond,trace):
        ids=tok.apply_chat_template([{'role':'user','content':sample['prompt']}],add_generation_prompt=True,tokenize=True,return_tensors='pt')
        ids=(ids['input_ids'] if hasattr(ids,'keys') else ids).to(model.device)
        state=NativeTrace('p3' if a.model=='mini21' else 'p3off');snapshots=[]
        native_forward=model.forward
        def counted_forward(*args,**kw):
            # The native sampler calls self.forward directly, bypassing Module hooks.
            state.forward()
            tensor=kw.get('input_ids',args[0] if args else None)
            if trace and a.model=='mini20' and tensor is not None:snapshots.append(tensor[0].detach().cpu().tolist())
            return native_forward(*args,**kw)
        model.forward=counted_forward
        seed();torch.cuda.synchronize();start=time.perf_counter()
        try:
            with torch.no_grad():
                if trace:
                    with state:output=model.generate(inputs=ids,**cond)
                else:output=model.generate(inputs=ids,**cond)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
        finally:
            model.forward=native_forward
        if trace and a.model=='mini20':
            final=getattr(state,'final_native_ids',ids[0].tolist()+output[0].tolist())
            for i,before in enumerate(snapshots):
                after=snapshots[i+1] if i+1<len(snapshots) else final
                g=int(ids.shape[1]);end=min(len(before),g+128)
                before=before[g:end];after=after[g:end]
                state.rows.append(dict(step=i,forward=i+1,block=(g+len(before)-1)//32,post_steps=None,before=before,after=after,positions=[j for j in range(min(len(before),len(after))) if before[j]==156895 and after[j]!=156895],edits=[],confidence=None,confidence_note='Mini2.0 auxiliary forward snapshots; per-token confidence not captured'))
        native_ids=output[0].detach().cpu().tolist();prompt_ids=ids[0].detach().cpu().tolist();state.native_ids=native_ids
        raw=native_ids
        if a.model=='mini20' and raw[:len(prompt_ids)]==prompt_ids:raw=raw[len(prompt_ids):]
        return raw,state,seconds,prompt_ids
    conditions=[]
    for t in [.70,.95]:
        if a.model=='mini21':
            for post in [0,4,8,16]:conditions.append((f'on_t{t}_p{post}',dict(gen_length=128,block_length=32,temperature=0.,eos_early_stop=True,threshold=t,editing_threshold=.5,max_post_steps=post)))
            conditions.append((f'off_t{t}',dict(gen_length=128,block_length=32,temperature=0.,eos_early_stop=True,threshold=t,editing_threshold=1.,max_post_steps=16)))
            conditions.append((f'off_t{t}_p0',dict(gen_length=128,block_length=32,temperature=0.,eos_early_stop=True,threshold=t,editing_threshold=1.,max_post_steps=0)))
        else:conditions.append((f'off_t{t}',dict(gen_length=128,block_length=32,temperature=0.,eos_early_stop=True,threshold=t)))
    gatechecks=[dict(id='arithmetic',prompt='Calculate 1+5-28*0.5-200. Return the numeric answer.',expected='-208'),dict(id='add',prompt='What is 17 plus 25? Return the number.',expected='42'),dict(id='multiply',prompt='What is 9 times 8? Return the number.',expected='72'),dict(id='qa',prompt='Name the capital city of France.',expected='Paris'),dict(id='code',prompt='Write only Python code defining add(a, b) which returns a + b.',kind='code'),dict(id='summary',prompt='Summarize: A village library opened on Monday. Volunteers donated two hundred books. The library is free for residents.',kind='summary')]
    def readable(text):
        controls=[c for c in text if ord(c)<32 and c not in '\n\r\t']
        letters=[c for c in text if c.isalpha()]
        return bool(text.strip()) and '\ufffd' not in text and not controls and (not letters or sum(c.isascii() for c in letters)/len(letters)>.6)
    def gate_check(sample,text):
        if not readable(text):return False
        if sample.get('kind')=='code':
            code=text.strip();match=re.search(r'```(?:python)?\s*\n(.*?)```',code,re.S)
            if match:code=match.group(1)
            try:tree=ast.parse(code)
            except SyntaxError:return False
            return any(isinstance(n,ast.FunctionDef) and n.name=='add' for n in ast.walk(tree))
        if sample.get('kind')=='summary':return bool(re.search(r'librar|books',text,re.I)) and len(text.split())>=5
        if sample['expected'].startswith('-') or sample['expected'].isdigit():return bool(re.search(r'(?<![\d.])'+re.escape(sample['expected'])+r'(?![\d.])',text))
        return bool(re.search(r'\b'+re.escape(sample['expected'])+r'\b',text,re.I))
    try:
        gate_outputs=[]
        for sample in gatechecks:
            gatecond=dict(conditions[0][1])
            if a.compat_diagnostic:gatecond.update(gen_length=512,max_post_steps=16)
            ids,state,seconds,promptids=generate(sample,gatecond,False);text=tok.decode(ids,skip_special_tokens=True)
            ok=gate_check(sample,text)
            gate_outputs.append(dict(id=sample['id'],prompt=sample['prompt'],prompt_ids=promptids,raw_ids=ids,text=text,passed=ok,nfe=state.nfe,generation=gatecond,scope='IO smoke only; validation and formal stay L128'))
        write(root/'io_gate.json',dict(samples=gate_outputs,attention_masks=mask_stats))
        if not all(x['passed'] for x in gate_outputs):raise RuntimeError('blocked_by_io_gate: fixed arithmetic/QA checks failed; no formal editing experiment')
        # A4D float 0/1 mask must not silently act as additive eager-attention bias.
        if mask_stats and any(len(x['shape'])==4 and x['dtype']!='torch.bool' and x['min'] is not None and x['min']>=0 and x['max'] is not None and x['max']>0 for x in mask_stats):raise RuntimeError('blocked_by_mask_semantics: 0/1 float mask reached eager attention; no silent repair')
        for phase,filename in [('validation20','validation20.jsonl'),('formal164','samples164.jsonl')]:
            if a.validation_only and phase=='formal164':break
            samples=[json.loads(l) for l in (R/filename).read_text().splitlines() if l.strip()]
            phaseout=root/phase;phaseout.mkdir(exist_ok=True)
            for label,cond in conditions:
                dst=phaseout/(label+'.jsonl');rows=[]
                if dst.exists():rows=[json.loads(l) for l in dst.read_text().splitlines() if l.strip()]
                done={x['id'] for x in rows};assert len(done)==len(rows)
                with dst.open('a') as f:
                    for sample in samples:
                        if sample['id'] in done:continue
                        ref,ns,t0,prompt=generate(sample,cond,False);raw,state,t1,_=generate(sample,cond,True)
                        assert raw==ref and state.native_ids==ns.native_ids,'Observer changed native IDs';assert state.nfe==ns.nfe
                        assert state.rows,'No editing trace; incompatible sampler'
                        if a.model=='mini21' and label.startswith('off_'):assert not any(e['edits'] for e in state.rows),'Native Off still edited; stop semantic validation'
                        score=metrics(raw,tok,{156892},156895);events=[]
                        if phase=='validation20' and not readable(score['text']):
                            write(root/'unreadable_case.json',dict(id=sample['id'],condition=label,raw_ids=raw,text=score['text'],nfe=state.nfe))
                            raise RuntimeError('blocked_by_readability_gate: validation output unreadable; formal experiment prohibited')
                        for step in state.rows:
                            pre=metrics(step['before'],tok,{156892},156895);post=metrics(step['after'],tok,{156892},156895)
                            a1,p1=spans(pre['ids'],156895);a2,p2=spans(post['ids'],156895)
                            event=dict(step=step['step'],forward=step['forward'],block=step['block'],edits=step['edits'],before={k:pre[k] for k in ['R1','R2','R3']},after={k:post[k] for k in ['R1','R2','R3']},suspect_R1_positions=sorted(a1),suspect_R2_positions=sorted({i for z in p1 for i in range(z['start'],z['end'])}),suspect_R3_positions=pre['R3_positions'],corrected_R1_positions=sorted(a1-a2),new_R1_positions=sorted(a2-a1))
                            edit_only=list(step['before'])
                            for e in step['edits']:
                                if 0<=e['position']<len(edit_only):edit_only[e['position']]=e['new']
                            em=metrics(edit_only,tok,{156892},156895)
                            truncated=any(e['new']==156892 for e in step['edits']) or em['effective_length']<pre['effective_length']
                            event['editing_only_flags']={k:em[k] for k in ['R1','R2','R3']};event['eos_truncation']=truncated
                            event['editing_only_note']='Offline replay of logged T2T edits on pre-forward IDs; excludes simultaneous mask filling. Not a model counterfactual.'
                            events.append(event)
                        row=dict(id=sample['id'],task=sample['task'],condition=label,generation=cond,prompt=sample['prompt'],prompt_ids=prompt,raw_ids=raw,native_return_ids=state.native_ids,metrics=score,quality=quality(score['text'],sample),nfe=state.nfe,reference_nfe=ns.nfe,reference_seconds=t0,traced_seconds=t1,ids_equal=True,trace=state.rows,events=events)
                        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
                        print(phase,label,sample['id'],state.nfe,flush=True)
                assert len([l for l in dst.read_text().splitlines() if l.strip()])==len(samples)
                subprocess.call([sys.executable,str(Path(__file__).with_name('report.py')),'p3'])
            write(root/(phase+'.passed.json'),dict(samples=len(samples),conditions=len(conditions),id_equivalence='all paired generations',budget_control='exact-NFE pairs reported descriptively; native extra-budget causal control unsupported'))
    except Exception as e:
        write(root/'blocked.json',dict(error=repr(e),time=time.time()));raise
    finally:
        handle.remove()
        subprocess.call([sys.executable,str(Path(__file__).with_name('report.py')),'p3'])

if __name__=='__main__':main()
