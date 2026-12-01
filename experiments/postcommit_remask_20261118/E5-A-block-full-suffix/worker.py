"""Observe native B32, dLLM-Cache, and prefix KV on the frozen COCO panel."""
import copy
import gzip
import inspect
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import __version__ as transformers_version
from llava.model.builder import load_pretrained_model
from llava.conversation import conv_templates
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.mm_utils import process_images, tokenizer_image_token
from llava.hooks import cache_hook_LLaDA_V as feature_cache

from attention import MASK, probability_rows
from experiments.p2p3.common import NativeTrace, seed, sha, write
from prefix_sampler import PrefixSampler

WORK = Path(__file__).resolve().parent
RUNTIME = Path('/root/likeda/runtime_20261108')
VIEW = RUNTIME / 'lladav_runview/paper_model'
LAYERS = (0, 8, 16, 24, 31)
METHODS = ('prefix_kv_full_suffix_b32', 'dual_kv_full_suffix_b32')
BLOCK = 32
LENGTH = 128
STEPS = 32
EOS = 126348


def image_inputs(model, tokenizer, processor, state):
    path = RUNTIME / 'lladav_runtime_source/images100' / state['image']
    assert sha(path) == state['image_sha256']
    with Image.open(path) as source:
        image = source.convert('RGB')
    chat = copy.deepcopy(conv_templates[state['conv_template']])
    chat.tokenizer = tokenizer
    chat.append_message(chat.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + state['prompt'])
    chat.append_message(chat.roles[1], None)
    text = chat.get_prompt()
    tokens = tokenizer_image_token(text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
    start, = torch.where(tokens == IMAGE_TOKEN_INDEX)[0].tolist()
    if 'source_vision' in state:
        assert text == state['source_vision']['prompt'] and tokens.tolist() == state['source_vision']['input_ids']
    device = next(model.parameters()).device
    images = [x.to(device=device, dtype=torch.float16) for x in process_images([image], processor, model.config)]
    embeds = model.prepare_inputs_labels_for_multimodal(
        tokens.unsqueeze(0).to(device), None, None, None, None, images, ['image'], image_sizes=[image.size])[4]
    assert embeds.shape[1] == state['expanded_prompt_tokens']
    return embeds, (start, start + embeds.shape[1] - tokens.numel() + 1)


def sampler_state():
    f = sys._getframe(1)
    while f is not None:
        if f.f_code.co_name == 'generate_with_embeds' and 'num_block' in f.f_locals:
            return f.f_locals
        f = f.f_back
    raise RuntimeError('Native sampler frame is missing')


@contextmanager
def prefix_window(model, prefix):
    """Reuse the tested prefix attention while preserving the native S32 commits."""
    original = model.model.forward

    def forward(*args, **kwargs):
        state = sampler_state()
        embeds = kwargs.pop('inputs_embeds')
        end = (state['block_end'] if getattr(prefix, 'dual', False) and state['i'] > 0
               else embeds.shape[1])
        start = state['block_start']
        if prefix.prefix_length != start or state['i'] == 0:
            prefix.kv.clear()
        prefix.prefix_length = start
        prefix.build = state['i'] == 0
        prefix.offset = 0 if prefix.build else start
        prefix.events.append({})
        out = original(*args, **kwargs, inputs_embeds=embeds[:, prefix.offset:end],
                       position_ids=torch.arange(prefix.offset,end,device=embeds.device)[None], use_cache=False)
        h = out.last_hidden_state
        # The native sampler addresses absolute positions. Rows outside this
        # window cannot influence any selected commit during the current block.
        out.last_hidden_state = torch.nn.functional.pad(h,(0,0,prefix.offset,embeds.shape[1]-end))
        return out

    try:
        with prefix.installed():
            model.model.forward = forward
            yield
    finally:
        model.model.forward = original


class Capture:
    def __init__(self, model, image_span, g0, prefix):
        self.model = model
        self.image_span = image_span
        self.g0 = g0
        self.prefix = prefix
        self.trace = NativeTrace('p2')
        self.rows = []
        self.geometry = []
        self.layer = None
        self.block = None
        self.step = None
        self.ids = None
        self.cache_code = feature_cache.llada_attention_hook_for_cache.__code__
        lines, start = inspect.getsourcelines(feature_cache.llada_attention_hook_for_cache)
        self.cache_line, = (start+i for i,line in enumerate(lines)
                            if line.strip() == 'att_output_heads = torch.matmul(attn_weights, v_repeated)')

    def mark_model(self, module, args, kwargs):
        self.trace.forward()
        state = sampler_state()
        self.block, self.step = state['num_block'], state['i']
        if self.step in (0, 3, 7):
            self.ids = state['x'][0,self.g0:self.g0+LENGTH].tolist()

    def handle_trace(self, frame, event, arg):
        if frame.f_code is self.cache_code:
            if self.layer not in LAYERS or self.step not in (0, 3, 7):
                return None
            if event == 'line' and frame.f_lineno == self.cache_line:
                d = frame.f_locals
                weights = d['attn_weights']
                q_index = d['q_index']
                assert q_index is not None
                bias = d['attention_bias']
                assert bias is None or (float(bias.min()) == float(bias.max()) == 0)
                mapping = q_index.flatten().tolist()
                assert len(mapping) == weights.shape[-2]
                picks, absolute = self.query_indices(mapping)
                if picks:
                    probs = weights[0].index_select(1, torch.tensor(picks,device=weights.device)).float().cpu()
                    self.record(probs, torch.ones_like(probs,dtype=torch.bool), absolute,
                                len(mapping), weights.shape[-1], str(weights.dtype), 'cache_pre_value')
                else:
                    self.record_missing(len(mapping),weights.shape[-1])
                return None
            return self.handle_trace
        return self.trace.dispatch(frame,event,arg)

    def query_indices(self, mapping):
        index = {pos:i for i,pos in enumerate(mapping)}
        assert len(index) == len(mapping)
        requested = [self.g0 + self.block*BLOCK + p for p in (8,24)]
        available = [pos for pos in requested if pos in index]
        return [index[pos] for pos in available], available

    def record_missing(self, nq, nk):
        self.geometry.append(dict(forward=self.trace.nfe,block=self.block,step=self.step,layer=self.layer,
                                  query_count=nq,key_count=nk,sampled_queries=0))

    def record(self, probs, allowed, queries, nq, nk, dtype, source):
        self.geometry.append(dict(forward=self.trace.nfe,block=self.block,step=self.step,layer=self.layer,
                                  query_count=nq,key_count=nk,sampled_queries=len(queries)))
        assert probs.shape == allowed.shape == (32,len(queries),nk)
        assert (probs.sum(-1)-1).abs().max() < .002
        lo = self.g0+self.block*BLOCK
        hi = lo+BLOCK
        begin_img,end_img = self.image_span
        idx = torch.arange(nk)
        # Every K index is absolute in the pinned implementations.
        assert self.g0 < nk <= self.g0+LENGTH
        padded = torch.zeros(nk,dtype=torch.bool)
        padded[self.g0:] = torch.tensor(self.ids[:nk-self.g0]).eq(MASK)
        for j,q in enumerate(queries):
            regions = dict(image=(idx>=begin_img)&(idx<end_img),
                prompt_text=(idx<self.g0)&((idx<begin_img)|(idx>=end_img)),
                previous_blocks=(idx>=self.g0)&(idx<lo), current_mask=(idx>=lo)&(idx<hi)&padded&(idx!=q),
                current_committed=(idx>=lo)&(idx<hi)&~padded&(idx!=q),
                future_blocks=idx>=hi, self_key=idx==q)
            norm = allowed[:,j].sum(-1)
            values = {}
            for name,region in regions.items():
                shown = allowed[:,j] & region
                values[name] = (shown.sum(-1).tolist(), (probs[:,j]*shown).sum(-1).tolist())
            for head in range(32):
                row=dict(forward=self.trace.nfe,block=self.block,step=self.step,layer=self.layer,head=head,
                         query=q-self.g0,query_masked=self.ids[q-self.g0]==MASK,query_count=nq,key_count=nk,
                         visible_keys=int(norm[head]),weight_dtype=dtype,weight_source=source)
                for name,(counts,masses) in values.items():
                    n=counts[head]
                    row[f'{name}_keys']=n
                    row[f'{name}_mass']=masses[head]
                    row[f'{name}_enrichment']=masses[head]*int(norm[head])/n if n else None
                self.rows.append(row)

    @contextmanager
    def installed(self):
        orig = torch.nn.functional.scaled_dot_product_attention

        def sdpa(q,k,v,*args,**kwargs):
            out=orig(q,k,v,*args,**kwargs)
            if self.layer in LAYERS and self.step in (0,3,7):
                bias=kwargs.get('attn_mask',args[0] if args else None)
                assert not kwargs.get('is_causal',args[2] if len(args)>2 else False)
                offset=self.prefix.offset if self.prefix else 0
                nq,nk=q.shape[-2],k.shape[-2]
                if self.prefix and getattr(self.prefix, 'dual', False) and not self.prefix.build:
                    assert nq==BLOCK and nk==self.g0+LENGTH
                else:
                    assert nq+offset==nk
                picks,positions=self.query_indices(range(offset,offset+nq))
                if picks:
                    probs,allowed=probability_rows(torch,q,k,bias,picks,kwargs.get('scale'),kwargs.get('enable_gqa',False))
                    self.record(probs,allowed,positions,nq,nk,str(q.dtype),'sdpa_reconstructed_fp32')
                else:
                    self.record_missing(nq,nk)
            return out

        assert sys.gettrace() is None
        with ExitStack() as stack:
            for i,layer in enumerate(self.model.model.layers):
                def select_layer(module,args,i=i):
                    self.layer=i
                stack.callback(layer.register_forward_pre_hook(select_layer).remove)
            stack.callback(self.model.model.register_forward_pre_hook(self.mark_model,with_kwargs=True).remove)
            torch.nn.functional.scaled_dot_product_attention=sdpa
            stack.callback(setattr,torch.nn.functional,'scaled_dot_product_attention',orig)
            sys.settrace(self.handle_trace)
            stack.callback(sys.settrace,None)
            yield


def generate(model, embeds, prefix, capture):
    trace = capture.trace if capture else NativeTrace('p2')
    with ExitStack() as stack:
        if prefix:
            stack.enter_context(prefix_window(model,prefix))
        if capture:
            stack.enter_context(capture.installed())
        else:
            stack.callback(model.model.register_forward_pre_hook(trace.forward).remove)
            stack.enter_context(trace)
        output=model.generate_with_embeds(embeds,steps=STEPS,gen_length=LENGTH,block_length=BLOCK,temperature=0.)
    ids=output[0].tolist()
    assert trace.nfe==len(trace.rows)==STEPS
    assert len(ids)==LENGTH and MASK not in ids and ids==trace.rows[-1]['after']
    prev=[MASK]*LENGTH
    for i,row in enumerate(trace.rows):
        assert row['before']==prev and row['forward']==i+1 and row['block']==i//8
        assert len(row['positions'])==4 and all(row['block']*BLOCK<=p<(row['block']+1)*BLOCK for p in row['positions'])
        prev=prev.copy()
        for p,v in zip(row['positions'],row['proposed'],strict=True):
            assert prev[p]==MASK
            prev[p]=v
        assert row['after']==prev
    return ids,trace


@torch.inference_mode()
def main():
    plan=json.loads((WORK/'input.json').read_text())
    assert sha(WORK/'input.json')==json.loads((WORK/'sealed.json').read_text())['input_sha256']
    assert (torch.__version__,transformers_version,torch.version.cuda)==('2.4.1+cu121','4.39.3','12.1')
    assert torch.cuda.device_count()==1
    torch.manual_seed(0)
    tokenizer,model,processor,_=load_pretrained_model(str(VIEW),None,'llava_llada',device_map='cuda:0',attn_implementation='sdpa')
    model.eval()
    assert sha(Path(inspect.getfile(inspect.unwrap(model.generate_with_embeds))))==plan['source_lock']['live_original_sampler_sha256']
    cases={name:image_inputs(model,tokenizer,processor,value) for name,value in plan['states'].items()}
    os.environ['LLADA_CONF_GEN_ONLY']='1'
    out=WORK/'run'
    out.mkdir(exist_ok=True)
    results={}
    method=json.loads((WORK/'method.json').read_text())['method']
    assert method in METHODS
    for method in (method,):
        prefix=PrefixSampler(model,cache=True,block=BLOCK,length=LENGTH,visibility='full_suffix')
        if method=='dual_kv_full_suffix_b32':
            from dual_cache import DualCache
            prefix=DualCache(model,cache=True,block=BLOCK,length=LENGTH,visibility='full_suffix')
        folder=out/method
        folder.mkdir(exist_ok=True)
        results[method]={}
        for n,(case,(embeds,vision)) in enumerate(cases.items()):
            if n==0:
                seed(0)
                ref,ref_trace=generate(model,embeds,prefix,None)
            seed(0)
            cap=Capture(model,vision,embeds.shape[1],prefix)
            ids,trace=generate(model,embeds,prefix,cap)
            assert cap.rows and len(cap.geometry)==4*3*len(LAYERS)
            if n==0:
                assert ids==ref and trace.rows==ref_trace.rows, (method,'observer mismatch')
                write(folder/'gate.json',dict(case=case,pass_ids_nfe_trace=True,validation_forwards=ref_trace.nfe))
            first_eos=ids.index(EOS) if EOS in ids else None
            result=dict(method=method,case=case,ids=ids,nfe=trace.nfe,first_eos=first_eos,
                        trace=trace.rows,geometry=cap.geometry,attention_rows=len(cap.rows))
            path=folder/(case+'.json.gz')
            assert not path.exists()
            temp=path.with_suffix('.tmp')
            with gzip.open(temp,'wt',compresslevel=3) as stream:
                json.dump(dict(result,attention=cap.rows),stream,allow_nan=False)
            temp.rename(path)
            results[method][case]=len(cap.rows)
            print(method,case,'saved',len(cap.rows),flush=True)
    write(out/'complete.json',dict(methods=results,config=dict(L=128,B=32,S=32,query_offsets=[8,24],
                snapshots_in_each_block=[1,4,8],layers=LAYERS,forced_full_budget=True,visibility='full_suffix'),
                gpu=os.environ['CUDA_VISIBLE_DEVICES'],validation_forwards=STEPS,
                formal_forwards=len(cases)*STEPS,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    main()
