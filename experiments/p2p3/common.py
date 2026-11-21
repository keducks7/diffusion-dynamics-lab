"""Read-only generation observations and explicitly defined repetition signals."""
import ast,hashlib,inspect,json,linecache,math,os,re,sys,time
from collections import Counter
from pathlib import Path

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed(n=0):
    import random,numpy as np,torch
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def wait_gpu(index,wait=True):
    import subprocess
    while True:
        rows=subprocess.check_output(['nvidia-smi','-i',str(index),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        pids=[int(v) for v in rows.splitlines() if v.strip().isdigit()]
        if not pids:return
        if not wait:raise RuntimeError(f'GPU{index} occupied by {pids}')
        print(f'WAIT GPU{index}: existing processes {pids}',flush=True);time.sleep(30)

def trim(ids,eos,mask=None):
    ids=list(ids);stop=next((i for i,t in enumerate(ids) if t in eos),len(ids))
    return ids[:stop],dict(eos=stop<len(ids),eos_position=stop if stop<len(ids) else None,raw_length=len(ids),unresolved_masks=sum(t==mask for t in ids[:stop]))

def spans(ids,mask=None):
    """R1 exact adjacent token; R2 contiguous repeated phrases of length2..16."""
    a=set();phrases=[];n=len(ids)
    for i in range(1,n):
        if ids[i]==ids[i-1] and ids[i]!=mask:a.update([i-1,i])
    for k in range(2,min(16,n//2)+1):
        for i in range(n-2*k+1):
            v=ids[i:i+k]
            if mask in v or len(set(v))==1:continue
            if v==ids[i+k:i+2*k]:phrases.append(dict(start=i,end=i+2*k,period=k))
    return a,phrases

def metrics(ids,tok,eos=(),mask=None):
    ids,term=trim(ids,set(eos),mask);a,p=spans(ids,mask)
    text=tok.decode(ids,skip_special_tokens=True)
    # Never join unfinished masked spans into an invented sentence.
    prefix=ids[:ids.index(mask)] if mask in ids else ids
    sentence_text=tok.decode(prefix,skip_special_tokens=True)
    matches=list(re.finditer(r'[^.!?。！？\n]+(?:[.!?。！？]+|$)',sentence_text))
    sentences=[re.sub(r'\s+',' ',m.group().strip()).casefold() for m in matches if m.group().strip()]
    counts=Counter(sentences);s=[dict(sentence=k,count=v) for k,v in counts.items() if v>1]
    repeated_chars=[(m.start(),m.end()) for m in matches if re.sub(r'\s+',' ',m.group().strip()).casefold() in {z['sentence'] for z in s}]
    ends=[len(tok.decode(prefix[:i+1],skip_special_tokens=True)) for i in range(len(prefix))]
    sentence_positions=sorted({i for i,end in enumerate(ends) for lo,hi in repeated_chars if end>lo and (ends[i-1] if i else 0)<hi})
    valid=lambda seq:mask not in seq
    distinct={}
    for k in [1,2,4]:
        grams=[tuple(ids[i:i+k]) for i in range(len(ids)-k+1) if valid(ids[i:i+k])]
        distinct[str(k)]=len(set(grams))/len(grams) if grams else None
    adj=sum(ids[i]==ids[i-1] and ids[i]!=mask for i in range(1,len(ids)))
    return dict(text=text,ids=ids,effective_length=len(ids),R1=bool(a),R1_count=adj,R1_positions=sorted(a),R2=bool(p),R2_spans=p,R3=bool(s),R3_cases=s,R3_positions=sentence_positions,ARR=adj/max(1,len(ids)-1),distinct=distinct,termination=term)

def finite(v):
    x=float(v);return x if math.isfinite(x) else None

class NativeTrace:
    """Observes sampler frame locals; never modifies locals, tensors or RNG state."""
    def __init__(self,kind):self.kind=kind;self.rows=[];self.pending=None;self.nfe=0;self.refresh=[];self.projections=[];self.old=None
    def forward(self,*args,**kw):self.nfe+=1
    def __enter__(self):self.old=sys.gettrace();assert self.old is None,'Refuse nested trace';sys.settrace(self.dispatch);return self
    def __exit__(self,*exc):sys.settrace(self.old)
    def dispatch(self,frame,event,arg):
        name=frame.f_code.co_name
        if self.kind=='p2' and name!='generate_with_embeds':return None
        if self.kind.startswith('p3') and name!='generate':return None
        if event=='return' and self.kind=='p3off' and hasattr(frame.f_locals.get('x'),'detach'):
            self.final_native_ids=frame.f_locals['x'][0].detach().cpu().tolist()
        if event=='line':
            d=frame.f_locals;line=linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip()
            if self.kind=='p2':
                if self.pending is not None:
                    self.pending['after']=d['x'][0,self.pending['g0']:self.pending['g0']+d['gen_length']].detach().cpu().tolist();self.rows.append(self.pending);self.pending=None
                if line.startswith('x[transfer_index] ='):
                    g=int(d['inputs_embeds'].shape[1]);ix=d['transfer_index'][0,g:g+d['gen_length']].nonzero().flatten().tolist()
                    self.pending=dict(g0=g,step=len(self.rows),forward=self.nfe,block=int(d['num_block']),before=d['x'][0,g:g+d['gen_length']].detach().cpu().tolist(),positions=ix,proposed=[int(d['x0'][0,g+i]) for i in ix],confidence=[finite(d['x0_p'][0,g+i]) for i in ix],score=[finite(d['confidence'][0,g+i]) for i in ix])
            else:
                if self.pending is not None and line.startswith('if active_block_mask.sum() == 0'):
                    self.pending['after']=d['cur_x'][0,d['prompt_length']:min(d['current_window_end'],d['prompt_length']+d['gen_length'])].detach().cpu().tolist();self.rows.append(self.pending);self.pending=None
                if line.startswith('if final_transfer_index.any()'):
                    start=int(d['block_start_pos'])-int(d['prompt_length']);ix=d['editing_transfer_index'][0].nonzero().flatten().tolist();mi=d['mask_transfer_index'][0].nonzero().flatten().tolist()
                    self.pending=dict(step=len(self.rows),forward=self.nfe,block=int(d['num_block']),block_start=start,post_steps=int(d['post_steps']),before=d['cur_x'][0,d['prompt_length']:min(d['current_window_end'],d['prompt_length']+d['gen_length'])].detach().cpu().tolist(),positions=[start+i for i in mi],edits=[dict(position=start+i,old=int(d['old_block_tokens'][0,i]),new=int(d['x0'][0,i]),confidence=finite(d['x0_p'][0,i])) for i in ix],proposed=d['x0'][0].detach().cpu().tolist(),confidence=[finite(v) for v in d['x0_p'][0]],editable=d['editable_positions'][0].detach().cpu().tolist())
                    import torch
                    old_conf=torch.log_softmax(d['active_logits'][0],dim=-1).gather(-1,d['old_block_tokens'][0].unsqueeze(-1)).squeeze(-1).exp()
                    self.pending['old_token_confidence']=[finite(v) for v in old_conf]
        return self.dispatch

def temporal(metrics_final,rows,mask):
    committed={};first=None
    body_length=len(metrics_final['ids'])
    for step in rows:
        for pos in step.get('positions',[]):committed.setdefault(pos,step['forward'])
        # Unmasking can populate positions after EOS; those are not final output body.
        if first is None:
            a,p=spans(step['after'][:body_length],mask)
            if a or p:first=dict(forward=step['forward'],first_position=min(a|{x['start'] for x in p}))
    pairs=[dict(positions=[i-1,i],forwards=[committed.get(i-1),committed.get(i)],same_step=committed.get(i-1) is not None and committed.get(i-1)==committed.get(i)) for i in range(1,len(metrics_final['ids'])) if metrics_final['ids'][i]==metrics_final['ids'][i-1]]
    return dict(first_repeat=first,adjacent_commit_pairs=pairs)

def quality(text,sample):
    result=dict(note='Quality proxies only; no claims of benchmark pass rate or semantic quality')
    if sample.get('task')=='code':
        code=re.sub(r'^```(?:python)?\s*|\s*```$','',text.strip())
        try:ast.parse(code);result['python_ast_valid']=True
        except SyntaxError:result['python_ast_valid']=False
    if sample.get('task')=='summary':
        ref=sample.get('reference','');ref=ref if isinstance(ref,str) else str(ref)
        a=text.casefold().split();b=ref.casefold().split();prev=[0]*(len(b)+1)
        for x in a:
            cur=[0]
            for j,y in enumerate(b):cur.append(prev[j]+1 if x==y else max(prev[j+1],cur[-1]))
            prev=cur
        result['rougeL_f1_proxy']=2*prev[-1]/max(1,len(a)+len(b))
    return result
