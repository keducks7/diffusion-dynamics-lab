"""Online-only detector scoring. This module never opens outcome or annotation files."""
import json
from collections import Counter
from functools import lru_cache
from time import perf_counter

import numpy as np
import onnxruntime as ort
import spacy
from tokenizers import Tokenizer

from build import HERE, append, rows, sha, signature

def ticks():
    return perf_counter()

def chunks(data,n):
    for offset in range(0,len(data),n):
        yield data[offset:offset+n]

class Encoder:
    def __init__(self,key):
        path=HERE/'models'/key
        self.tokenizer=Tokenizer.from_file(str(path/'tokenizer.json'))
        pad=self.tokenizer.token_to_id('[PAD]')
        self.tokenizer.enable_padding(pad_id=pad,pad_token='[PAD]')
        self.tokenizer.enable_truncation(max_length=256)
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(path/'model_quantized.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        receipt=json.loads((path/'receipt.json').read_text())
        for source,digest in receipt['sha256'].items():
            assert sha(path/source.split('/')[-1])==digest
        self.names={x.name for x in self.model.get_inputs()}
        config=json.loads((path/'config.json').read_text())
        self.entail=config.get('label2id',{}).get('entailment')

    def infer(self,batch):
        tokens=self.tokenizer.encode_batch(batch)
        inputs={k:np.asarray([getattr(t,attr) for t in tokens],dtype=np.int64)
                for k,attr in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]
                if k in self.names}
        result=self.model.run(None,inputs)[0]
        if self.entail is None:
            mask=inputs['attention_mask'][...,None]
            matrix=(result*mask).sum(axis=1)/mask.sum(axis=1)
            return matrix/np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-8)
        exps=np.exp(result-result.max(axis=-1,keepdims=True))
        return (exps/exps.sum(axis=-1,keepdims=True))[:,self.entail]

@lru_cache(maxsize=16000)
def lexical_atoms(text):
    words=signature(text)
    return words, [{words[i:i+n] for i in range(len(words)-n+1)} for n in (1,2,3,4)]

def jaccard(a,b):
    return len(a&b)/max(1,len(a|b))

def lexical(a,b):
    wa,na=lexical_atoms(a)
    wb,nb=lexical_atoms(b)
    if wa==wb:return 1.0
    exact4=float(bool(na[3]&nb[3]))
    return .32*jaccard(na[0],nb[0])+.25*jaccard(na[1],nb[1])+.23*jaccard(na[2],nb[2])+.20*exact4

def atomic(doc):
    slots={k:set() for k in ('entity','attribute','action','relation','location')}
    def phrase(x):
        modifiers=[t.lemma_.lower() for t in x.children if t.dep_ in ('compound','nummod')]
        return ' '.join(modifiers+[x.lemma_.lower()])
    for token in doc:
        if token.pos_ in ('NOUN','PROPN') and token.dep_ not in ('compound',):
            ent=phrase(token)
            slots['entity'].add(ent)
            slots['attribute'].update((ent,c.lemma_.lower()) for c in token.children if c.dep_ in ('amod','nummod'))
        if token.pos_ not in ('VERB','AUX'):continue
        subj=[t for t in token.children if t.dep_ in ('nsubj','nsubjpass') and t.pos_!='PRON']
        for subject in subj:
            name=phrase(subject)
            neg=any(t.dep_=='neg' for t in token.children)
            pred=token.lemma_.lower()
            obj=tuple(phrase(t) for t in token.children if t.dep_ in ('dobj','attr','oprd','acomp'))
            if pred=='be':
                slots['attribute'].update((name,neg,x) for x in obj)
            else:
                slots['action'].add((name,pred,neg,obj))
            for prep in (t for t in token.children if t.dep_=='prep'):
                key='location' if prep.lemma_ in {'in','on','at','near','behind','under','beside','above','around','next'} else 'relation'
                slots[key].update((name,pred,prep.lemma_,phrase(o),neg) for o in prep.children if o.dep_=='pobj')
    return slots

def proposition_match(a,b):
    if not a['entity']&b['entity']:return 0.
    vals=[jaccard(a[k],b[k]) for k in a if k!='entity' and (a[k] or b[k])]
    if not vals:return 0.
    return .8*sum(vals)/len(vals)+.2*jaccard(a['entity'],b['entity'])

def best(scores,refs):
    return max(zip(scores,refs),key=lambda p:p[0])

def main():
    start=ticks()
    inputs=list(rows(HERE/'online_inputs.jsonl.gz'))
    assert not any({'label','final_output','native_commit_step','reviewed_gold_span'} & r.keys() for r in inputs)
    texts=list(dict.fromkeys(t for r in inputs for t in [r['candidate_span']]+[p['text'] for p in r['reference_pool']]))
    print(len(inputs),'online inputs',len(texts),'unique texts',flush=True)
    init=ticks()
    embedding=Encoder('embedding')
    nli=Encoder('nli')
    parser=spacy.load('en_core_web_sm',disable=['ner'])
    assert nli.entail is not None and embedding.entail is None
    cost=Counter(model_load=ticks()-init)
    embeddings={}
    t=ticks()
    for batch in chunks(texts,48):
        embeddings.update(zip(batch,embedding.infer(batch),strict=True))
    cost['embedding_encode_s']=ticks()-t
    t=ticks()
    facts={text:atomic(doc) for text,doc in zip(texts,parser.pipe(texts,batch_size=64),strict=True)}
    cost['atomic_parse_s']=ticks()-t
    pairs={}
    packed=[]
    for row in inputs:
        text=row['candidate_span']
        refs=row['reference_pool']
        t=ticks()
        m0=best([lexical(text,r['text']) for r in refs],refs)
        cost['lexical_s']+=ticks()-t
        t=ticks()
        distances=[float(np.clip(np.dot(embeddings[text],embeddings[r['text']]),0,1)) for r in refs]
        m1=best(distances,refs)
        shortlist=sorted(zip(distances,refs),key=lambda p:-p[0])[:2]
        cost['embedding_search_s']+=ticks()-t
        t=ticks()
        m3=best([proposition_match(facts[text],facts[r['text']]) for r in refs],refs)
        cost['atomic_match_s']+=ticks()-t
        for _,r in shortlist:
            pairs.setdefault((text,r['text']),None)
        packed.append((row,m0,m1,m3,shortlist))
    print('bidirectional unique NLI pairs',len(pairs),flush=True)
    t=ticks()
    for batch in chunks(list(pairs),20):
        directed=batch+[(b,a) for a,b in batch]
        probs=nli.infer(directed)
        for pair,p,q in zip(batch,probs[:len(batch)],probs[len(batch):],strict=True):
            pairs[pair]=(float(p),float(q))
    cost['nli_s']=ticks()-t
    with (HERE/'detector_scores.jsonl').open('w') as out:
        for row,m0,m1,m3,shortlist in packed:
            text=row['candidate_span']
            t=ticks()
            joint=[]
            for cosine,ref in shortlist:
                result=pairs[text,ref['text']]
                joint.append((min(result),cosine,ref,result))
            n,_,ref,prob=max(joint,key=lambda p:p[0])
            values=[(.25*lexical(text,r['text'])+.25*cosine+.25*b+.25*proposition_match(facts[text],facts[r['text']]),r)
                    for b,cosine,r,_ in joint]
            m4=best([v for v,_ in values],[r for _,r in values])
            cost['hybrid_s']+=ticks()-t
            bests={'M0':m0,'M1':m1,'M2':(n,ref),'M3':m3,'M4':m4}
            append(out,dict(candidate_id=row['candidate_id'],scores={k:v[0] for k,v in bests.items()},
                            matches={k:v[1] for k,v in bests.items()},nli_directional=prob,
                            atomic_candidate={k:sorted(map(str,v)) for k,v in facts[text].items()}))
    cost.update(total_s=ticks()-start,unique_texts=len(texts),unique_nli_pairs=len(pairs),candidates=len(inputs))
    (HERE/'detector_costs.json').write_text(json.dumps(cost,indent=2))

if __name__=='__main__':main()
