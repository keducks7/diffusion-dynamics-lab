"""Join immutable historical runs and replay actual writes for EXP18-A."""
import csv
import gzip
import json
from pathlib import Path
import re
import sys
from difflib import SequenceMatcher

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import BANNED,EOT,MASK,TOK,content_metrics

def jl(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return [json.loads(l) for l in f if l.strip()]

def panel():
    return {r['case']['image_id']:r for r in json.loads((H/'frozen_panel.json').read_text())['rows']}

def history():
    origins=panel()
    rows=[]
    for path,arm_map,source in [
        (R/'VEGR-v0/archived_baselines.jsonl',{'A_native':'A'},'VEGR-v0 archived native Remask'),
        (R/'VEGR-v0/evidence/results.jsonl',{'D_multiple_hard':'B'},'VEGR-v0 multi'),
        (R/'EXP17/evidence/reconstruction_results.jsonl',{'A':'A','E':'B'},'EXP17 tested'),
    ]:
        for r in jl(path):
            if r['image_id'] in origins and r['arm'] in arm_map:
                rows.append(dict(r,arm=arm_map[r['arm']],source=source))
    return rows

def projection(origins):
    return {r['image_id']:r for r in jl(R/'EXP13-A/native_projection.jsonl.gz') if r['image_id'] in origins}

def sentence_spans(text):
    return [(m.span(),m[0].strip()) for m in re.finditer(r'[^.!?\n\r]+(?:[.!?]+|(?=\r|\n|$))',text) if m[0].strip()]

def write_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def get_positions(enc,chars):
    b,e=chars
    return [i for i,(x,y) in enumerate(enc.offsets) if x<e and y>b]

def main():
    origins=panel()
    native=projection(origins)
    assert native.keys()==origins.keys()
    outputs=history()
    assert len(outputs)==14
    local=H/'evidence/local_results.jsonl'
    if local.exists():
        outputs+=jl(local)
    variants=[]
    for i,item in origins.items():
        c=item['case']
        r=native[i]
        assert r['sha']==c['trace_sha'] and r['text']==c['native_text']
        variants.append(dict(image_id=i,arm='Native',source='EXP13-A trace projection',text=r['text'],ids=r['ids']))
        for arm,k in [('E','fixed_text'),('F','variable_text')]:
            variants.append(dict(image_id=i,arm=arm,source='offline direct edit',text=item[k],target_text=item[k.replace('text','target')],nfe=0))
    full=[];step_rows=[];clauses=[];token_rows=[];candidates=[]
    for r in variants+outputs:
        arm,i=r['arm'],r['image_id']
        item=origins[i]
        c=item['case']
        text=r['text']; info=native[i]; s=c['positions']['D']
        ns=sentence_spans(info['text']); rs=sentence_spans(text)
        enc=TOK.encode(text,add_special_tokens=False)
        ids=r.get('ids') or enc.ids
        exact_encoding=enc.ids==ids
        frame0=c['frame']
        first={}
        if arm not in {'E','F','C'}:
            for f in info['frames']:
                if arm=='Native' or f['t']<frame0:
                    first.update({j:(f['t'],'NATIVE') for j,t in f['writes']})
        hard={int(j):t for j,t in (r.get('hard') or {}).items()}
        if arm in {'A','B'}:
            for j in c['remasked']['D']:
                first.pop(j,None)
        for j in hard:
            first[j]=(frame0-1,'EXPLICIT_ANCHOR')
        for n,z in enumerate(r.get('trace') or [],1):
            f=frame0+n-1
            for j,t in z['writes']:
                first[j]=(f,'NATURAL_AFTER_INTERVENTION')
            before=z.get('before')
            obs={v['position']:v['top1'] for v in z.get('observations',[])}
            if before is None or not obs:
                continue
            virtual=[obs.get(j,before[j]) for j in s]
            visible=TOK.decode([before[j] for j in s],skip_special_tokens=False)
            pred=TOK.decode(virtual,skip_special_tokens=False)
            after=dict(z['writes'])
            committed=[after.get(j,before[j]) for j in s]
            step_rows.append(dict(image_id=i,arm=arm,forward=f,block_start=z['block_start'],
                                  target_virtual=pred,target_before=visible,
                                  target_after=TOK.decode(committed,skip_special_tokens=False),
                                  target_writes=[[j,t] for j,t in z['writes'] if j in s],
                                  outside_writes=sum(j not in s for j,t in z['writes'])))
            if arm in {'A','B'} and not set(virtual)&(BANNED|{EOT}):
                candidates.append(dict(image_id=i,arm=arm,clock=f,block=z['block_start']//32,target_text=pred,
                                       source='BRANCH_TARGET_VIRTUAL',target_ids=virtual))
        if arm=='Native':
            for z in info['frames']:
                if z['t']<frame0:
                    continue
                if z['block']!=info['frames'][frame0-1]['block']:
                    break
                cand=[z['virtual'][j] for j in s]
                if not set(cand)&(BANNED|{EOT}):
                    candidates.append(dict(image_id=i,arm=arm,clock=z['t'],block=c['block_start']//32,
                                           target_text=TOK.decode(cand,skip_special_tokens=False),
                                           source='NATIVE_FULL_VIRTUAL_SLICE',target_ids=cand))
        new_clause_ids=set()
        for tag,_,_,j,k in SequenceMatcher(None,[x[1] for x in ns],[x[1] for x in rs],autojunk=False).get_opcodes():
            if tag!='equal':
                new_clause_ids.update(range(j,k))
        for k,(chars,t) in enumerate(rs):
            ps=get_positions(enc,chars) if exact_encoding else []
            timing=[first[j][0] for j in ps if j in first]
            t_end=max(timing) if ps and len(ps)==len(timing) else None
            inside=set(ps)&set(s) if arm!='F' else set()
            where='TARGET_OR_BOUNDARY' if inside else 'OUTSIDE'
            blocks=sorted({j//32 for j in ps})
            if arm=='F':
                b=c.get('lo',c.get('native_span_chars',[None])[0])
                where='TARGET_OR_BOUNDARY' if b is not None and b<=chars[0]<b+len(item['variable_target'])+2 else 'OUTSIDE_TEXT_ONLY'
            clauses.append(dict(image_id=i,arm=arm,clause_index=k,text=t,changed=k in new_clause_ids,
                                where=where,positions=ps if arm!='F' else None,blocks=blocks if arm!='F' else None,
                                first_write=min(timing) if timing else None,complete_forward=t_end,
                                completion_basis='ARCHIVED_WRITES_OR_EXPLICIT_ANCHOR' if t_end is not None else 'NOT_EVALUABLE'))
        if arm in {'A','B','C'}:
            for j in s:
                t=ids[j] if j<len(ids) else None
                token_rows.append(dict(image_id=i,arm=arm,position=j,content=TOK.decode([t],skip_special_tokens=False) if t is not None else '',
                                       id=t,forced=j in hard,write=first.get(j)))
        cm=content_metrics(text)
        count_diff=None
        if arm!='F':
            count_diff=sum(info['ids'][j:j+1]!=ids[j:j+1] for j in range(max(len(info['ids']),len(ids))) if j not in s)
        full.append(dict(image_id=i,arm=arm,source=r.get('source','EXP18 terminal-context'),
                         text=text,target_text=r.get('target_text',c['sentence']),ids=ids,
                         NFE=r.get('nfe'),historical_NFE=r.get('original_cost'),token_count=len(ids),
                         outside_changed_ids=count_diff,R1=cm['R1'],R2=cm['R2'],R3_historical_proxy=cm['R3'],
                         exact_native=text==info['text'],forced_count=len(hard),exact_encoding=exact_encoding,
                         peak_reserved_mib=r.get('peak_reserved_mib'),latency=r.get('continuation_s'),
                         prefill_s=r.get('prefill_s'),status=r.get('status','ARCHIVED_OR_OFFLINE')))
    # D is the same online operator as B under the specified protection rule.
    for r in full.copy():
        if r['arm']=='B':
            full.append(dict(r,arm='D',source='EXACT_ALIAS_OF_B_NO_EXTRA_FORWARD',NFE=0,
                             reference_NFE=r['NFE'],latency=None,prefill_s=None))
    for file,data in [(H/'EXP-A/clause_timeline.csv',clauses),(H/'EXP-A/target_writes.csv',token_rows),
                      (H/'EXP-A/step_timeline.csv',step_rows)]:
        write_csv(file,data)
    for filename,data in [(H/'EXP-B/full_outputs.jsonl',full),(H/'EXP-C/virtual_candidates.jsonl',candidates)]:
        filename.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data))

if __name__=='__main__':
    main()
