"""Audit the complete archived trajectories and freeze online-observable trigger states."""
from collections import defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
E2B=BASE/'e2b'
sys.path.insert(0,str(BASE))
from e1 import WORD, SENTENCE, TERMINAL, MASK, EOS, FUNCTION, TOKENIZER
from tokenizers import Tokenizer

PANEL='08cac1c57107def8df1fb6a534e9b2517b92251949a9138df75d4064e6ff2ec2'
STEPS=32
SEED=0
SENTENCE_DELIMITER=re.compile(r'[.!?。！？\n\r]')
REFERENCE_KEYS=('case_id','raw_ids','effective_ids','original_text','image','image_id','image_path','image_sha256',
                'eos_position','expanded_prompt_tokens','prompt','conv_template','source_vision','target','legal','events','token_mapping')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def csv_write(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def native_steps(state):
    source=ROOT/state['source_trace_path']
    raw=source.read_bytes()
    assert sha(raw)==state['trace_sha256']
    archive=json.loads(raw)
    assert archive['method']=='Vanilla' and archive['ids_equal']
    assert archive['steps']==archive['nfe']==archive['nfe_reference']==STEPS
    expected=[MASK]*128
    ordered={}
    for number,row in enumerate(archive['trace'],1):
        assert row['forward']==number and row['step']==number-1 and row['block']==0
        assert row['g0']==state['expanded_prompt_tokens']
        assert row['before']==expected
        assert row['positions']==sorted(set(row['positions'])) and len(row['positions'])==4
        assert len(row['proposed'])==len(row['confidence'])==len(row['score'])==4
        for i,value,prob,score in zip(row['positions'],row['proposed'],row['confidence'],row['score'],strict=True):
            assert expected[i]==MASK and value!=MASK and i not in ordered and 0<=prob<=1 and score==prob
            expected[i]=value
            ordered[i]=(number,prob)
        assert expected==row['after']
    assert len(ordered)==128 and expected==state['raw_ids']
    assert archive['metrics']['ids']==state['effective_ids']
    assert archive['metrics']['text']==state['original_text']
    assert expected.index(EOS)==state['eos_position']==127
    return archive['trace'],ordered


def committed_runs(ids,special):
    """Only currently observable positions enter these runs."""
    end=ids.index(EOS) if EOS in ids else len(ids)
    start=None
    for i in range(end+1):
        if i<end and ids[i] not in special:
            if start is None:start=i
        elif start is not None:
            yield start,i, i==end
            start=None


def occurrences(tk,ids,special):
    """Detect complete words and sentences using only the supplied x_t."""
    phrases=defaultdict(list)
    sentences=defaultdict(list)
    rejected=0
    for lo,hi,right_terminal in committed_runs(ids,special):
        part=ids[lo:hi]
        text=tk.decode(part,skip_special_tokens=False)
        enc=tk.encode(text,add_special_tokens=False)
        if enc.ids!=part or '\ufffd' in text:
            rejected+=1
            continue
        def at(start,end):
            return [lo+i for i,(a,b) in enumerate(enc.offsets) if b>a and a<end and b>start]
        def item(word,start,end):
            return dict(word=word,positions=at(start,end))
        groups=[]
        group=[]
        previous=None
        for m in re.finditer(WORD,text):
            a,b=m.span()
            # Require an observed delimiter at a MASK boundary.
            left=(a>0 and text[a-1] not in "'’-") or (a==0 and lo==0)
            right=(b<len(text) and text[b] not in "'’-") or (b==len(text) and right_terminal)
            if not (left and right):
                if group:groups.append(group)
                group=[]
                previous=None
                continue
            if previous is not None and any(not c.isspace() or c in '\r\n' for c in text[previous:a]):
                groups.append(group)
                group=[]
            group.append(item(m.group().casefold(),a,b))
            previous=b
        if group:groups.append(group)
        for group in groups:
            for start in range(len(group)-3):
                for end in range(start+4,len(group)+1):
                    members=group[start:end]
                    key=tuple(w['word'] for w in members)
                    coords=sorted({p for w in members for p in w['positions']})
                    phrases[key].append(dict(position_span=[coords[0],coords[-1]+1],positions=coords,words=members))
        for m in SENTENCE.finditer(text):
            sentence=text[m.start():m.end()]
            # Its start must be anchored by a real sentence delimiter or position 0.
            known_start=bool(m.start() and SENTENCE_DELIMITER.match(text[m.start()-1])) or (lo==0 and m.start()==0)
            terminal=TERMINAL.match(text,m.end())
            if not known_start or not terminal or (len(terminal.group())>=3 and set(terminal.group())=={'.'}):
                continue
            parsed=list(re.finditer(WORD,sentence))
            signature=tuple(w.group().casefold() for w in parsed)
            if len(signature)<4:
                continue
            a=m.start()+len(sentence)-len(sentence.lstrip())
            coords=at(a,terminal.end())
            members=[item(w.group().casefold(),m.start()+w.start(),m.start()+w.end()) for w in parsed]
            sentences[signature].append(dict(position_span=[coords[0],coords[-1]+1],positions=coords,words=members))
    return phrases,sentences,rejected


def attribute_target(occurrence_map, first, second):
    # Future anchors are used only to name the observed event after detection.
    output=[]
    for signature,seen in occurrence_map.items():
        left=[r for r in seen if set(r['positions'])<=first]
        right=[r for r in seen if set(r['positions'])<=second]
        for a in left:
            for b in right:
                output.append(dict(signature=list(signature),first=a,second=b))
    return sorted(output,key=lambda r:(-len(r['signature']),r['second']['positions'],r['first']['positions']))


def choose(matched,legal):
    # First two stable content-word token positions, then left-to-right fallback.
    block=matched['second']
    priority=[p for w in block['words'] if w['word'] not in FUNCTION for p in w['positions'] if p in legal]
    priority.extend(p for p in block['positions'] if p in legal)
    order=list(dict.fromkeys(priority))
    return {str(k):sorted(order[:k]) for k in (1,2) if len(order)>=k}


def main():
    assert sha((BASE/'e1_cases.jsonl').read_bytes())==PANEL
    manifest=read(E2B/'e2b_manifest.json')
    assert manifest['frozen_gate0']['candidate_sha256']==sha((E2B/'input.json').read_bytes())
    assert manifest['frozen_gate0']['panel_sha256']==PANEL
    assert manifest['complete']['new_singles']==21
    sources={name:sha((BASE/name).read_bytes()) for name in (
        'e1_audit.json','e1_cases.jsonl','p5v_audit.json','sources/p5v/analysis.json',
        'e2a/e2a_manifest.json','e2b/e2b_manifest.json','e2b/e2b_trajectories.jsonl')}
    inputs=read(E2B/'input.json')
    tk=Tokenizer.from_file(str(TOKENIZER))
    special={i for i,t in tk.get_added_tokens_decoder().items() if t.special}|{MASK,EOS,126081,126080,126346,126347}
    summaries={}
    events=[]
    timeline=[]
    tokens=[]
    candidates=[]
    replay_states={}
    for ident,state in inputs['states'].items():
        trace,commits=native_steps(state)
        target=state['target']
        first=set(target['first_token_overlaps'])
        second=set(target['later_token_overlaps'])
        legal=set(state['legal'])
        steps=[]
        for row in trace:
            step=row['forward']
            after=row['after']
            ph,sen,rejected=occurrences(tk,after,special)
            partial=attribute_target(ph,first,second)
            complete=[e for e in attribute_target(sen,first,second) if e['signature']==target['words']]
            report=dict(case_id=ident,step_index=step,committed_count=sum(t!=MASK for t in after),
                mask_count=after.count(MASK),first_copy_committed_count=sum(after[i]!=MASK for i in first),
                second_copy_committed_count=sum(after[i]!=MASK for i in second),
                second_copy_committed_ratio=sum(after[i]!=MASK for i in second)/len(second),
                newly_committed_positions=row['positions'],remaining_native_steps=STEPS-step,
                observable_repeat_type='B_sentence' if complete else 'A_partial' if partial else 'none',
                observable_repeat_span=(complete or partial or [None])[0],
                BPE_runs_excluded_for_failed_roundtrip=rejected)
            timeline.append(report)
            steps.append(dict(report,partial=partial,complete=complete))
        a=next((x for x in steps if x['partial']),None)
        b=next((x for x in steps if x['complete']),None)
        by_final=steps[-1]
        assert b is not None and by_final['complete']
        persists=bool(a and a['partial'][0] in by_final['partial'])
        c=by_final.copy()
        for name,row in [('A_partial',a),('B_sentence',b),('C_final',c)]:
            match=(row['partial'][0] if name=='A_partial' else row['complete'][0]) if row else None
            events.append(dict(case_id=ident,event=name,observed=bool(row),
                step=row['step_index'] if row else None,remaining_forward=row['remaining_native_steps'] if row else None,
                last_forward=row['step_index']==STEPS if row else None,
                second_count=row['second_copy_committed_count'] if row else None,
                target_attribution='offline by token ranges; per-step trigger sees x_t only',
                observed_phrase=match['signature'] if match else None,
                first_positions=match['first']['positions'] if match else None,
                second_positions=match['second']['positions'] if match else None,
                persists_into_final_target=(persists if name=='A_partial' else True) if row else None))
        # T2 requires actual added commitments in the second copy and >=2 remaining calls.
        t2=next((x for x in steps if a and x['step_index']>a['step_index'] and
                 x['second_copy_committed_count']>a['second_copy_committed_count'] and
                 x['remaining_native_steps']>=2 and x['partial']),None)
        for label,row in [('T1',a),('T2',t2),('T3',c)]:
            if label=='T3':
                candidates.append(dict(case_id=ident,timing=label,step=STEPS,remaining_native_steps=0,
                    status='archived_E2B_only',reason='final_state_has_no_native_budget',positions_by_k={}))
            elif row is None or not row['remaining_native_steps']:
                candidates.append(dict(case_id=ident,timing=label,step=row['step_index'] if row else None,
                    remaining_native_steps=row['remaining_native_steps'] if row else None,status='unavailable',
                    reason='no_later_second_copy_growth_with_observable_repeat_and_budget' if label=='T2'
                           else 'no_observable_partial_with_remaining_budget',positions_by_k={}))
            else:
                matched=row['partial'][0]
                positions=choose(matched,legal)
                after=trace[row['step_index']-1]['after']
                assert all(after[p] not in special for ps in positions.values() for p in ps)
                candidates.append(dict(case_id=ident,timing=label,step=row['step_index'],
                    remaining_native_steps=row['remaining_native_steps'],status='eligible' if positions else 'unavailable',
                    reason='first_stable_partial' if label=='T1' else 'first_later_growth_and_two_remaining',
                    positions_by_k=positions,state_sha256=sha(json.dumps(after,separators=(',',':')).encode()),
                    trigger_signature=matched['signature'],current_second_copy_positions=matched['second']['positions']))
        position_rows=[]
        for p,(step,conf) in sorted(commits.items()):
            row=dict(case_id=ident,token_position=p,token_id=state['raw_ids'][p],
                native_forward=step,native_top1_confidence_at_commit=conf,
                copy='first' if p in first else 'second' if p in second else 'other')
            tokens.append(row)
            position_rows.append(row)
        summaries[ident]=dict(image_id=state['image_id'],steps=STEPS,archived_trace_sha256=state['trace_sha256'],
            starts_all_masks=True,exact_state_chain=True,exact_final_ids=True,native_rng_state_saved=False,
            deterministic_path='temperature=0, Vanilla low_confidence, no CFG/DAR/CTEV effect',
            original_commit_counts=[len(x['positions']) for x in trace],copy1_first=min(commits[i][0] for i in first),
            copy1_last=max(commits[i][0] for i in first),copy2_first=min(commits[i][0] for i in second),
            copy2_last=max(commits[i][0] for i in second),partial_step=a['step_index'] if a else None,
            sentence_step=b['step_index'],first_EOS_commit=commits[state['eos_position']][0],
            partial_persists_to_final=persists,explored_native_requests_replayed=0)
        replay_states[ident]=dict({key:state[key] for key in REFERENCE_KEYS},trace=trace,native_commit_rows=position_rows)
    csv_write(HERE/'e3_commit_timeline.csv',tokens)
    csv_write(HERE/'e3_native_steps.csv',timeline)
    csv_write(HERE/'e3_repeat_events.csv',events)
    csv_write(HERE/'e3_timing_candidates.csv',candidates)
    write(HERE/'e3_trajectory_audit.json',dict(passed=True,summary=summaries,source_sha256=sources,
        archive_complete=True,detector='observed runs only; tokenizer round-trip; closed word and sentence delimiters; min 4 words',
        target_attribution='frozen final spans used only to select from independently detected events',
        online_T2_selection='earliest later state with greater second-copy committed count, a current partial event, and >=2 remaining'))
    write(HERE/'input.json',dict(panel_sha256=PANEL,states=replay_states,candidates=candidates,
        model_revision=manifest['model_revision'],vision_revision=manifest['vision_revision'],seed=SEED,steps=STEPS))
    render(summaries,tokens,timeline,events,replay_states)
    print(json.dumps(summaries,ensure_ascii=False))
    for r in candidates:print(r)


def render(summaries,tokens,timeline,events,states):
    out=['<!doctype html><meta charset="utf-8"><title>E3 提交时间线</title>',
         '<style>body{font:16px system-ui;color:#122238;margin:30px auto;max-width:1080px;padding:0 16px} table{border-collapse:collapse} th,td{padding:5px 9px;border-bottom:1px solid #b8c6d4;text-align:left} .heat{display:grid;grid-template-columns:repeat(16,1fr);gap:4px;margin:14px 0}.cell{padding:5px;text-align:center;font-size:12px;border-radius:4px}.first{outline:2px solid #00577c}.second{outline:2px solid #893910} section{margin:30px 0} caption{text-align:left}</style>',
         '<h1>真实原生提交时间线</h1><p>方格上方为生成区 Token 位置，下方为首次提交的 Forward。蓝边为首副本，橙边为第二副本。填色越深代表越晚提交。</p>']
    for ident,s in summaries.items():
        state=states[ident]
        out.append(f'<section><h2>{ident}</h2><blockquote>{escape(state["target"]["later_text"])}</blockquote><div class="heat">')
        for row in [p for p in tokens if p['case_id']==ident]:
            f=row['native_forward']
            p=row['token_position']
            lum=95-f*1.65
            out.append(f'<div class="cell {row["copy"]}" style="background:hsl(205 55% {lum}%);color:{"white" if lum<50 else "black"}" title="Token ID {row["token_id"]}">{p}<br><b>{f}</b></div>')
        out.append('</div><table><tr><th>Forward</th><th>已提交 / MASK</th><th>首 / 第二副本已提交</th><th>本步新位置</th><th>当前可见</th></tr>')
        for row in [r for r in timeline if r['case_id']==ident]:
            text=row['observable_repeat_span']
            signature=' '.join(text['signature']) if text else ''
            out.append(f'<tr><td>{row["step_index"]}</td><td>{row["committed_count"]}/{row["mask_count"]}</td>'
                       f'<td>{row["first_copy_committed_count"]}/{row["second_copy_committed_count"]}</td>'
                       f'<td>{row["newly_committed_positions"]}</td><td>{escape(signature)}</td></tr>')
        out.append('</table></section>')
    (HERE/'e3_timeline.html').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    main()
