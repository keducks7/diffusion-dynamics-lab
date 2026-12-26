"""Keep the fixed enrollment, trajectory measures, and historical edit controls separate."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import sys

H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'EXP13-A'))
from build import TOK,content_metrics

A=H/'EXP-A-Span-Audit'
B=H/'EXP-B-Fact-Preserving-Remask'
C=H/'EXP-C-Semantic-Verification'
D=H/'EXP-D-Visual-Condition'

def jl(p):
    if not p or not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines()]

def read(p):
    return json.loads(p.read_text())

def write(p,rows):
    if not rows:
        return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def formal_r3(text):
    sentences=[]
    for r in re.findall(r'[^.!?\n\r]+[.!?](?![.!?])',text):
        w=tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*",r.casefold()))
        if len(w)>=4:
            sentences.append(w)
    return len(sentences)-len(set(sentences))

def clause_text(text):
    return [m.strip() for m in re.findall(r'[^.!?\n\r]+(?:[.!?]+|(?=\n|\r|$))',text) if any(c.isalnum() for c in m)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path)
    a=p.parse_args()
    plan=read(A/'frozen_panel.json')['rows']
    inventory=defaultdict(dict)
    for r in jl(R/'EXP4_EXP6_COCO100/atomic_mentions.jsonl'):
        k=r['context'].strip()
        atom=(r['visual_status'],r['fact'])
        facts=inventory[r['image_id']].setdefault(k,[])
        if atom not in facts:
            facts.append(atom)
    response={(r['key'],r['arm']):r for r in jl(a.runs) if r['record']=='continuation'}
    parity={r['key']:r for r in jl(a.runs) if r['record']=='parity'}
    reviews={}
    if (B/'quality_annotations.csv').exists():
        reviews={(r['key'],r['arm']):r for r in csv.DictReader((B/'quality_annotations.csv').open())}
    inventory_extra= B/'atom_overrides.json'
    if inventory_extra.exists():
        for i,d in read(inventory_extra).items():
            for sentence,values in d.items():
                inventory[int(i)][sentence]=[tuple(x.split(':',1)) for x in values]
    for row in plan:
        i=row['image_id']
        oracle=row['E_oracle_variable_merge']
        atoms=[(r['visual_status'],r['fact']) for r in row['atomic_mentions'] if r['novelty']!='repeat']
        inventory[i].setdefault(oracle,atoms)
        if row['key']=='139623:11' and row['F_grid_valid']:
            inventory[i].setdefault(row['F_grid_witness'],[('supported','station.position.center')])
    bounds=[];pairs=[];timeline=[];signals=[];missing=[];display=[];terminals=[];visual=[];native_metrics=[];cost_rows=[];recovery_rows=[]
    for row in plan:
        i=row['image_id'];k=row['key']
        text=row['native_text']
        slot=row['scope']
        lo,hi=row['char_range']
        selected=row.get('selected') or {}
        prefix=text[lo:hi][:len(text[lo:hi])-len(text[lo:hi].lstrip())]
        assert not (set(row['exclusive_redundant'])&(set(row['positive'])|set(row['protected_core'])))
        status=row['status']
        bounds.append(dict(key=k,image_id=i,clause=row['clause'],text=row['native_sentence'],scope=slot,blocks=row['span_blocks'],
                           protected=row['positive'],protected_facts=row['protected_proposition'],core=row['protected_core'],
                           negative=row['exclusive_redundant'],redundant_facts=row['redundant_proposition'],
                           shared=row['shared'],necessary=row['necessary_context'],fixed_grid=row['F_grid_valid'],
                           state_status=status,roundtrip=row['official_token_mapping'],frame=selected.get('frame'),
                           active_budget=selected.get('block_budget'),archive_remaining_nfe=selected.get('archive_remaining_nfe'),
                           body_budget=selected.get('remaining_nfe'),worst_case_A_deficit=selected.get('worst_case_A_deficit'),
                           pre_state_sha=digest(selected['before']) if selected else None,
                           A=selected.get('A'),B=selected.get('B'),C=selected.get('C'),G=selected.get('G'),
                           blockers=row.get('rejection_counts'),scope_review=row.get('scope_review')))
        if selected:
            for v in ('V0','V1','V2','V3','V4'):
                visual.append(dict(key=k,arm=v,status='NOT_RUN_NO_QUALITY_DISTINCT_SAME_SCOPE_POOL',forward=0))
        if k in parity:
            pr=parity[k]
            cost_rows.append(dict(key=k,arm='PARITY',nfe=pr['nfe'],seconds=pr['parity_s'],
                                  vision_text_prefill_seconds=pr['prefill_s']))
        texts='<h3>原生</h3><pre>'+escape(text[:lo])+'<mark>'+escape(text[lo:hi])+'</mark>'+escape(text[hi:])+'</pre>'
        if selected:
            texts+='<p>冻结 Forward '+str(selected['frame'])+'。各组撤销绝对坐标 '+escape(
                ' · '.join(f'{arm} {selected[arm]}' for arm in 'ABCG'))+'。</p>'
        old_atoms=[a for clause in clause_text(text) for a in inventory[i].get(clause,[])]
        old_correct={f for st,f in old_atoms if st=='supported'}
        old_unverified={f for st,f in old_atoms if st=='unverifiable'}
        old_errors={f for st,f in old_atoms if st=='contradicted'}
        old_counts=Counter(a for a in old_atoms if a[0] in {'supported','contradicted'})
        native_metrics.append(dict(key=k,image_id=i,**(content_metrics(text)|{'R3':formal_r3(text)}),
                                   independent_correct=len(old_correct),
                                   full_redundant=sum(v-1 for v in old_counts.values()),
                                   annotated_mentions=sum(old_counts.values())))
        for arm in 'ABCDEFG':
            measured=response.get((k,arm))
            metrics=reviews.get((k,arm),{})
            if arm=='E':
                local=row['E_oracle_variable_merge']
                measured=dict(text=text[:lo]+prefix+local+text[hi:],target_text=local,status='ORACLE_VARIABLE_DIRECT_EDIT',nfe=0)
            if arm=='F' and row['F_grid_valid'] and status!='ORACLE_SCOPE_UNCERTAIN':
                local=row['F_grid_witness']
                measured=dict(text=text[:lo]+prefix+local+text[hi:],target_text=local,status='ORACLE_FIXED_GRID_WITNESS',nfe=0)
            if not measured:
                if arm=='D':
                    st='NOT_RUN_NO_QUALITY_DISTINCT_SAME_SCOPE_POOL'
                elif arm=='F':
                    st='NOT_CERTIFIED_NATURAL_EQUAL_GRID'
                elif status!='ELIGIBLE':
                    st='NOT_RUN_'+status
                elif k in parity and not parity[k]['match']:
                    st='BLOCKED_NATIVE_PARITY'
                else:
                    st='PENDING_OR_NOT_RUN'
                pairs.append(dict(key=k,arm=arm,status=st))
                continue
            answer=measured['text']
            st=measured['status']
            if arm in 'EF' and not metrics:
                ok=status!='ORACLE_SCOPE_UNCERTAIN'
                metrics=dict(strict_local='YES' if ok else 'UNRESOLVED_SCOPE',protects='YES' if ok else 'NOT_REASSESSED',
                             target_removed='YES' if ok else 'UNRESOLVED_SCOPE',migration='NO_NEW_MIGRATION' if ok else 'UNVERIFIED',
                             note='人工 Oracle 参考，不代表自动编辑。沿用已知事实范围；原全文其他复述可继续存在。')
            valid=st!='BUDGET_INCOMPLETE'
            scope_text=measured['target_text']
            exact_target=scope_text.strip()==row['native_sentence'].strip()
            exact_full=answer==text
            if arm in 'ABCG' and not metrics and exact_target:
                metrics=dict(protects='YES',target_removed='NO',strict_local='NO',
                             migration='NO_NEW_MIGRATION' if exact_full else 'UNVERIFIED',
                             note='靶段恢复原生，原有正确事实和指定冗余均保留。')
            if arm in 'ABCG' and not valid:
                metrics={**metrics,'strict_local':'NO'}
            if arm in 'ABCG':
                cost_rows.append(dict(key=k,arm=arm,nfe=measured['nfe'],seconds=measured['latency_s'],
                                      peak_reserved_mib=measured['peak_reserved_mib'],status=st))
                for j in measured['revoked']:
                    first=next(x for x in measured['trace'][0]['signals'] if x['position']==j)
                    committed=next((q['forward'] for q in measured['trace'] if any(p==j for p,_ in q['writes'])),None)
                    recovery_rows.append(dict(key=k,arm=arm,position=j,old_id=first['old_id'],
                                              first_forward=measured['trace'][0]['forward'],
                                              first_p_old=first['old_p'],first_rank_old=first['old_rank'],
                                              commit_forward=committed,final_id=measured['raw_ids'][j],
                                              exact_recovery=measured['raw_ids'][j]==first['old_id']))
            present=clause_text(answer)
            missing_clauses=list(dict.fromkeys(x for x in present if x not in inventory[i]))
            fact_data=[atom for clause in present for atom in inventory[i].get(clause,[])]
            atoms=Counter(a for a in fact_data if a[0] in {'supported','contradicted'})
            count_redundant=sum(v-1 for v in atoms.values())
            facts={f for s,f in fact_data if s=='supported'}
            new_errors=sorted({f for s,f in fact_data if s=='contradicted'}-old_errors)
            new_unverified=sorted({f for s,f in fact_data if s=='unverifiable'}-old_unverified)
            fully_mapped=not missing_clauses and valid
            if valid:
                missing.extend(dict(image_id=i,key=k,arm=arm,clause=s) for s in missing_clauses)
            lexical=content_metrics(answer) if valid else {}
            nfe=measured.get('nfe')
            stop_block=(measured['trace'][-1]['block_start'] if measured.get('trace') else None)
            unfinished_block=(sum(measured['raw_ids'][j]==126336
                                  for j in range(stop_block,min(stop_block+32,measured['eot'])))
                              if stop_block is not None else None)
            pairs.append(dict(key=k,arm=arm,status=st,strict_local=metrics.get('strict_local'),
                              protects=metrics.get('protects'),target_removed=metrics.get('target_removed'),
                              merge_source='EXP20_HUMAN_EDIT' if arm=='E' else 'HUMAN_EQUAL_LENGTH_WITNESS' if arm=='F' else None,
                              global_repeat_migration=metrics.get('migration'),
                              exact_target_text=exact_target,exact_full_text=exact_full,
                              target_text=scope_text,body_masks=measured.get('body_masks'),span_complete=measured.get('span_complete'),
                              stop_block=stop_block,stop_block_masks=unfinished_block,
                              target_mask_count=sum(measured['raw_ids'][j]==126336 for j in slot) if arm in 'ABCG' else None,
                              independent_correct_retained=len(old_correct&facts) if fully_mapped else None,
                              independent_correct_native=len(old_correct),full_redundant=count_redundant if fully_mapped else None,
                              full_redundancy_rate=count_redundant/sum(atoms.values()) if fully_mapped and atoms else None,
                              native_full_redundant=sum(v-1 for v in old_counts.values()),
                              delta_full_redundant=count_redundant-sum(v-1 for v in old_counts.values()) if fully_mapped else None,
                              supported_lost=sorted(old_correct-facts) if fully_mapped else None,
                              supported_added=sorted(facts-old_correct) if fully_mapped else None,
                              new_errors=new_errors if fully_mapped else None,new_unverified=new_unverified if fully_mapped else None,
                              original_recovery=measured.get('original_recovery'),recovery_denominator=measured.get('recovery_denominator'),
                              nfe=nfe,total_equivalent_nfe=(selected['frame']-1+nfe) if arm in 'ABCG' and nfe is not None else None,
                              archived_same_suffix_nfe=selected.get('archive_remaining_nfe') if arm in 'ABCG' else None,
                              extra_vs_archive_suffix_nfe=nfe-selected['archive_remaining_nfe'] if arm in 'ABCG' and valid else None,
                              executed_writes=sum(len(q['writes']) for q in measured.get('trace',[])) if arm in 'ABCG' else None,
                              fallback_steps=sum(q['fallback'] for q in measured.get('trace',[])) if arm in 'ABCG' else None,
                              latency_s=measured.get('latency_s'),R1=lexical.get('R1'),R2=lexical.get('R2'),R3=formal_r3(answer) if valid else None,
                              target_prestate_retained=(len(slot)-len(measured['revoked'])-
                                  sum(selected['before'][j]==126336 for j in slot)) if arm in 'ABCG' else None,
                              protected_token_fraction=(sum(selected['before'][j]!=126336 and j not in measured['revoked']
                                  for j in slot) / len(slot)) if arm in 'ABCG' else None,
                              autonomous_target_token_fraction=(sum(measured['raw_ids'][j]!=126336 and
                                  (selected['before'][j]==126336 or j in measured['revoked']) for j in slot) /
                                  len(slot)) if arm in 'ABCG' else None,
                              forced_injections=0 if arm in 'ABCG' else None,
                              review_note=metrics.get('note'),unreviewed_clauses=len(missing_clauses)))
            terminals.append(dict(key=k,image_id=i,arm=arm,status=st,text=answer,target_text=scope_text))
            texts+=f'<h3>{arm} · {st}</h3><p>{escape(metrics.get("note") or "")}</p><pre>{escape(answer)}</pre>'
            if arm in 'ABCG':
                texts+=f'<p>靶段 <code>{escape(scope_text)}</code></p>'
            for q in measured.get('trace',[]):
                timeline.append(dict(key=k,arm=arm,forward=q['forward'],active_block=q['block_start']//32,
                                     writes=q['writes'],target_write=[x for x in q['writes'] if x[0] in slot],
                                     virtual=q['virtual_target'],fallback=q['fallback'],
                                     still_masked=sum(q['before'][j]==126336 for j in slot)))
                signals.extend(dict(key=k,arm=arm,forward=q['forward'],**x) for x in q['signals'])
        display.append(f'<section><h2>{k}</h2><img src="../EXP4_EXP6_COCO100/images/COCO_val2014_{i:012d}.jpg">'
                       f'<p>{escape(status)}</p><dl><dt>保留的事实</dt><dd>{escape(", ".join(row["protected_proposition"]))}</dd>'
                       f'<dt>指定冗余</dt><dd>{escape(", ".join(row["redundant_proposition"]))}</dd></dl>{texts}</section>')
    write(A/'span_qualification.csv',bounds)
    write(B/'paired_results.csv',pairs)
    write(B/'native_metrics.csv',native_metrics)
    write(B/'token_timeline.csv',timeline)
    write(B/'target_token_predictions.csv',signals)
    write(B/'revoked_token_recovery.csv',recovery_rows)
    write(B/'cost.csv',cost_rows)
    if missing:
        write(B/'review_new_clauses.csv',missing)
    else:
        (B/'review_new_clauses.csv').write_text('image_id,key,arm,clause\n')
    write(D/'visual_gate.csv',visual)
    (B/'full_outputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in terminals))
    (H/'quality_review.html').write_text("<meta charset='utf-8'><title>EXP22 图文审阅</title>"
                                        "<style>body{max-width:930px;margin:auto;font:16px system-ui}pre{white-space:pre-wrap}img{max-width:590px}section{border-bottom:1px solid #aaa}</style>"
                                        "<h1>EXP22 · 混合事实重建</h1>"+''.join(display))

if __name__=='__main__':
    main()
