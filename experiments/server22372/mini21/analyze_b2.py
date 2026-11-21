"""Fixed24 paired computational analysis; semantic review remains separate."""
from pathlib import Path
import json,time,hashlib,collections
R=Path('/root/likeda');W=R/'dispatch_20261111_mini21';O=R/'study_20261108/dLLM-dVLM-Phenomena/outputs/p5l';start=time.time()
while not (O/'b2/complete.json').exists():
 if (W/'failed.json').exists():raise RuntimeError('Preserved B2 failure, no partial analysis completion')
 if time.time()-start>7200:raise TimeoutError('B2 not completed in bounded wait')
 time.sleep(5)
panel=json.loads((O/'b2_fixed_states.json').read_text());summary={};cases=[];sources=[]
for i,state in enumerate(panel['states']):
 p=O/'b2/attempt1'/f'{i:03d}.json';d=json.loads(p.read_text());sources.append(dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()));assert d['case']==state and d['total_executed_nfe']==21 and d['native_proposed_confidence_and_next_state_equal']
 by={x['arm']:x for x in d['results']};base=by['No Edit'];case=dict(index=i,id=state['id'],condition=state['condition'],forward=state['forward'],stratum=state['panel_stratum'],task=state['task'],prompt=state['prompt'],before=base['before']['text'],no_edit=base['after']['text'],arms=[])
 for arm,x in by.items():
  assert x['extra_nfe']==4 and len(x['trace'])==4 and x['state_restoration_passed'];s=summary.setdefault(arm,collections.Counter());s['states']+=1;s['supported']+=bool(x['supported']);s['unsupported_placeholder']+=not x['supported'];s['changed_final_IDs_vs_NoEdit']+=x['final_ids']!=base['final_ids'];s['EOS_truncation']+=x['EOS_truncation'];s['any_unfilled_mask']+=x['after']['masked_before_eos']>0
  valid=bool(x['supported'] and not x['EOS_truncation'] and not x['after']['masked_before_eos'] and not x['unresolved_remasked_positions']);basevalid=bool(not base['EOS_truncation'] and not base['after']['masked_before_eos']);s['valid_outcome_states']+=valid;s['actual_T2T_events']+=sum(len(t['edit_positions']) for t in x['trace'])
  if not x['supported']:assert x['final_ids']==base['final_ids'],'Unsupported arm must remain NoEdit placeholder'
  for k in ['R1','R2','R3']:
   before=base['after']['flags'][k];after=x['after']['flags'][k]
   s[k+'_all_positive']+=after
   if valid and basevalid:
    s[k+'_paired_valid']+=1;s[k+'_baseline_positive_denominator']+=before;s[k+'_baseline_negative_denominator']+=not before;s[k+'_repair_vs_NoEdit']+=before and not after;s[k+'_new_vs_NoEdit']+=not before and after
  case['arms'].append(dict(arm=arm,supported=x['supported'],valid_outcome=valid,changed_vs_NoEdit=x['final_ids']!=base['final_ids'],content_flags=x['after']['flags'],text=x['after']['text'],EOS_truncation=x['EOS_truncation'],masked_before_eos=x['after']['masked_before_eos'],quality_review='pending'))
 cases.append(case)
out=dict(n=24,executed_forward_total=504,support_and_outcomes={k:dict(v) for k,v in summary.items()},source_files=sources,quality_pending=True,overall_complete=False,pairing='Same fixed state and4Forward perarm, paired withNoEdit; unsupported forced arms excluded from valid repair denominators',scope='Current saved active windows only;24 correlated preselected diagnostic states, no trained/generalizable predictor claim')
(O/'b3_computational_analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));(O/'b3_quality_review_packet.json').write_text(json.dumps(dict(cases=cases,scope='Review prompt consistency/details/coherence within saved incomplete window; no full-output or code execution success claim'),ensure_ascii=False,indent=2));print(json.dumps(out['support_and_outcomes'],ensure_ascii=False))
