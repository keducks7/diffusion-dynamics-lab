"""P5-L B1 content-level attribution and a frozen B2 state panel. CPU only."""
import argparse,collections,datetime,gzip,hashlib,json,sys
from pathlib import Path
from content_spans import detect,failure_category,MASK,EOS

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def choose_panel(candidates,n=24):
 quotas={'outside_editable_range':4,'inside_not_triggered':4,'edited_still_repeated':4,'editing_added':4,'normal_control':8}
 selected=[];seen=set()
 def key(r):return (r['condition'],r['id'],r['forward'])
 ordered=sorted(candidates,key=lambda r:(r['id'],r['condition'],r['forward']))
 for category,quota in quotas.items():
  pool=[r for r in ordered if category in r['selection_categories']]
  # Deterministic task rounds prevent the largest writing set consuming all slots.
  for j in range(quota):
   task=['writing','code','summary'][j%3];available=[r for r in pool if key(r) not in seen]
   options=[r for r in available if r['task']==task] or available
   if not options:break
   row=dict(options[0],panel_stratum=category);selected.append(row);seen.add(key(row))
 for row in ordered:
  if len(selected)>=n:break
  if key(row) not in seen:selected.append(dict(row,panel_stratum='deterministic_fill_for_sparse_strata'));seen.add(key(row))
 assert len(selected)==n,'Insufficient replayable states; do not weaken scope gates'
 return selected

def analyze(project):
 sys.path[:0]=[str(project/'experiments/p4')]
 from analyze_editing import content_metrics
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(project/'Models/LLaDA2.1-mini'),trust_remote_code=True,local_files_only=True)
 root=project/'outputs/p3/mini21_compat_diagnostic/formal164';out=project/'outputs/p5l';out.mkdir(parents=True,exist_ok=True)
 assert (project/'outputs/p4/c/complete.json').exists()
 expected=[json.loads(l)['id'] for l in (root.parent.parent/'samples164.jsonl').read_text().splitlines() if l.strip()]
 source=[];summaries={};candidates=[];first_cases=[];cycles=[];repeated_cases=[]
 events_path=out/'content_events.jsonl.gz';temp=out/'content_events.partial.jsonl.gz'
 with gzip.open(temp,'wt',encoding='utf8',compresslevel=1) as evidence:
  for file in sorted(root.glob('*.jsonl')):
   cond=file.stem;stats=collections.Counter();seen_ids=[];source_hash=sha(file)
   for line in file.open():
    if not line.strip():continue
    r=json.loads(line);sid=r['id'];seen_ids.append(sid);assert r['ids_equal'] and r['nfe']==r['reference_nfe'] and r['raw_ids']==r['native_return_ids']
    memo={}
    def view(ids):
     key=tuple(ids)
     if key not in memo:memo[key]=detect(list(ids),tok)
     return memo[key]
    final=view(r['raw_ids']);assert final['flags']=={k:content_metrics(r['metrics']['text'])[k] for k in ['R1','R2','R3']},(cond,sid,'P4 content definition mismatch')
    stats['samples']+=1;first={};states={};sample_candidates={};previous_event=None
    for index,tr in enumerate(r['trace']):
     before=view(tr['before']);after=view(tr['after']);edit_ids=list(tr['before'])
     for e in tr['edits']:
      if 0<=e['position']<len(edit_ids):edit_ids[e['position']]=e['new']
     edited=view(edit_ids);eos_truncated=edited['effective_end']<before['effective_end'];start=tr['block_start'];editable={start+i for i,v in enumerate(tr['editable']) if v and 0<=start+i<len(tr['before'])};changed={e['position'] for e in tr['edits']};counts=collections.Counter();details=[]
     stats['forward_events']+=1;stats['T2T_edits']+=len(tr['edits']);stats['EOS_truncation_events']+=eos_truncated;stats['unmapped_spans']+=before['unmapped_spans']+edited['unmapped_spans']
     for span in before['spans']:
      kind=span['kind'];stats[kind+'_positive_span_observations']+=1
      if not span['mapped']:counts['unmapped_excluded_from_scope']+=1;continue
      positions=set(span['positions']);persist=any(s['kind']==kind and positions&set(s['positions']) for s in edited['spans'] if s['mapped'])
      category='EOS_truncation_excluded' if eos_truncated else failure_category(span,editable,changed,persist)
      stats[category]+=1;counts[category]+=1
      partial=bool(positions&editable) and not positions<=editable;stats['partial_editable_overlap']+=partial
      confidence=[dict(position=p,old=tr['old_token_confidence'][p-start],proposed=tr['confidence'][p-start],proposed_id=tr['proposed'][p-start],editable=p in editable) for p in span['positions'] if 0<=p-start<len(tr['confidence'])]
      details.append(dict(**{k:v for k,v in span.items() if k!='text'},category=category,partial_editable_overlap=partial,confidence=confidence,target_region_still_repeats=persist,global_kind_still_repeats=edited['flags'][kind]))
     additions=[]
     if not eos_truncated:
      previous={(s['kind'],tuple(s['words']),tuple(s['positions'])) for s in before['spans'] if s['mapped']}
      for span in edited['spans']:
       if span['mapped'] and (span['kind'],tuple(span['words']),tuple(span['positions'])) not in previous and set(span['positions'])&changed:
        additions.append({k:v for k,v in span.items() if k!='text'});stats['editing_added_content_spans']+=1
     for kind in ['R1','R2','R3']:
      stats[kind+'_edit_only_repair_events']+=before['flags'][kind] and not edited['flags'][kind] and not eos_truncated
      stats[kind+'_edit_only_addition_events']+=not before['flags'][kind] and edited['flags'][kind] and not eos_truncated
      if kind not in first:
       spans=[s for s in after['spans'] if s['kind']==kind]
       if spans:
        s=spans[0];first[kind]=dict(condition=cond,id=sid,task=r['task'],kind=kind,first_forward=tr['forward'],block=tr['block'],post_steps=tr['post_steps'],positions=s['positions'],token_ids=s['token_ids'],words=s['words'],mapped=s['mapped'],first_observed_stage='after_native_commit',position_confidence=[dict(position=p,old_token_probability=tr['old_token_confidence'][p-start] if 0<=p-start<32 else None,proposal_probability=tr['confidence'][p-start] if 0<=p-start<32 else None,proposal_id=tr['proposed'][p-start] if 0<=p-start<32 else None) for p in s['positions']],T2T=tr['edits'],confidence_note='Same Forward probabilities; historical committed positions outside active block were not logged');first_cases.append(first[kind])
     state=tuple(tr['after']);prev=states.get(state);cycle=prev is not None and tr['forward']-prev==2
     if cycle:
      z=dict(condition=cond,id=sid,task=r['task'],forward=tr['forward'],previous_equal_forward=prev,lag=2,block=tr['block'],post_steps=tr['post_steps'],before_content=before['flags'],edit_only_content=edited['flags'],after_content=after['flags'],EOS_truncation=eos_truncated,edits=tr['edits']);cycles.append(z);stats['two_step_state_returns']+=1;stats['two_step_returns_with_content_repeat']+=any(after['flags'].values());stats['two_step_return_edit_only_repair']+=any(before['flags'][k] and not edited['flags'][k] for k in before['flags']) and not eos_truncated
     states[state]=tr['forward']
     if details or additions or cycle:
      record=dict(condition=cond,id=sid,task=r['task'],trace_index=index,forward=tr['forward'],block=tr['block'],block_start=start,post_steps=tr['post_steps'],source_sha256=source_hash,before_content=before['flags'],edit_only_content=edited['flags'],after_content=after['flags'],before_text=before['text'],edit_only_text=edited['text'],spans=details,added_spans=additions,T2T=tr['edits'],EOS_truncation=eos_truncated,two_step_return=cycle,interpretation='edit-only offline application of logged native edits, not model counterfactual; simultaneous mask filling excluded')
      evidence.write(json.dumps(record,ensure_ascii=False)+'\n')
     # B2 accepts exact saved current-window states, excluding truncated padding and EOS changes.
     exact_window=len(r['prompt_ids'])+len(tr['before'])==(tr['block']+1)*32
     eligible=cond in ['on_t0.7_p16','on_t0.95_p16'] and exact_window and not eos_truncated and EOS not in tr['before'] and tr['before'].count(MASK)<=2 and len(editable)>=4
     if eligible:
      categories=[c for c in ['outside_editable_range','inside_not_triggered','edited_still_repeated'] if counts[c]]
      if previous_event and previous_event['added'] and previous_event['after']==tr['before']:categories.append('editing_added')
      if not any(before['flags'].values()):categories.append('normal_control')
      mapped=[s for s in before['spans'] if s['mapped']]
      target=mapped[0] if mapped else None
      initial=next((p for p in (target['first_positions'] if target else sorted(editable)) if p>=0),None)
      later=next((p for p in (target['later_positions'] if target else sorted(editable,reverse=True)) if p>=0),None)
      if categories and initial is not None and later is not None:
       for category in categories:
        if category not in sample_candidates:sample_candidates[category]=dict(condition=cond,id=sid,task=r['task'],forward=tr['forward'],trace_index=index,selection_categories=categories,prompt=r['prompt'],prompt_ids=r['prompt_ids'],generation=r['generation'],before_ids=tr['before'],block=tr['block'],block_start=start,post_steps=tr['post_steps'],expected_native_after_ids=tr['after'],expected_native_proposed=tr['proposed'],expected_native_confidence=tr['confidence'],expected_old_token_confidence=tr['old_token_confidence'],expected_edits=tr['edits'],editable_positions=sorted(editable),target_first_position=initial,target_later_position=later,target_span={k:v for k,v in target.items() if k!='text'} if target else None,source_path=str(file),source_sha256=source_hash)
     previous_event=dict(added=bool(additions),after=tr['after'])
    candidates.extend(sample_candidates.values());stats['raw_R1_positive_content_R1_negative_final']+=r['metrics']['R1'] and not final['flags']['R1']
    if any(final['flags'].values()):repeated_cases.append(dict(condition=cond,id=sid,task=r['task'],final_content=final['flags'],final_spans=[{k:v for k,v in s.items() if k!='text'} for s in final['spans']],final_text=r['metrics']['text']))
   assert seen_ids==expected,(cond,'fixed identity/order')
   summaries[cond]=dict(stats);source.append(dict(path=str(file),sha256=source_hash,samples=len(seen_ids)));print('B1_CONDITION',cond,dict(stats),flush=True)
 temp.replace(events_path)
 panel=choose_panel(candidates);manifest=dict(states=panel,n=24,source_files=source,selection_rule='Fixed strata 4 outside,4 inside-untriggered,4 edited-persisted,4 newly-added,8 normal; deterministic ID/condition/forward sort with task rounds and deterministic sparse-stratum fill; no counterfactual results used',budget=4,arms=['No Edit','Native T2T','Force first position','Force later position','Local T2M'],scope='Exact native active windows only; original checkpoint compatibility variant, no threshold scan')
 canonical=json.dumps(manifest,ensure_ascii=False,sort_keys=True);destination=out/'b2_fixed_states.json'
 if destination.exists():assert json.loads(destination.read_text())==manifest,'Frozen B2 panel differs; preserve and diagnose'
 else:destination.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
 result=dict(conditions=summaries,source_files=source,first_content_repeats=first_cases,two_step_cycles=cycles,final_content_cases=repeated_cases,panel_sha256=hashlib.sha256(canonical.encode()).hexdigest(),panel_size=24,event_evidence=str(events_path),fixed_ID_order_passed=True,native_ID_NFE_passed=True,content_flags_equal_P4=True,scope='Content lexical proxy, not semantic or functional assessment; event/span counts correlated, not independent failure rates',B2_started=False)
 (out/'b1_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('B1_COMPLETE_PANEL',24,collections.Counter(x['panel_stratum'] for x in panel),flush=True)
 render(project,result)

def render(project,d):
 rows=d['conditions'];lines=['# P5-L：Repetition-aware Editing机制诊断','', 'B1复用P4-C全部12×164条原生等价记录，只读分析；B2固定24个状态，GPU反事实尚未验收。原权重、阈值扫描与原始数据未改变。','', '## 内容定位与边界','', '沿用P4内容词R1/R2/R3：casefold词与数字、标点换行硬边界，R2 period2..16，R3至少4词整句重复。对已填Token连续段解码并重编码，只有IDs逐位回环相同且无替换字符时，才用Tokenizer offsets映射词片段至原Token位置；不确定映射排除范围归因并单列。Mask拆分片段，EOS截断不作为成功修复。','', '内容级改善仅指上述重复结构改变，不代表语义改善或代码正确性。raw Token阳性而内容R1阴性只说明指标口径差异，不能全部判为无害格式。','', '## B1归因（相关Forward/片段计数）','', '|条件|Forward|范围外|范围内未触发|触及仍重复|日志T2T修复片段|新增内容片段|二步回访|回访时内容阳性|未映射片段|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for label,s in rows.items():lines.append('|'+label+'|'+'|'.join(str(s.get(k,0)) for k in ['forward_events','outside_editable_range','inside_not_triggered','edited_still_repeated','repaired_by_logged_T2T','editing_added_content_spans','two_step_state_returns','two_step_returns_with_content_repeat','unmapped_spans'])+'|')
 lines+=['','范围按当前活动块已填非Prompt位确定；部分重叠另记，不把一个可触及Token等同整个片段可编辑。修复按原片段位置区域是否仍有同类重复判定，并保留全输出是否仍有该类重复，新增片段另算。edit-only仅离线应用已记录T2T，不混入同时Mask填充，不是新模型反事实。计数存在样本内/时间相关与重复片段重叠，不能当独立语义失败率。','','## B2固定反事实与原生支持','', '面板固定24条状态，选择规则与全部源SHA见outputs/p5l/b2_fixed_states.json。按范围外、范围内未触发、触及仍重复、新增重复及正常对照预设分层，使用固定ID/任务轮转，稀缺层由确定顺序补足；未查看B2结果。限定完整保存的原生窗口，排除未保存尾部padding，保留Prompt/当前Token/块位置/后处理步和原生下一步预测。','', '先验证相同完整输入、块因果遮罩、position_ids下原生候选IDs、Confidence及下一状态与日志一致，再执行同预算4 Forward。原生T2T只支持当前editable位且新Token概率超过原editing_threshold并发生Token变化。强制首位置/后续位置超出该范围或不满足原门槛时记“不受原生策略支持”，不能把非Mask argmax当作可靠T2T；局部T2M另作诊断，不能扩大到历史不可见块。质量变化与未完成Mask须另外审计。','','## 当前判断','', 'B1给出内容级触发/范围/编辑后仍重复证据，但它本身不证明强制改变位置有效。二步回访按完整状态逐位核验，并区分回访状态的内容重复及循环内瞬时修复；回到同一状态不能代表持久改善。不同位置的因果修复价值、是否优于更多去噪或T2M，以及可观测特征能否预测有效修复，均待固定B2反事实及质量审阅，不提前实现选择性算法。']
 lines+=['','## 内容振荡复核（post>4）','']
 for cond in ['on_t0.7_p16','on_t0.95_p16']:
  late=[x for x in d['two_step_cycles'] if x['condition']==cond and x['post_steps']>4]
  changed=sum(x['before_content']!=x['edit_only_content'] for x in late);positive=sum(any(x['after_content'].values()) for x in late);changed_ids=sorted({x['id'] for x in late if x['before_content']!=x['edit_only_content']})
  lines.append(f"{cond}：{len(late)}次完整状态二步回访中，{changed}次转换改变内容重复标记，{positive}次回访后的状态存在内容重复；内容标记切换涉及固定输入{', '.join(changed_ids)}。它们是相关转换事件，不是{len(late)}个独立输入；循环可在内容重复阳性和阴性间切换，但回到已出现完整状态本身没有持久收益。")
 lines+=['','未映射片段计数包括before与edit-only两次观察；范围归因只覆盖成功映射片段。正片段观察数不同于Forward数，所有关联计数均不作为独立样本失败率。B2仅24条预固定状态，尚不足以训练或声称可泛化的位置选择器。']
 p=project/'reports/P5L_REPETITION_EDITING.md';p.parent.mkdir(exist_ok=True,parents=True);p.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);a=ap.parse_args();analyze(a.project)
