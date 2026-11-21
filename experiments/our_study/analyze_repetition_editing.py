"""CPU-only multiscale classification of saved outputs; no sampling changes."""
import json,re,collections
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[2]
MODELS={'llada':'LLaDA-8B','llada_moe':'LLaDA-MoE','llada21':'Mini2.1','mini20':'Mini2.0','mini21':'Mini2.1','llada_v':'LLaDA-V'}

def spans_repeated(xs,periods,min_coverage):
 spans=[]
 for p in periods:
  i=0
  while i+2*p<=len(xs):
   j=i+p
   while j+p<=len(xs) and xs[j:j+p]==xs[i:i+p]:j+=p
   if j-i>=max(2*p,min_coverage):spans.append((i,j,i+p));i=j-p
   i+=1
 covered={i for a,b,_ in spans for i in range(a,b)}
 return dict(present=bool(spans),first_repeat_position=min((c for _,_,c in spans),default=None),coverage=len(covered)/len(xs) if xs else None,spans=spans)

def classify(r):
 words=r['text'].split();r1=spans_repeated(words,[1],2);r2=spans_repeated(words,range(2,17),6)
 seen={};sent=[];offset=0
 for s in re.split(r'[.!?。！？]+(?:\s+|$)',r['text']):
  n=len(s.split());key=' '.join(s.split()).casefold()
  if n>=4:
   if key in seen:sent.append((offset,offset+n))
   else:seen[key]=offset
  offset+=n
 covered={i for a,b in sent for i in range(a,b)}
 r3=dict(present=bool(sent),first_repeat_position=min((a for a,b in sent),default=None),coverage=len(covered)/len(words) if words else None,spans=sent)
 refusal=r.get('refusal_heuristic',False)
 if isinstance(refusal,dict):refusal=refusal.get('is_refusal',False)
 if not isinstance(refusal,bool):refusal=False
 return dict(R1_word=r1,R1_token_original=r.get('token_level',{}),R2_word=r2,R3_sentence=r3,
  R4=dict(early_eos=r.get('early_eos'),eos_position=r.get('first_terminator_position'),unresolved_masks=r.get('unresolved_masks_before_eos'),cap_reached=r.get('effective_token_length',0)>=r.get('generation',{}).get('gen_length',10**9)),
  refusal=refusal,invalid=not r.get('content_valid',False),effective_length=r.get('effective_token_length'),forwards=r.get('actual_forwards'))

def main():
 out=ROOT/'reports/repetition_editing';out.mkdir(exist_ok=True)
 folders=['budget100','controls22938','mini_multitask','validity_study','mini_environment','a800_mini20_gpu4','a800_mini20_large','a800_mini20_expanded_gpu3']
 groups=collections.defaultdict(list);cases=[];editing={}
 for folder in folders:
  for p in sorted((ROOT/'results'/folder).rglob('outputs.jsonl')):
   for line in p.read_text().splitlines():
    if not line.strip():continue
    try:r=json.loads(line)
    except json.JSONDecodeError:continue
    if r.get('phase') not in ['observation','diagnostic']:continue
    model=r.get('model')
    if not model and folder=='mini_environment':model='llada21'
    if model not in MODELS:continue
    task=r.get('task','image' if model=='llada_v' else 'story')
    condition=str(r.get('condition',r.get('budget','native')))
    key=(folder,MODELS[model],task,condition,r.get('generation',{}).get('gen_length'))
    d=classify(r);groups[key].append(d)
    cases.append(dict(source=str(p.relative_to(ROOT)),id=r['id'],group=key,text=r['text'],classification=d))
    if folder=='controls22938' and model=='llada21':editing[(condition,r['id'])]=(r,d)
 stats=[];lines=['# dLLM多尺度重复与Editing机制实验报告','','状态：E1既有输出分析；E2既有开关对照复核，新GPU Editing实验尚未启动，受环境及正常输入输出门槛限制。E3优先复用既有同题/预算数据，不合并跨环境或跨模态因果结论。','','## 实验内容','','R1沿用CoTA相邻重复口径；R2补充Word周期2–16、至少两次且总跨度至少6词的连续短语循环；R3为至少4词、规范化空白与大小写后的精确整句复用，覆盖率只计后续重复句。R1/R2覆盖率计完整检测片段。首次重复位置为零起始的后续重复开始Word位置，未检出为null。不同模式可重叠，不能相加。R4单列提前EOS/到达上限/残留mask，提前EOS本身不是异常。正常数字和代码格式不删改指标，候选不能直接称语义退化。','','## 实验表格','','| 批次/模型/任务/条件/L | 完成 | 正常可分析 | 拒答/无效 | R1 Word | R2短语 | R3整句 | 提前EOS | 有效长度均值 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for key,rows in groups.items():
  valid=[r for r in rows if not r['refusal'] and not r['invalid']];n=len(valid)
  d=dict(group=key,completed_n=len(rows),analyzable_n=n,refusal_n=sum(r['refusal'] for r in rows),invalid_n=sum(r['invalid'] for r in rows),length_mean=mean(r['effective_length'] for r in rows),early_eos_n=sum(bool(r['R4']['early_eos']) for r in rows),patterns={})
  for k in ['R1_word','R2_word','R3_sentence']:
   selected=[r[k] for r in valid];positions=[s['first_repeat_position'] for s in selected if s['present']]
   d['patterns'][k]=dict(repeating_n=sum(s['present'] for s in selected),rate=sum(s['present'] for s in selected)/n if n else None,mean_coverage=mean(s['coverage'] for s in selected) if selected else None,first_repeat_position_mean_over_detected=mean(positions) if positions else None)
  stats.append(d);counts=[str(d['patterns'][k]['repeating_n'])+'/'+str(n) if n else 'N/A' for k in ['R1_word','R2_word','R3_sentence']]
  lines.append('| '+' / '.join(map(str,key))+f" | {len(rows)} | {n} | {d['refusal_n']}/{d['invalid_n']} | "+' | '.join(counts)+f" | {d['early_eos_n']}/{len(rows)} | {d['length_mean']:.1f} |")
 pairs=[]
 for (c,i),(r,d) in editing.items():
  if c!='editing_on' or ('editing_off',i) not in editing:continue
  off,e=editing[('editing_off',i)];assert r['prompt']==off['prompt'] and r['seed']==off['seed']
  pairs.append(dict(id=i,on_nfe=r['actual_forwards'],off_nfe=off['actual_forwards'],nfe_equal=r['actual_forwards']==off['actual_forwards'],on_word_repeats=d['R1_word']['present'],off_word_repeats=e['R1_word']['present']))
 lines+=['','## Editing现有配对证据','',f'现有同环境On/Off配对{len(pairs)}题，实际NFE完全相同的配对{sum(p["nfe_equal"] for p in pairs)}题。匹配子集为事后描述，不能作为隔离编辑计算效应的因果对照。旧记录没有中间Token状态和真实编辑轨迹，不能从最终输出变化声称“某次编辑成功修复”。max_post_steps新消融、编辑次数、阶段NFE和任务质量收益当前为N/A。','','## 前置门槛与后续实验','','Mini2.1历史本地配置存在已证实接入问题，所有相关统计仅限该运行配置。先对齐两端隔离环境并验收正常输入输出，再做新GPU消融；见[环境与验收门槛](repetition_editing/ENVIRONMENT_GATE.md)。max_post_steps=0不等于Editing Off。严格匹配NFE须由原生API支持，不能修改循环实现或用steps参数伪造。','','## 实验结果与案例','','本版是检测候选统计，不是语义质量评测；拒答/无效与长度必须共同阅读。多模态独立报告。所有候选原文、首次位置及覆盖率保存在repetition_editing/cases.json；下一步优先核查真实编辑轨迹能否改变已产生重复，而非直接设计新修复算法。']
 for label,k in [('长跨度整句重复','R3_sentence'),('短语循环','R2_word')]:
  chosen=next((c for c in cases if c['classification'][k]['present'] and c['group'][0]=='budget100' and c['group'][3]=='128'),None)
  if chosen:lines+=['',f'### {label}：{chosen["group"][1]} / {chosen["id"]}','','> '+chosen['text'][:700].replace('\n','\n> ')]
 (out/'statistics.json').write_text(json.dumps(dict(status='existing_data_analysis',groups=stats,editing_pairs=pairs,policy='Candidates only; model/runtime/task strata kept separate; no new GPU experiments'),ensure_ascii=False,indent=2)+'\n')
 (out/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
 (ROOT/'reports/REPETITION_EDITING_REPORT.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(groups=len(stats),saved_outputs=len(cases),editing_pairs=len(pairs))))
if __name__=='__main__':main()
