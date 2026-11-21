"""P4-C offline diagnostics. Never changes generation, raw IDs, or P3 results."""
import argparse, collections, datetime, hashlib, json, re
from pathlib import Path

KINDS=('R1','R2','R3')

def content_metrics(text):
    # Lexical repetition proxy. Preserve numbers; punctuation/newlines/masks are
    # boundaries, rather than deleting them and joining unrelated code/text.
    text=text.casefold()
    word=r"[^\W_]+(?:['’\-][^\W_]+)*"
    units=[];current=[];previous=0
    for m in re.finditer(word,text.casefold(),re.UNICODE):
        gap=text[previous:m.start()]
        if current and any(not c.isspace() or c in '\n\r' for c in gap):
            units.append(current);current=[]
        current.append(m.group());previous=m.end()
    if current:units.append(current)
    n=sum(map(len,units));covered=set();offset=0;r1=False;r2=False
    for ws in units:
        for i in range(1,len(ws)):
            if ws[i]==ws[i-1]:r1=True;covered.update((offset+i-1,offset+i))
        for k in range(2,min(16,len(ws)//2)+1):
            for i in range(len(ws)-2*k+1):
                a=ws[i:i+k]
                if len(set(a))>1 and a==ws[i+k:i+2*k]:
                    r2=True;covered.update(range(offset+i,offset+i+2*k))
        offset+=len(ws)
    sentences=[]
    for s in re.split(r'[.!?。！？\n\r]+',text):
        ws=re.findall(word,s.casefold(),re.UNICODE)
        if len(ws)>=4:sentences.append(tuple(ws))
    repeated={s for s,c in collections.Counter(sentences).items() if c>1}
    # Coverage R1/R2 only; R3 sentence matching has a separate denominator.
    return dict(R1=r1,R2=r2,R3=bool(repeated),content_words=n,
                repeat_coverage_R1_R2=len(covered)/n if n else None,
                empty_content=n==0)

def pair_flags(off,on,kind):
    pos=sum(r[kind] for r in off);neg=len(off)-pos
    repaired=sum(a[kind] and not b[kind] for a,b in zip(off,on))
    added=sum(not a[kind] and b[kind] for a,b in zip(off,on))
    return dict(n=len(off),off_positive=pos,off_negative=neg,repaired=repaired,
                added=added,repair_rate=repaired/pos if pos else None,
                new_rate=added/neg if neg else None)

def post_budget_pairs(final):
    result=[]
    for t in [.7,.95]:
        for p,q in [(0,4),(4,8),(8,16)]:
            left=f'on_t{t}_p{p}';right=f'on_t{t}_p{q}'
            if left not in final or right not in final:continue
            a,b=final[left],final[right]
            if len(a)!=164 or len(b)!=164:continue
            assert set(a)==set(b),'Post conditions must have identical fixed IDs'
            ids=sorted(a);delta=[b[i]['nfe']-a[i]['nfe'] for i in ids]
            effects={}
            for metric in ['raw','content']:
                effects[metric]={}
                for k in KINDS:
                    e=pair_flags([a[i][metric] for i in ids],[b[i][metric] for i in ids],k)
                    e['before_positive']=e.pop('off_positive');e['before_negative']=e.pop('off_negative')
                    effects[metric][k]=e
            result.append(dict(before=left,after=right,n=164,same_ids=sum(a[i]['raw_ids']==b[i]['raw_ids'] for i in ids),nfe_delta_total=sum(delta),nfe_delta_mean=sum(delta)/164,nfe_increased=sum(x>0 for x in delta),nfe_decreased=sum(x<0 for x in delta),nfe_unchanged=sum(x==0 for x in delta),effects=effects))
    return result

def off_budget_pairs(final):
    result=[]
    for t in [.7,.95]:
        left=f'off_t{t}_p0';right=f'off_t{t}'
        if left not in final or right not in final:continue
        a,b=final[left],final[right]
        if len(a)!=164 or len(b)!=164:continue
        assert set(a)==set(b),'Off auxiliary controls must have identical fixed IDs'
        ids=sorted(a);delta=[b[i]['nfe']-a[i]['nfe'] for i in ids]
        result.append(dict(before=left,after=right,n=164,same_ids=sum(a[i]['raw_ids']==b[i]['raw_ids'] for i in ids),nfe_delta_total=sum(delta),nfe_delta_mean=sum(delta)/164,nfe_increased=sum(x>0 for x in delta),nfe_decreased=sum(x<0 for x in delta),nfe_unchanged=sum(x==0 for x in delta),different_output_ids=[i for i in ids if a[i]['raw_ids']!=b[i]['raw_ids']]))
    return result

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)

def analyze(root,out):
    conditions={};final={};audit=[];cases=[];blocks=[];sources=[];cycle_cases=[]
    expected_rows=[json.loads(l) for l in (root.parent/'samples164.jsonl').read_text().splitlines() if l]
    expected={r['id']:r['task'] for r in expected_rows}
    assert len(expected)==len(expected_rows)==164
    for file in sorted((root/'formal164').glob('*.jsonl')):
        label=file.stem;records={};stats=collections.Counter();events_by_kind={k:collections.Counter() for k in KINDS}
        with file.open() as f:
            for line in f:
                if not line.strip() or not line.endswith('\n'):continue
                r=json.loads(line);sid=r['id']
                assert sid not in records,(label,sid,'duplicate')
                assert sid in expected and expected[sid]==r['task'],(label,sid,'fixed input mismatch')
                assert r['ids_equal'] and r['nfe']==r['reference_nfe'],(label,sid,'native mismatch')
                assert r['metrics']['termination']['unresolved_masks']==0
                cm=content_metrics(r['metrics']['text'])
                records[sid]=dict(task=r['task'],raw={k:r['metrics'][k] for k in KINDS},content=cm,nfe=r['nfe'],raw_ids=r['raw_ids'],seconds=r['reference_seconds'],traced_seconds=r['traced_seconds'])
                byblock={};seen_states={};seen_edges=set();had_post4=False;stats['samples']+=1;stats['nfe']+=r['nfe'];stats['trace_steps']+=len(r['trace'])
                stats['native_milliseconds']+=round(r['reference_seconds']*1000);stats['traced_milliseconds']+=round(r['traced_seconds']*1000)
                assert len(r['events'])==len(r['trace'])
                for trace,event in zip(r['trace'],r['events']):
                    assert trace['forward']==event['forward'] and trace['edits']==event['edits']
                    if label.startswith('off'):assert not trace['edits']
                    stats['editing_steps']+=bool(trace['edits']);stats['edited_tokens']+=len(trace['edits'])
                    post=trace['post_steps'];stats['post_forwards']+=post>0
                    stats['after_post4_forwards']+=post>4;stats['after_post4_edits']+=len(trace['edits']) if post>4 else 0
                    start=trace['block_start'];scope=set(range(max(0,start),min(start+32,len(trace['before']))))
                    editable={start+i for i,v in enumerate(trace['editable']) if v and 0<=start+i<len(trace['before'])}
                    changed={e['position'] for e in trace['edits']}
                    seen=seen_states.setdefault(trace['block'],{})
                    state_key=tuple(trace['after'])
                    if post>4:
                        had_post4=True
                        stats['after_post4_revisited_states']+=state_key in seen
                        if state_key in seen:
                            cycle_cases.append(dict(condition=label,id=sid,task=r['task'],block=trace['block'],forward=trace['forward'],previous_equal_forward=seen[state_key],return_lag=trace['forward']-seen[state_key],post_steps=post,edits=trace['edits']))
                        stats['after_post4_R1_repairs']+=event['before']['R1'] and not event['editing_only_flags']['R1'] and not event['eos_truncation']
                        stats['after_post4_R1_additions']+=not event['before']['R1'] and event['editing_only_flags']['R1'] and not event['eos_truncation']
                    seen[state_key]=trace['forward']
                    for e in trace['edits']:
                        edge=(e['position'],e['old'],e['new'])
                        if post>4:stats['after_post4_reverse_token_edits']+=(edge[0],edge[2],edge[1]) in seen_edges
                        seen_edges.add(edge)
                    b=byblock.setdefault(trace['block'],dict(condition=label,id=sid,task=r['task'],block=trace['block'],block_start=start,nfe=0,edit_steps=0,edited_tokens=0,post_forwards=0,after_post4_edits=0))
                    b['nfe']+=1;b['edit_steps']+=bool(changed);b['edited_tokens']+=len(changed);b['post_forwards']+=post>0;b['after_post4_edits']+=len(changed) if post>4 else 0
                    for k in KINDS:
                        z=events_by_kind[k];pre=event['before'][k];postflag=event['editing_only_flags'][k]
                        z['pre_positive' if pre else 'pre_negative']+=1
                        z['eos_truncation_events']+=event['eos_truncation']
                        if event['eos_truncation']:
                            z['eos_positive' if pre else 'eos_negative']+=1
                            continue
                        z['repaired']+=pre and not postflag;z['added']+=not pre and postflag
                        if pre:
                            suspects=set(event.get('suspect_'+k+'_positions',[]))
                            z['positive_steps_no_active_scope_overlap']+=not bool(suspects&scope)
                            z['positive_steps_no_editable_overlap']+=not bool(suspects&editable)
                            z['positive_steps_editable_but_not_touched']+=bool(suspects&editable) and not bool(suspects&changed)
                            z['positive_steps_touched_but_persisted']+=bool(suspects&changed) and postflag
                            z['positive_steps_touched']+=bool(suspects&changed)
                        if trace['edits'] and len(cases)<24 and (pre!=postflag or (pre and changed)):
                            case_key=(label,k,'repair' if pre and not postflag else 'new' if not pre and postflag else 'persist')
                            if not any(tuple(c['key'])==case_key for c in cases):
                                edits=[]
                                for e in trace['edits']:
                                    local=e['position']-start
                                    edits.append(dict(**e,old_confidence=trace['old_token_confidence'][local] if 0<=local<len(trace['old_token_confidence']) else None))
                                cases.append(dict(key=case_key,id=sid,task=r['task'],forward=trace['forward'],block=trace['block'],post_steps=trace['post_steps'],before=trace['before'],after_edit_only_flags=event['editing_only_flags'],edits=edits,final_text=r['metrics']['text']))
                stats['samples_with_post4_forwards']+=had_post4
                blocks.extend(byblock.values())
        if len(records)==164:assert set(records)==set(expected)
        conditions[label]=dict(stats=stats,event_effects=events_by_kind,complete=set(records)==set(expected))
        final[label]=records;sources.append(dict(path=str(file),records=len(records),bytes=file.stat().st_size))
    pairs=[]
    for label,records in final.items():
        if not label.startswith('on_'):continue
        threshold=label.split('_')[1];offlabel='off_'+threshold
        if offlabel not in final:continue
        off=final[offlabel]
        for task in ['all','writing','code','summary']:
            ids=sorted(i for i in records.keys()&off.keys() if task=='all' or records[i]['task']==task)
            if not ids:continue
            for metric in ['raw','content']:
                effects={k:pair_flags([off[i][metric] for i in ids],[records[i][metric] for i in ids],k) for k in KINDS}
                pairs.append(dict(on=label,off=offlabel,task=task,metric=metric,n=len(ids),complete=len(records)==len(off)==164,effects=effects,exact_nfe_pairs=sum(records[i]['nfe']==off[i]['nfe'] for i in ids),same_ids=sum(records[i]['raw_ids']==off[i]['raw_ids'] for i in ids)))
    profiles=[]
    for label,rs in final.items():
        for task in ['writing','code','summary']:
            rows=[r for r in rs.values() if r['task']==task]
            if not rows:continue
            profiles.append(dict(condition=label,task=task,n=len(rows),complete=len(rs)==164,**{k:sum(r['content'][k] for r in rows)/len(rows) for k in KINDS},coverage=sum((r['content']['repeat_coverage_R1_R2'] or 0) for r in rows)/len(rows)))
    result=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),source_root=str(root),conditions=conditions,pairs=pairs,post_pairs=post_budget_pairs(final),off_budget_pairs=off_budget_pairs(final),content_profiles=profiles,cases=cases,cycle_cases=cycle_cases,source_files=sources,
      definitions={'pair_repair':'Off positive -> On negative / Off positive; same fixed ID; final outcome descriptive, not isolated editing causality','pair_new':'Off negative -> On positive / Off negative','event_repair':'pre-forward positive -> edit-only replay negative / pre-positive non-EOS-truncation events; mask filling excluded; offline replay is not a model counterfactual','event_new':'pre-forward negative -> edit-only replay positive / pre-negative non-EOS-truncation events','scope':'Current native active block; editable means committed non-prompt positions, not confidence acceptance','content':'Casefold lexical words incl digits; punctuation/newlines are hard boundaries; within-segment R1 adjacent word and R2 periods2..16; R3 exact repeated sentences >=4 words. No rewrite of raw outputs. Lexical proxy, not semantic judgment.','repeat_coverage':'Union of word positions covered by content R1/R2, both copies included, divided by all lexical words; R3 excluded from this coverage','old_confidence':'Current forward probability assigned to old token, not stored probability at its original commit','limits':'Incomplete conditions only progress; event repeated observations correlated; no claims of causal equal-budget control or functional code pass rate.'})
    tokenizer_file=root.parents[2]/'Models/LLaDA2.1-mini/tokenizer.json'
    if tokenizer_file.exists():
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(tokenizer_file))
        for case in cases+cycle_cases:
            for edit in case['edits']:
                edit['old_piece']=tok.decode([edit['old']],skip_special_tokens=False)
                edit['new_piece']=tok.decode([edit['new']],skip_special_tokens=False)
    save(out/'editing_analysis.json',result)
    save(out/'block_editing_summary.json',blocks)
    expected_conditions={f'on_t{t}_p{p}' for t in [.7,.95] for p in [0,4,8,16]}|{f'off_t{t}{suffix}' for t in [.7,.95] for suffix in ['', '_p0']}
    if set(conditions)==expected_conditions and all(c['complete'] for c in conditions.values()):
        save(out/'complete.json',dict(conditions=12,samples_per_condition=164,native_ID_NFE_audit=True,fixed_ID_audit=True,raw_and_content_metrics=True,scope='P4-C offline paired/trace diagnostics completed; P4-A/P4-B remain separate'))
    return result

def pct(a,b):return '—' if not b else f'{a}/{b} ({100*a/b:.1f}%)'
def report(d,path):
    complete=len(d['conditions'])==12 and all(c['complete'] for c in d['conditions'].values())
    lines=['# P4：dLLM / dVLM 重复失效机制诊断','',f'数据快照：{d["time"]}。执行顺序：P4-C → P4-A → P4-B。','',
      '## P4-C：Editing机制分析','',
      '**配置：**Mini2.1 checkpoint RoPE+布尔SDPA兼容分支，复用固定WritingPrompts100、MBPP32、XSum32；L128/B32、seed0、temperature0、batch1。threshold=0.70/0.95；On editing_threshold0.5、post0/4/8/16；Off editing_threshold1.0、post16及辅助post0。原生生成器、权重不改，实际NFE逐例记录。原生Block按prompt与生成序列的网格对齐，活动窗口数可能受prompt长度影响，不以L/B直接推断实际Block数。',
      '',f'**进度：**正式记录{sum(c["stats"]["samples"] for c in d["conditions"].values())}/1968；完整条件{sum(c["complete"] for c in d["conditions"].values())}/12。未齐备条件不参与最终结论。','',
      '**配对定义：**修复率=Off有该重复而On无该重复的样本数/Off有该重复样本数；新增率=Off无而On有/Off无。重复强度减轻但仍为阳性不算完全修复。最终配对不等于单次编辑的因果效果。','',
      '|On条件（主Off post16）|任务|口径|配对n|R1修复/阳性|R1新增/阴性|R2修复/阳性|R2新增/阴性|R3修复/阳性|R3新增/阴性|精确NFE相同n|',
      '|---|---|---|---:|---|---|---|---|---|---|---:|']
    for p in d['pairs']:
        if not p['complete'] or p['task']=='all':continue
        row=[p['on'],p['task'],p['metric'],str(p['n'])]
        for k in KINDS:
            e=p['effects'][k];row.extend([pct(e['repaired'],e['off_positive']),pct(e['added'],e['off_negative'])])
        lines.append('|'+ '|'.join(row+[str(p['exact_nfe_pairs'])])+'|')
    lines+=['','**实测计算开销：**以下为同一输入原生调用与只读轨迹调用的均值；轨迹同步开销单列，不能当作部署速度或严格跨条件性能排名。','', '|条件|正式n|平均NFE|原生秒/条|轨迹秒/条|轨迹/原生耗时比|','|---|---:|---:|---:|---:|---:|']
    for label,c in d['conditions'].items():
        if not c['complete']:continue
        s=c['stats'];n=s['samples'];native=s['native_milliseconds']/n/1000;traced=s['traced_milliseconds']/n/1000
        lines.append(f'|{label}|{n}|{s["nfe"]/n:.2f}|{native:.2f}|{traced:.2f}|{traced/native:.2f}|')
    lines+=['','**post预算的逐样本对照：**仅列两侧均完整164条的比较；ΔNFE为后者减前者。输出相同按完整原始Token IDs判断，不能仅依据重复率相同推断。','', '|前条件→后条件|配对n|最终IDs完全相同|ΔNFE总和|NFE增加/减少/相同样本数|原始R1修复/新增数|内容R1修复/新增数|','|---|---:|---:|---:|---|---|---|']
    for p in d.get('post_pairs',[]):
        a=p['effects']['raw']['R1'];b=p['effects']['content']['R1']
        lines.append(f'|{p["before"]}→{p["after"]}|{p["n"]}|{p["same_ids"]}/{p["n"]}|{p["nfe_delta_total"]}|{p["nfe_increased"]}/{p["nfe_decreased"]}/{p["nfe_unchanged"]}|{a["repaired"]}/{a["added"]}|{b["repaired"]}/{b["added"]}|')
    lines+=['','**Off辅助控制的完整逐ID核对：**post0→post16只比较两侧完整164条；输出按完整原始IDs，NFE按逐样本实际Forward。','', '|条件|n|最终IDs相同|ΔNFE总和|NFE增加/减少/相同样本数|','|---|---:|---:|---:|---|']
    for p in d.get('off_budget_pairs',[]):
        lines.append(f'|{p["before"]}→{p["after"]}|{p["n"]}|{p["same_ids"]}/{p["n"]}|{p["nfe_delta_total"]}|{p["nfe_increased"]}/{p["nfe_decreased"]}/{p["nfe_unchanged"]}|')
    if complete:
        lines+=['','**完整固定集的内容R1配对：**以下为On post16相对主Off post16的描述性结果。']
        for t in [.7,.95]:
            pair=next(p for p in d['pairs'] if p['on']==f'on_t{t}_p16' and p['task']=='all' and p['metric']=='content')
            e=pair['effects']['R1'];lines.append(f'- threshold={t}：修复{pct(e["repaired"],e["off_positive"])}；新增{pct(e["added"],e["off_negative"])}；逐样本NFE相同{pair["exact_nfe_pairs"]}/164。')
        lines+=['内容指标仅排除部分布局影响；小阳性分母、任务差异和NFE不等均限制外推，不等于语义质量或纯编辑因果效应。']
    key95='on_t0.95_p8'
    if key95 in d['conditions'] and d['conditions'][key95]['complete']:
        st=d['conditions'][key95]['stats'];cycles=[c for c in d['cycle_cases'] if c['condition']==key95]
        lags=sorted({c['return_lag'] for c in cycles})
        lines+=['',f'**0.95的完整post8证据：**post>4仍有{st["after_post4_forwards"]}次Forward和{st["after_post4_edits"]}次Token修改，涉及{st["samples_with_post4_forwards"]}条输入；其中{st["after_post4_revisited_states"]}次回访已出现的完整输出前缀，回访距离集合为{lags}。post4→8逐例结果与轨迹共同支持部分后续计算存在振荡；不将局部结果外推为所有后处理无效，0.95完整On/Off主配对见上表，不能据局部振荡外推所有后处理无效。']
    lines+=['','**逐步编辑与范围：**下表只回放该Forward日志中实际T2T替换，排除同一步mask填充；EOS导致的截断另计，不将删掉后文当作内容修复。事件分母为重复观察次数，具有相关性，不当独立样本统计。','',
      '|条件|记录n|有编辑Forward/观察Forward|T2T Token数|post>4 Forward|post>4 T2T|R1编辑修复/非截断阳性事件|R1新增/非截断阴性事件|R1阳性但无可编辑位置重叠事件|',
      '|---|---:|---|---:|---:|---:|---|---|---:|']
    for label,c in d['conditions'].items():
        if not c['complete']:continue
        s=c['stats'];z=c['event_effects']['R1'];lines.append('|'+ '|'.join(map(str,[label,s['samples'],pct(s['editing_steps'],s['trace_steps']),s['edited_tokens'],s['after_post4_forwards'],s['after_post4_edits'],pct(z['repaired'],z['pre_positive']-z['eos_positive']),pct(z['added'],z['pre_negative']-z['eos_negative']),z['positive_steps_no_editable_overlap']]))+'|')
    key='on_t0.7_p16'
    if key in d['conditions'] and d['conditions'][key]['complete']:
        s=d['conditions'][key]['stats'];z=d['conditions'][key]['event_effects']['R1']
        lines+=['', '**0.70轨迹机制证据：**On post16在post>4仍执行'+str(s['after_post4_forwards'])+'次Forward、发生'+str(s['after_post4_edits'])+'次Token替换，涉及'+str(s['samples_with_post4_forwards'])+'条输入，因此汇总重复率不再改善不能解释成“后续没有触发编辑”。这些步骤中R1编辑回放完全修复事件为'+str(s['after_post4_R1_repairs'])+'次、新增为'+str(s['after_post4_R1_additions'])+'次；已访问完整状态再次出现'+str(s['after_post4_revisited_states'])+'次，Token修改方向反转'+str(s['after_post4_reverse_token_edits'])+'次。重复访问与方向反转是轨迹证据，不单独证明所有后续编辑都无效。', '', '该条件R1阳性观察事件中，'+str(z['positive_steps_no_editable_overlap'])+'/'+str(z['pre_positive'])+'次与当前可编辑位置无重叠；'+str(z['positive_steps_editable_but_not_touched'])+'次有可编辑重叠但未触及可疑位置，'+str(z['positive_steps_touched_but_persisted'])+'次触及后仍有R1。三类分别支持范围限制、未触发和未完全修复的诊断方向，但重复事件并非独立样本，且原始R1含无害布局。需结合内容指标和逐例文本，不能把这些事件数直接当语义失败率。']
    lines+=['','**内容级补充指标：**保留原始Token R1/R2/R3不变，另统计词级重复，标点和换行作为边界、不跨边界拼接；数字仍保留。R3要求至少4个词的整句精确复用；Repeat Coverage为词级R1/R2覆盖位置并集占比。该口径减少纯布局重复影响，但不判断语义冗余，代码关键字的合理复用仍需逐例解释。','',
      '|条件|任务|n|内容R1|内容R2|内容R3|内容Repeat Coverage R1/R2|','|---|---|---:|---:|---:|---:|---:|']
    for p in d['content_profiles']:
        if p['complete']:lines.append('|'+ '|'.join([p['condition'],p['task'],str(p['n'])]+[f'{100*p[k]:.1f}%' for k in KINDS+('coverage',)])+'|')
    lines+=['','**编辑案例：**按条件/固定输入顺序选首个修复、新增或触及后仍重复的日志案例，完整候选保存在机器结果；不筛选正式输入。旧/新置信度均为该Forward对相应Token给出的概率。','']
    for c in d['cases'][:8]:
        edits='; '.join(f'pos{e["position"]}: ID{e["old"]}→{e["new"]} ({json.dumps(e.get("old_piece",""),ensure_ascii=False)}→{json.dumps(e.get("new_piece",""),ensure_ascii=False)}), p_old={e["old_confidence"]:.4f}, p_new={e["confidence"]:.4f}' for e in c['edits'][:6] if e['old_confidence'] is not None)
        lines.append(f'- {c["key"][0]} / {c["id"]} / {c["key"][1]} {c["key"][2]}，Block {c["block"]}、Forward {c["forward"]}、post={c["post_steps"]}：{edits}。')
    cycle_ids=set()
    for c in d.get('cycle_cases',[]):
        if c['condition'] not in {'on_t0.7_p16','on_t0.95_p8'} or (c['condition'],c['id']) in cycle_ids:continue
        cycle_ids.add((c['condition'],c['id']))
        changes='; '.join(f'pos{e["position"]}: {json.dumps(e.get("old_piece",""),ensure_ascii=False)}→{json.dumps(e.get("new_piece",""),ensure_ascii=False)}, p={e["confidence"]:.4f}' for e in c['edits'])
        lines+=['',f'状态回访案例：{c["condition"]} / {c["id"]} / {c["task"]}，Block {c["block"]}、Forward {c["forward"]}与Forward {c["previous_equal_forward"]}的完整输出前缀IDs相同（间隔{c["return_lag"]}次Forward），该步修改：{changes}。']
    lines+=['','**计算开销与解释边界：**每条轨迹保存对应原生及观察耗时，观察会触发CPU/GPU同步；不能将其视为部署吞吐。P3实际NFE不由steps固定。完整固定集的两阈值配对均可审计；On/Off实际预算不等时，仍仅作描述性配对，不将差异单独归因于编辑操作。','',
      '## P4-A：全扩散与块扩散对照','',
      '**配置：**固定COCO100、L128、B32/128、Steps_total32/128、Vanilla/Cache/CoTA++，seed0、temperature0，共12条件。沿用同一dLLM-Cache实现，不引入Block KV Cache。B128的6条件可复用P2既有正式100图结果；B32的6条件另建输出，不混入500图baseline。','',
      '**状态：**P4-C已完成；P4-A尚未启动新增生成，等待跨块观察器的GPU回放验收及空闲GPU。需从源码/运行轨迹核查跨块KV保留、刷新触发、prompt及已生成块的可见性；仅凭B值不能解释原因。新增记录Repeat Coverage、EOS、Distinct-2、实际NFE、每步提交数、刷新事件及其计数口径。','',
      '**已有源码证据：**当前发布采样器在块循环之前重置feature_cache，未在每个块开始时重置；Cache的prompt/gen分区依据原始prompt长度，之前完成的输出块仍属于gen区域。Cache类按跨Forward步计数执行25/7刷新。采样器每次将整段x_embeds传入模型，块长首先约束提交位置，不能直接等同于只看当前块的KV。上述位置已留源码指纹与片段；实际KV覆盖、mask可见范围及跨块刷新仍需P4-A运行轨迹核查。','', '## P4-B：CoTA++机制消融及固定状态反事实','',
      '**配置：**依P4-A结果优先研究L128/B128/Steps32；Cache、Cache+CTAR、Cache+DAR、Cache+CTEV、完整CoTA++。复用Cache和完整CoTA++既有同图输出，新消融独立记录，保持固定输入而非筛除不利样本。','',
      '**状态：**尚未执行。先核对首次重复前的完整Commit/Mask/Confidence、缓存年龄及刷新证据，再固定同一中间状态比较旧KV与全刷新，以及同步提交与顺序重新预测。两种反事实属于独立诊断干预，不冒充原生生成、固定预算对照或新解码算法；须保存/恢复KV、RNG和所有hook状态，原生复演逐ID/NFE通过后才启用。','',
      '**机制证据与下一步：**目前可直接审计Editing的活动块范围、实际触发次数及编辑回放结果；缓存陈旧、并行依赖冲突及交互仍为待证伪假说。0.95完整配对已完成，后续按“重复不在可编辑范围 / 范围内但未触发 / 已触及而仍重复”分层，结合P4-A/B运行证据检验具体机制；不能从汇总重复率单独选择新算法。','']
    if not complete:
        lines=[line.replace('完整固定集的两阈值配对均可审计；','未完成全部条件时，不给出两阈值总体结论；').replace('0.95完整On/Off主配对见上表，不能据局部振荡外推所有后处理无效。','0.95完整On/Off结论仍等待其余条件。').replace('**状态：**P4-C已完成；P4-A尚未启动新增生成，等待跨块观察器的GPU回放验收及空闲GPU。','**状态：**等待P4-C完整配对及模型/观察器验收，尚未启动新增生成。').replace('0.95完整配对已完成，后续按','0.95完整配对尚未完成，后续按') for line in lines]
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(lines));tmp.replace(path)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);a=ap.parse_args()
    root=a.project/'outputs/p3/mini21_compat_diagnostic';out=a.project/'outputs/p4/c'
    d=analyze(root,out);report(d,a.project/'reports/P4_MECHANISM_DIAGNOSIS.md')
    print(json.dumps({'conditions':{k:v['stats']['samples'] for k,v in d['conditions'].items()},'report':str(a.project/'reports/P4_MECHANISM_DIAGNOSIS.md')},ensure_ascii=False))
