"""Build a portable Markdown/images evidence package from saved results only."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/complete_report'


def load(relative):
    p = ROOT / relative
    return json.loads(p.read_text()) if p.exists() else None


def copy(relative, target):
    source = ROOT / relative
    if source.exists():
        p = OUT / target
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_stats = load('reports/budget100/statistics.json')
    controls = load('reports/controls22938/statistics.json')
    cross = load('reports/mini_multitask/statistics.json')
    cross_meta = load('results/mini_multitask/run_meta.json')
    validity = load('reports/validity_study/statistics.json')
    environment = load('reports/mini_environment/statistics.json')
    mini20 = load('reports/a800_mini20_gpu4/statistics.json')
    mini20_large = load('reports/a800_mini20_large/statistics.json')
    cross_complete = bool(cross and cross['status'] == 'complete')
    completed = sum(s['completed_n'] for d in main_stats.values() for s in d['budgets'].values())
    completed += sum(s['completed_n'] for d in controls.values() for s in d['conditions'].values())
    if cross:
        completed += sum(d[k]['completed_n'] for d in cross['tasks'].values() for k in ['0.7', '0.95'])
    if validity:completed += validity['new_observations_completed']
    planned=2356+(192 if validity else 0)
    all_complete=cross_complete and (not validity or (validity['status']=='complete' and validity['new_observations_completed']==192))
    if environment:all_complete=all_complete and environment['status']=='complete'
    if mini20:all_complete=all_complete and mini20['status']=='complete'
    if mini20_large:all_complete=all_complete and mini20_large['status']=='complete'
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M %Z')
    labels = {'llada': 'LLaDA-8B', 'llada_moe': 'LLaDA-MoE', 'llada21': 'LLaDA2.1-mini',
              'llada_v': 'LLaDA-V', 'lavida_llada': 'LaViDa-LLaDA'}
    lines = ['# dLLM / dVLM 重复生成现象研究：整合实验报告', '', f'生成时间：{now}。', '',
             f'已保存观察 **{completed}条**；基础计划主实验1500＋同环境补充600＋跨任务256＝2356条。'+('另有长度/有效性核查192条，合计计划2548条。' if validity else '')+'验证调用另计。', '',
             '**报告状态：'+('本轮全部观察完成。' if all_complete else '存在运行中、未同步或失败条件；相应位置标明状态，不计作已完成。')+'**', '',
             '## 1. 结论摘要', '',
             '在记录的原生生成配置下，纯文本dLLM和视觉dVLM均出现可见重复；Cache关闭时仍出现，所以Cache不是这些观察的必要条件。提高迭代预算显著减少相邻词重复，但高预算下文本模型仍可出现整句循环。', '',
             'Mini的mask阈值0.70→0.90略有改善，0.90→0.95基本持平。原生编辑关闭后Word SRR由17%升至23%，而最长重复段缩短，不能合并不同口径作单一优劣判定。尚未验证共同机制，不能将现象归因为Mask Prior、Attention Competition或Context Anchor。', '',
             '## 2. 实验设计与来源', '',
             'CoTA基础提交：`a3bd51181d2f524b90ea668401dee9de8682e034`。保留原实现、历史与License；不涉及训练、MoE专家分析、推理加速或E1–E3。所有权重使用现有本地副本。', '',
             '| 实验 | 模型与任务 | 固定样本 | 变量 | 计划观察 |',
             '|---|---|---|---|---:|',
             '| 主实验 | 三文本模型／两视觉模型 | WritingPrompts100／COCO val2014随机100图 | 非Mini总Steps32/64/128；Mini阈值0.70/0.90/0.95 | 1500 |',
             '| 同环境块长 | LLaDA故事生成，22938 | 同一WritingPrompts100 | B32/B128×Steps32/128 | 400 |',
             '| 原生编辑参数 | Mini故事生成，22938 | 同一WritingPrompts100 | mask阈值0.95；editing阈值0.5/1.0 | 200 |',
             '| 跨任务 | Mini问答、数学、代码、摘要，22648 GPU1 | 每任务32条，固定后跨阈值配对 | mask阈值0.70/0.95 | 256 |', '',
             '公共条件：生成长度128、batch1、seed0、temperature0；主实验与Mini采用B32。Cache、CoTA/CoTA++及其他外部修复关闭。Mini原生编辑与EOS保留；编辑关闭仅为明确单列的原生参数消融。', '',
             '非Mini的总Steps32/64/128，在B32的四个输出块上各为8/16/32步；实测Forward与预算一致。Mini不使用固定Steps控制循环，阈值不能等同固定步数，其Forward包含原生动态生成及编辑计算。', '',
             '### 数据固定方式', '',
             'WritingPrompts来自测试集镜像revision `35f0aa359452ba8147b34d925684fccee26679cc`：15138行中去重得到5477个非空提示，再以seed20261030抽100；不输入参考故事。文本文件SHA256为`30106274b6bfd0fb6d3c6cd3c01cd0a0173f82735c7eeb4a1b82394f0eab0b3d`。', '',
             'COCO val2014按图像ID排序后，以同一抽样seed独立随机取100图，逐图SHA与尺寸在生成前核验。视觉Prompt为“Please describe the image in detail.”，没有使用按Cache重复筛选的诊断集。', '',
             '跨任务沿用已冻结文件：NQ-open validation问答、GSM8K test数学、MBPP本地task_id 11..510候选池代码、XSum本地dev摘要，各32条；仅按输入有效性/去重预筛选，摘要完整文章上限6000字符，不截断原文。参考答案/代码/摘要不传给模型。它们是自定义小子集，不是完整官方benchmark成绩。输入SHA256为`151ea0d3c78eb409ce8fad33aa207d0bdd920e6bb6df7af7327d3e0a1bf2e347`。', '',
             '## 3. 验证与指标口径', '',
             '每条件先比较同一原生生成函数直接调用与观测接入后的Token IDs及提示Token IDs，并检查同seed重复；可读性门槛通过才进入观察。此为接入等价检查，不能替代独立官方环境的数值复现。Forward观测同时检查缓存输入/输出。', '',
             '复用CoTA重复指标：ARR反映相邻重复强度，SRR为检出该类重复的输出比例，MRL为最长重复段；同时报告Distinct-1/2、seq_rep4和精确整句重复候选。Word按项目保存的空白分词口径保留标点，Token按各自Tokenizer独立计算，不跨Tokenizer混池。EOS尾部不计正文重复；布局Token保留/排除的派生口径同时留在JSON中。', '',
             '主要表的可分析分母排除启发式拒答与结构性无效，原始完成样本统计另存，避免把空输出/拒答解释为无重复改善。启发式并非语义质量金标准。提前EOS指终止早于请求最后一格，不一定代表实际Forward提前结束。', '',
             '正常数字、代码括号/缩进/标识符和数学表达式可触发Token重复，不自动认作退化，也不据此删改原CoTA指标。Word ARR=0不排除短语或整句循环。', '',
             '## 4. 主实验：Word级结果', '',
             '| 模型 | Steps/阈值 | 完成 | 可分析n | ARR | SRR | Distinct1 | Distinct2 | seq_rep4 | 有效Token均值 | Forward均值 | 拒答/无效 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    if cross_complete:
        i=lines.index('## 2. 实验设计与来源')
        lines[i:i]=['新增跨任务结果显示重复并非只出现在故事生成：问答、数学、代码、摘要均有指标信号与可见案例。阈值升高时问答略降、数学持平、代码上升；没有一致单调改善。代码截断及摘要偏离任务的限制详见第6节，不据此作能力排名或完整语义退化率判断。', '']
    if environment:
        environment_note = ('**Mini接入核查已完成：配置声明版本存在导入不兼容；同题GPU干预显示遮罩语义实质影响循环强度，但未消除错误与所有重复。历史Mini结果只适用于已记录的本地配置，不能无条件归因为模型内在能力或统一机制。详见第10b节。**'
                            if environment['status']=='complete' else '**Mini接入语义正在复核：CPU检查发现原生0/1注意力遮罩未实现硬屏蔽；配置声明的Transformers4.57.1也无法直接导入当前本地模型源码。GPU同题对照结果见第10b节。在复核完成前，不把Mini历史异常无条件解释为模型内在机制或总体能力。**')
        lines[4:4]=[f"另有独立环境诊断：已保存{environment['completed_diagnostic_outputs']}/48条固定题输出、{environment['completed_total_calls']}/52次含复核调用。这些是诊断控制，不与2548条既有观察混池。", '',
                    environment_note, '']
    if mini20:
        lines[4:4]=[f"另有A800-80G Mini2.0固定题诊断：{mini20['completed_diagnostics']}/32条输出、{mini20['completed_calls']}/36次含验证调用。按用户要求不测时延；与旧2548观察及Mini2.1的48条诊断分别计数，不作跨环境能力排名。", '']
    if mini20_large:
        lines[4:4]=[f"另有Mini2.0大样本独立实验：228个固定输入、两后端，已保存{mini20_large['completed_observations']}/456条观察，含验证{mini20_large['completed_calls']}/484次调用；状态{mini20_large['status']}。不测时延，不与上述历史观察混池。详见第10d节。", '']
    for model, d in main_stats.items():
        for budget, s in d['budgets'].items():
            a = s['analyzable_statistics']; w = a['word_level']
            lines.append(f"| {labels[model]} | {budget} | {s['completed_n']}/100 | {s['analyzable_n']} | {w['ARR_mean_pct']:.2f}% | {w['SRR']:.1%} | {w['distinct_1_mean']:.3f} | {w['distinct_2_mean']:.3f} | {w['seq_rep_4_mean']:.3f} | {a['effective_token_length_mean']:.2f} | {s['actual_forwards_mean']:.2f} | {s['refusal_heuristic_n']}/{s['invalid_n']} |")
    lines += ['', '![主实验相邻重复与步数](images/main_steps_repetition.png)', '',
              '![Distinct2与步数](images/main_steps_distinct2.png)', '',
              '![输出长度和Forward](images/main_steps_length_forward.png)', '',
              '![Mini阈值对照](images/main_mini_threshold.png)', '',
              '### 高预算残余：不能只看Word相邻重复', '',
              '| 模型 | 最高预算 | 可分析n | Token ARR | Token SRR | Token MRL最大值 | Word SRR | 整句重复候选率 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model, d in main_stats.items():
        k = max(d['budgets'], key=float); s=d['budgets'][k]; a=s['analyzable_statistics'];t=a['token_level']
        lines.append(f"| {labels[model]} | {k} | {s['analyzable_n']} | {t['ARR_mean_pct']:.2f}% | {t['SRR']:.1%} | {t['MRL_max']:.0f} | {a['word_level']['SRR']:.1%} | {a['sentence_repeat_sample_rate']:.1%} |")
    lines += ['', 'MoE拒答率55%–56%，其低重复率不能当作任务成功。部分Token残余来自200、2077、15000、007等正常数字。Mini0.90→0.95有99/100条raw IDs完全相同、总Forward增加50；不是重复消失证据。', '',
              '## 5. 同环境块长与原生编辑对照', '']
    control_md=(ROOT/'reports/controls22938/MATCHED_CONTROLS_REPORT.md').read_text()
    table=control_md.split('| 对照 |',1)[1].split('## 配对与状态',1)[0]
    lines += ['| 对照 |'+table.strip(), '',
              'LLaDA低步数B128的Word SRR较低，但有22条结构性无效，可分析长度更短；不能据此认定B128更好。70条双方均可分析的低预算配对中26条相邻重复消失、5条新增，同时平均长度减少16.63 Token。128步时两种块长仍有整句重复候选。', '',
              'Mini关闭原生编辑后SRR由17%升至23%，2条重复消失、8条新增；平均Forward77.57→76.09，有效长度52.20→52.71。MRL最大值28→8、seq_rep4均值0.087→0.079，说明频率和严重度可能走向不同；本批不支持“关闭编辑消除重复”。', '',
              '![LLaDA同环境块长对照](images/controls_llada_block_control.png)', '',
              '![Mini原生编辑对照](images/controls_mini_editing_control.png)', '',
              '## 6. Mini跨任务实验', '']
    if cross:
        if cross_complete:
            lines += ['跨任务Word SRR：问答3/32→2/32，数学5/32→5/32，代码4/32→13/32，摘要5/30→6/30。提高阈值没有带来统一单调改善。代码多数输出达到长度上限，摘要每档2条立即EOS且部分偏离任务，必须保留这些质量限制。', '']
        text=(ROOT/'reports/mini_multitask/MINI_MULTITASK_REPORT.md').read_text()
        lines += [('### '+line[3:]) if line.startswith('## ') else line for line in text.splitlines()[1:]]
        for p in sorted((ROOT/'reports/mini_multitask/figures').glob('*.png')):
            name='multitask_'+p.name;copy(str(p.relative_to(ROOT)), 'images/'+name)
            copy(str(p.with_suffix('.pdf').relative_to(ROOT)), 'images/'+Path(name).with_suffix('.pdf').name)
            lines += ['', f'![跨任务结果图](images/{name})']
    else:
        lines += ['**未完成/尚未同步，结果N/A。** 本轮已绑定22648 GPU1，源数据和阈值对照不变；只改物理设备绑定及使用22648既有隔离环境。不把此前故事生成结果充当问答/数学结果。']
        if cross_meta:lines += ['', f"当前保存状态：{cross_meta['status']}，调用记录{cross_meta['rows_completed']}条（含验证）。"]
    lines += ['', '## 7. 原文与失败模式', '',
              '案例只用于解释已固定样本的结果，按指标排序展示不改变样本分母；不能用挑出的案例估计总体发生率。', '']
    cases=load('reports/budget100/all_observation_cases.json')
    for model in labels:
        rr=[r for r in cases if r['model']==model and r['content_valid'] and not r['refusal_heuristic']]
        # Highest native budget only; condition metadata varies in historical files.
        high=[r for r in rr if r.get('generation',{}).get('threshold',r.get('generation',{}).get('steps')) in [.95,128]]
        chosen=sorted(high or rr,key=lambda r:r['word_level']['seq_rep_4'],reverse=True)[:1]
        for r in chosen:lines += [f"### {labels[model]}：{r['id']}", '', '> '+r['text'][:1200].replace('\n','\n> '), '']
    lines += ['## 8. 环境、接入兼容与失败证据', '',
              '22648：既有lkd的PyTorch2.5.1+cu121、Transformers4.46.3；Mini独立.envs/text_llada21使用Transformers5.0.0、Accelerate1.12.0。22938：PyTorch2.4.0+cu121，Mini独立环境使用同一Transformers/Accelerate版本。跨服务器结果不合并为严格匹配实验。', '',
              'Mini本地源码依赖的双向mask函数在4.57.1/4.57.6缺失；5.0中关键字改名，项目层翻译inputs_embeds→input_embeds，CPU验证mask张量完全相同。Tokenizer返回BatchEncoding时提取input_ids，CPU验证与原生Tensor输出一致。权重及原生解码源码未改。', '',
              '早期Mini B128/L64及L128原生验证仅输出EOS，虽接入等价但质量门槛失败，未进入普通观察，不记为无重复成功。块边界锚定提示＋输出起点，不能擅自当作与LLaDA同一Full-suffix调度。', '',
              '已保留旧中断、恢复和额外验证；22938 LLaDA曾因其他GPU进程而保护退出，恢复仅补未完成样本；不重复成功观察、不杀其他进程。主实验38项CPU测试、补充对照40项及本轮2项CPU测试和完整128提示Tokenizer检查通过。缩小CPU模型不计作完整checkpoint推理证据。', '',
              '## 9. 结论边界与后续建议', '',
              '本报告支持存在性及预算关联，不支持统一因果机制、模型总体排名或“高预算彻底消除重复”。高置信度不等于已证明迭代充分。单seed、长度128和有限任务样本限制外推。0/n只能称本批未检出；二项假设下单侧95%上界为1−0.05^(1/n)，0/100约2.95%，0/32约8.94%。', '',
              '数学/代码可能被长度128截断，短回答也有较少重复机会；不把无重复直接当作答案正确、代码可执行或摘要忠实。未执行生成代码，不虚报准确率或通过率。', '',
              '本轮结束后不自动开展新实验。若后续扩大，建议预声明多个seed/长度及独立样本，并先解释MoE拒答及Mini B128立即EOS，再做机制干预。', '',
              '## 10. 可复核附件', '',
              '本文件与images/同目录结构即可离线阅读。data/保留原始保存统计与配置/清单；sources/保留分项报告及历史小样本报告，历史状态以本整合报告为准。manifest.json记录包内文件SHA256。未打包任何模型权重。']
    if validity:
        text=(ROOT/'reports/validity_study/VALIDITY_REPORT.md').read_text()
        lines+=['','## 10a. 长度与任务有效性独立核查','']
        lines += [('### '+line[3:]) if line.startswith('## ') else line for line in text.splitlines()[1:]]
        for p in sorted((ROOT/'reports/validity_study/figures').glob('*.png')):
            name='validity_'+p.name;copy(str(p.relative_to(ROOT)),'images/'+name)
            copy(str(p.with_suffix('.pdf').relative_to(ROOT)),'images/'+Path(name).with_suffix('.pdf').name)
            lines += ['',f'![长度与有效性核查](images/{name})']
    if environment:
        text=(ROOT/'reports/mini_environment/MINI_ENVIRONMENT_REPORT.md').read_text()
        lines+=['','## 10b. Mini依赖与接入独立诊断','']
        text=re.sub(r'!\[([^\]]*)\]\(figures/([^)]+)\)',r'![\1](images/environment_\2)',text)
        lines += [('### '+line[3:]) if line.startswith('## ') else line for line in text.splitlines()[1:]]
        for p in sorted((ROOT/'reports/mini_environment/figures').glob('*')):
            if p.suffix in ['.png','.pdf']:copy(str(p.relative_to(ROOT)),'images/environment_'+p.name)
    if mini20:
        text=(ROOT/'reports/a800_mini20_gpu4/MINI20_A800_REPORT.md').read_text()
        text=re.sub(r'!\[([^\]]*)\]\(figures/([^)]+)\)',r'![\1](images/mini20_a800_\2)',text)
        lines += ['', '## 10c. A800-80G Mini2.0原生后端诊断', '']
        lines += [('### '+line[3:]) if line.startswith('## ') else line for line in text.splitlines()[1:]]
        for p in (ROOT/'reports/a800_mini20_gpu4/figures').glob('*'):
            if p.suffix in ['.png','.pdf']:copy(str(p.relative_to(ROOT)),'images/mini20_a800_'+p.name)
    reservation=load('reports/mini_environment/reservation_after_study.json') or load('reports/validity_study/reservation_after_study.json') or load('reports/mini_multitask/reservation_after_study.json')
    if mini20_large:
        text=(ROOT/'reports/a800_mini20_large/MINI20_LARGE_REPORT.md').read_text()
        text=re.sub(r'!\[([^\]]*)\]\(figures/([^)]+)\)',r'![\1](images/mini20_large_\2)',text)
        lines += ['', '## 10d. Mini2.0大样本独立实验', '']
        lines += [('### '+line[3:]) if line.startswith('## ') else ('#### '+line[4:]) if line.startswith('### ') else line for line in text.splitlines()[1:]]
        for p in (ROOT/'reports/a800_mini20_large/figures').glob('*'):
            if p.suffix in ['.png','.pdf']:copy(str(p.relative_to(ROOT)),'images/mini20_large_'+p.name)
    if reservation:
        lines += ['', '## 11. 测评结束后的资源交接', '']
        if mini20:lines += ['以下占卡记录属于22648上一阶段，不能用于判断A800-80G当前资源。A800的Mini2.0只运行自己的推理进程，本轮未授权也未部署新的占卡程序。', '']
        if reservation['status']=='user_script_launched':
            lines += [f"所有研究推理和本地报告完成后，按用户授权启动原始GPU0程序。主PID `{reservation['holder_pid']}`，仅GPU0，参数24小时、target-mem0.82、pause-count0；没有占GPU1。实际显存会包含计算工作区和驱动开销。", '',
                      f"启动UTC：{reservation['started_at_utc']}；计划结束UTC：{reservation['planned_end_utc']}。释放命令：`{reservation['release_command']}`（父进程清理其worker）。这属于用户资源占用程序，不是研究测评。"]
        elif reservation['status'] in ['stopped_for_validity_study','stopped_for_mini_environment']:
            lines += ['GPU0此前的占卡已按用户新核查授权停止，父进程自行清理worker；未停止他人任务。本核查完成后再核实资源并恢复原程序，另保存交接记录。']
        else:
            lines += [f"占卡未启动：{reservation.get('reason',reservation['status'])}。未终止他人进程，未进行抢卡轮询。"]
    for name in ['steps_repetition','steps_distinct2','steps_length_forward','mini_threshold']:
        for ext in ['png','pdf']:copy(f'reports/budget100/figures/{name}.{ext}', f'images/main_{name}.{ext}')
    for name in ['llada_block_control','mini_editing_control']:
        for ext in ['png','pdf']:copy(f'reports/controls22938/figures/{name}.{ext}', f'images/controls_{name}.{ext}')
    for folder in ['budget100','controls22938','mini_multitask','validity_study','mini_environment','a800_mini20_gpu4','a800_mini20_large']:
        for name in ['statistics.json','statistics.csv','threshold_saturation_audit.json']:
            copy(f'reports/{folder}/{name}',f'data/{folder}_{name}')
    for path in [ROOT/'data/our_study/budget100',ROOT/'data/our_study/mini_multitask',ROOT/'data/our_study/validity_study',ROOT/'data/our_study/mini_environment']:
        if path.exists():
            for p in path.glob('*.json*'):copy(str(p.relative_to(ROOT)), f'data/{path.name}/{p.name}')
    for p in (ROOT/'configs/our_study').glob('*budget100*.json'):copy(str(p.relative_to(ROOT)),f'data/configs/{p.name}')
    copy('configs/our_study/mini_multitask_server22648.json','data/configs/mini_multitask_server22648.json')
    copy('results/mini_multitask/run_meta.json','data/mini_multitask_run_meta.json')
    copy('reports/mini_multitask/reservation_after_study.json','data/reservation_after_study.json')
    copy('reports/validity_study/reservation_after_study.json','data/reservation_after_study.json')
    copy('reports/mini_environment/reservation_after_study.json','data/reservation_after_study.json')
    for name in ['cpu_current/audit.json','cpu_current_retry1/audit.json','cpu_declared4571/audit.json','own_reservation_handoff.json','pipeline_status.json','postflight_checks.json']:
        copy('reports/mini_environment/'+name,'data/environment_'+name.replace('/','_'))
    for p in (ROOT/'configs/our_study').glob('validity_study*.json'):copy(str(p.relative_to(ROOT)),'data/configs/'+p.name)
    for p in (ROOT/'configs/our_study').glob('a800_mini20*.json'):copy(str(p.relative_to(ROOT)),'data/configs/'+p.name)
    for condition in ['official_auto','native_eager']:
        copy('results/a800_mini20_gpu4/'+condition+'/run_meta.json','data/a800_mini20_'+condition+'_run_meta.json')
    copy('reports/a800_mini20_gpu4/pipeline_status.json','data/a800_mini20_pipeline_status.json')
    copy('reports/a800_mini20_gpu4/postflight_checks.json','data/a800_mini20_postflight_checks.json')
    for dataset in ['writingprompts100','multitask128']:
        for condition in ['official_auto','native_eager']:
            copy(f'results/a800_mini20_large/{dataset}/{condition}/run_meta.json',f'data/mini20_large_{dataset}_{condition}_run_meta.json')
    copy('reports/a800_mini20_large/pipeline_status.json','data/mini20_large_pipeline_status.json')
    copy('reports/a800_mini20_large/postflight_checks.json','data/mini20_large_postflight_checks.json')
    for path in ['reports/a800_mini20_large/MINI20_LARGE_REPORT.md','reports/a800_migration/MINI20_LARGE_PLAN.md']:
        copy(path,'sources/'+Path(path).name)
    for name in ['input_syntax_audit.json','moe_template_audit.json','own_reservation_handoff.json','pipeline_gpu0_status.json']:
        copy('reports/validity_study/'+name,'data/validity_'+name)
    for name in ['cpu_tests_server22648.log','readiness_server22648.json']:
        copy('reports/mini_multitask/'+name,'data/'+name)
    for path in ['reports/E0_FINAL_SUMMARY.md','reports/THREE_MODEL_BLOCK_REPETITION_REPORT.md',
                 'reports/budget100/BUDGET100_REPORT.md','reports/controls22938/MATCHED_CONTROLS_REPORT.md',
                 'reports/mini_multitask/MINI_MULTITASK_REPORT.md','reports/MINI_MULTITASK_PLAN.md']:
        copy(path,'sources/'+Path(path).name)
    for path in ['reports/validity_study/VALIDITY_REPORT.md','reports/VALIDITY_STUDY_PLAN.md','reports/validity_study/GPU0_AMENDMENT.md']:
        copy(path,'sources/'+Path(path).name)
    for path in ['reports/mini_environment/MINI_ENVIRONMENT_REPORT.md','reports/MINI_ENVIRONMENT_PLAN.md','reports/NEXT_CACHE_MECHANISM_PLAN.md']:
        copy(path,'sources/'+Path(path).name)
    for p in (ROOT/'reports/mini_environment/figures').glob('*'):
        if p.suffix in ['.png','.pdf']:copy(str(p.relative_to(ROOT)),'sources/figures/'+p.name)
    for path in ['reports/a800_mini20_gpu4/MINI20_A800_REPORT.md','reports/a800_migration/A800_TWO_MINI_PLAN.md','reports/a800_migration/MINI20_SHARED_GPU_AMENDMENT.md']:
        copy(path,'sources/'+Path(path).name)
    for p in (ROOT/'reports/a800_mini20_gpu4/figures').glob('*'):
        if p.suffix in ['.png','.pdf']:copy(str(p.relative_to(ROOT)),'sources/figures/'+p.name)
    # Keep appendix figures portable too, without rewriting archived claims.
    for name in ['steps_repetition','steps_distinct2','steps_effective_length','block32_native_overview']:
        for ext in ['png','pdf']:
            copy(f'reports/server22648/figures/{name}.{ext}',f'sources/server22648/figures/{name}.{ext}')
    for source, prefix in [('budget100','main'),('controls22938','controls')]:
        for p in (ROOT/'reports'/source/'figures').glob('*'):
            if p.is_file():copy(str(p.relative_to(ROOT)),f'sources/figures/{p.name}')
    clarification=ROOT/'reports/method_notes/CONFIG_AND_METRICS.md'
    if clarification.exists():
        lines += ['', '## 12. 配置、解码与指标澄清', '', clarification.read_text()]
        copy(str(clarification.relative_to(ROOT)), 'sources/CONFIG_AND_METRICS.md')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    broken=[]
    for path in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',(OUT/'REPORT.md').read_text()):
        if not (OUT/path).is_file():broken.append(path)
    if broken:raise RuntimeError('Missing figure files: '+str(broken))
    from simplify_complete_report import simplify
    simplify(OUT)
    files={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}
    (OUT/'manifest.json').write_text(json.dumps(dict(generated_at=now,completed_observations=completed,planned_observations=planned,cross_task_complete=cross_complete,all_complete=all_complete,validity_status=validity['status'] if validity else 'not_included',environment_status=environment['status'] if environment else 'not_included',environment_diagnostic_completed=environment['completed_diagnostic_outputs'] if environment else 0,mini20_a800_status=mini20['status'] if mini20 else 'not_included',mini20_a800_diagnostics_completed=mini20['completed_diagnostics'] if mini20 else 0,mini20_large_status=mini20_large['status'] if mini20_large else 'not_included',mini20_large_observations_completed=mini20_large['completed_observations'] if mini20_large else 0,mini20_large_observations_planned=456 if mini20_large else 0,files=files),ensure_ascii=False,indent=2)+'\n')
    archive=ROOT/'reports/dLLM-dVLM-Phenomena-report.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,Path('complete_report')/p.relative_to(OUT))
    print(json.dumps({'report':str(OUT/'REPORT.md'),'archive':str(archive),'observations':completed,'cross_task_complete':cross_complete,'files':len(files)},ensure_ascii=False))


if __name__=='__main__':
    main()
