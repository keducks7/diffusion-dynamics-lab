"""Render the audited E1/P5-V evidence and the staged follow-up."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import csv
import gzip
import json
from pathlib import Path
import platform
from e1 import HERE, ROOT, TOKENIZER, REFS, BACKUP, P2, SEED, content_metrics, dump, read, sha, spans
from scan_coco500 import word_sources
import tokenizers
import PIL

METHODS=['Vanilla','Cache','CoTA','CoTA++','Cache_AdjacentBan','Cache_WordAdjacentBan']
METRICS=['R1','R2','R3','Sentence','Word','Punctuation']


def load_csv(name):
    with (HERE/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def table(rows, prefix):
    out=[f'| 方法 | {prefix} | 样本 | R1 | R2 | R3 | Sentence | Word | Punctuation |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        config=row['steps'] if prefix=='Steps' else f"{row['length']}/{row['block']}/{row['steps']}"
        out.append('| '+' | '.join([row['method'],str(config),str(row['n']),
                    *(f"{row[k]}/{row['n']}" for k in METRICS)])+' |')
    return '\n'.join(out)


def p5_table():
    effects=load_csv('p5v_taxonomy_effects.csv')
    out=['|额外 Forward|Real 分支|S 消失 / 新增|W 消失 / 新增|P 消失 / 新增|',
         '|---:|---|---|---|---|']
    arms=['No Repair','Extra Denoising','Random Remask','Low-confidence Remask','Repetition-aware Remask']
    for budget in [4,8]:
        for arm in arms:
            results=[]
            for kind in 'SWP':
                rows=[r for r in effects if int(r['budget'])==budget and r['type']==kind and r['arm']==arm]
                assert len(rows)==6
                n,i,m,j=(sum(int(row[k]) for row in rows) for k in
                    ['global_cleared','original_positive','new_positive','original_negative'])
                results.append(f'{n}/{i} · {m}/{j}')
            out.append(f'|{budget}|{arm}|'+'|'.join(results)+'|')
    return '\n'.join(out)


def visual_table():
    all_pairs=load_csv('e3_visual_pairs.csv')
    out=['|Real 对照|额外 Forward|最终 IDs 改变|S 仅 Real / 仅对照|W 仅 Real / 仅对照|P 仅 Real / 仅对照|',
         '|---|---:|---:|---:|---:|---:|']
    for view in ['Blank Image','Mismatched Image']:
        for budget in [4,8]:
            rows=[r for r in all_pairs if r['view']==view and int(r['budget'])==budget]
            assert len(rows)==600
            different=sum(r['output_ids_differ']=='True' for r in rows)
            content=[]
            for kind in 'SWP':
                a=sum(kind in r['real_types'] and kind not in r['control_types'] for r in rows)
                b=sum(kind not in r['real_types'] and kind in r['control_types'] for r in rows)
                content.append(f'{a}/{len(rows)} · {b}/{len(rows)}')
            out.append(f'|{view}|{budget}|{different}/{len(rows)}|'+'|'.join(content)+'|')
    return '\n'.join(out)


def code_fragment(text):
    return '`' + text.replace('\n', r'\n') + '`'


def original_examples():
    cases={row['case_id']:row for row in map(json.loads,(HERE/'e1_cases.jsonl').read_text().splitlines())}
    tower=cases['Vanilla_S32_022']
    cake=cases['CoTA++_S32_000']
    punctuation=cases['Vanilla_S32_093']
    sentence=next(event for event in tower['events'] if event['type']=='S')
    word=next(event for event in cake['events'] if event['kind']=='R1')
    line_breaks=next(event for event in punctuation['events'] if event['type']=='P')
    phrase_row=json.loads((P2/'CoTA++_S32/native/outputs.jsonl').read_text().splitlines()[18])
    phrase=next(event for event in spans(phrase_row['text']) if event['kind']=='R2' and event['words']==['black','cow'])
    phrase_text=phrase_row['text'][phrase['char_spans'][0][0]:phrase['char_spans'][-1][1]]
    old_ban=json.loads((HERE/'sources/coco500/L512_Cache_AdjacentBan.jsonl').read_text().splitlines()[0])
    assert 'The The image' in old_ban['text'] and content_metrics(old_ban['text'])['R1']
    assert all(x!=y for x,y in zip(old_ban['ids'],old_ban['ids'][1:]))
    _,_,raw,_=next(item for item in word_sources() if item[0]==512)
    strict=json.loads(raw.splitlines()[1]); strict_events=spans(strict['text'])
    assert not content_metrics(strict['text'])['R1']
    strict_s=next(event for event in strict_events if event['type']=='S')
    strict_p=next(event for event in strict_events if event['type']=='P')
    return f"""### 原始输出示例

以下为便于解释指标而选的案例。字符和 Token 位置均从 0 开始，字符区间右端不含。片段中的 `\\n` 表示原文换行。

| 数据与案例 | 保存片段 | 判定 |
|---|---|---|
| COCO100 Vanilla S32，图 {tower['image_id']} | {code_fragment(sentence['first_text'])} 隔一句后写成 {code_fragment(sentence['later_text'])} | S。大小写归一后是同一句，首次和第二次字符区间分别为 {sentence['first_chars']}、{sentence['later_chars']}。 |
| COCO100 CoTA++ S32，图 {cake['image_id']} | {code_fragment(word['first_text']+' '+word['later_text'])} | W / R1。重复的是对象名词，第二个词对应 Token 位置 {word['later_legal_positions']}。 |
| COCO100 CoTA++ S32，图 24480 | {code_fragment(phrase_text)} | W / R2。周期为两个词，两个 `cow` 之间隔着 `black`。 |
| COCO100 Vanilla S32，图 {punctuation['image_id']} | {code_fragment(line_breaks['matched_text'])} | P。三个连续换行在排版层面计数，该图另有独立的 W 标记。 |
| COCO500 L512 原始 Token 限制，图 1779 | `The The image` | 两个 `The` 被词级 R1 捕捉。该输出相邻原始 Token ID 相同的次数为 0。 |
| COCO500 L512 严格词级限制，图 2191 | {code_fragment(strict_s['first_text'])} 在后文再次出现，另有 {code_fragment(strict_p['matched_text'])} | 同一输出的 R1 为 0，同时标为 S 和 P。 |

已入选面板的 COCO100 案例可在 [图文审阅面板](e1_review.html) 查看原图和完整描述。COCO500 的样本行可按图 ID 在 [全量分类表](e1_coco500_taxonomy.csv) 查找。"""


def repair_examples():
    def branch(condition,index):
        file=HERE/'sources/p5v/n100'/condition/f'attempt1/{index:03d}.json.gz'
        with gzip.open(file,'rt') as stream:
            row=json.load(stream)
        return next(record for record in row['records'] if record['visual_condition']=='Real Image'
                    and record['extra_nfe']==4 and record['arm']=='Repetition-aware Remask')

    tower=branch('Vanilla_S32',22)
    layout=branch('Vanilla_S64',95)
    camper=branch('CoTA++_S64',32)
    samples=[(tower,'windows on the the side','windows on the left side',{'S','W'},{'S'}),
             (layout,'striking contrast.\n\n\nAdjacent','striking contrast. \n\nAdjacent',{'P'},set()),
             (camper,'The,,, the, and the,','The, and and the, and the,',{'P'},{'W'})]
    for record,before,after,before_types,after_types in samples:
        assert len(record['positions'])==8
        assert before in record['metrics_before']['text'] and after in record['metrics_after']['text']
        assert {e['type'] for e in spans(record['metrics_before']['text'])}-{None}==before_types
        assert {e['type'] for e in spans(record['metrics_after']['text'])}-{None}==after_types
    out=['### 真实图修复前后示例','',
        '以下均为已保存的真实图、8 个 Mask、额外 4 次 Forward 分支。表中只摘录有关片段。','',
        '| 样本 | 原文 → 修复后 | 全文判定 |','|---|---|---|']
    labels=[('Vanilla S32，图 29125','W 转阴，S 保留。重复句开头只改变了大小写。'),
            ('Vanilla S64，图 103306','P 转阴。连续换行从三个减为两个。'),
            ('CoTA++ S64，图 40686','P 转阴，同时新增 W。逗号重复消失，出现了相邻词 `and and`。')]
    for (_,before,after,_,_),(label,interpretation) in zip(samples,labels):
        out.append(f'| {label} | {code_fragment(before)} → {code_fragment(after)} | {interpretation} |')
    out += ['',f'图 29125 的 {tower["unchanged_selected_tokens"]}/8 个遮盖位置补回了原 ID。这个例子同时出现了局部重复消失与整句循环保留，涉及的 8 个位置属于同一个修复分支。']
    return '\n'.join(out)


def visual_examples():
    table_rows=load_csv('e3_visual_pairs.csv')
    lines=['### 真实图与黑图的配对示例','',
        '两例均固定各自的原始状态与 8 个遮盖位置，使用额外 4 次 Forward。','',
        '| 样本 | 真实图 | 黑图 | W 变化 |','|---|---|---|---|']
    for case, label,real,blank,real_w,blank_w in [
        ('Vanilla_S64_049','Vanilla S64，图 59000','another is is closer','another one is closer',True,False),
        ('CoTA++_S64_051','CoTA++ S64，图 62518','along a track ahead','along a track track',False,True),
    ]:
        row=next(r for r in table_rows if r['case_id']==case and r['budget']=='4' and r['view']=='Blank Image')
        assert int(row['mask_k'])==8 and real in row['real_text'] and blank in row['control_text']
        assert ('W' in row['real_types'])==real_w and ('W' in row['control_types'])==blank_w
        result='仅真实图保留 W' if real_w else '仅黑图保留 W'
        lines.append(f'| {label} | {code_fragment(real)} | {code_fragment(blank)} | {result} |')
    lines += ['', '同一位置改换视觉输入后，有的样本在真实图下保留重复，有的在黑图下保留重复。两例只反映词面重复标签，视觉事实仍需对照原图审阅。逐状态记录见 [历史视觉配对表](e3_visual_pairs.csv)。']
    return '\n'.join(lines)


def main():
    a=read(HERE/'e1_audit.json')
    b=read(HERE/'e1_coco500_audit.json')
    p=read(HERE/'p5v_audit.json')
    q=read(HERE/'quality_review.json')
    e2=read(HERE/'followup_plan.json')
    images=read(HERE/'sources/images/source_manifest.json')
    archived_meta=read(ROOT/'reports/resource_changes/server22372_20261111/model_sha_manifest.json')
    meta_dir=BACKUP/'models/LLaDA-V'
    model_files=[r for r in archived_meta['files'] if r['model'] in ['LLaDA-V','siglip2-so400m-patch14-384']
                 and r['name']!='download_verified.json']
    assert sha((HERE/'e1_cases.jsonl').read_bytes())==a['panel_sha256']
    assert len(images)==101 and sum(z['n'] for z in a['counts'])==600
    assert p['states']==600 and p['archived_visual_pairs']==2400 and b['samples']==9000
    rows100=load_csv('e1_summary.csv')
    rows500=sorted(load_csv('e1_coco500_summary.csv'),key=lambda r:(int(r['length']),METHODS.index(r['method'])))
    mapped=['|条件|全文 IDs 回环|S 可映射 / 阳性|W 可映射 / 阳性|P 可映射 / 阳性|',
            '|---|---:|---:|---:|---:|']
    by_cond={r['condition']:r for r in rows100}
    for group in a['mapped_cohorts']:
        name=group['condition']
        rates=[f"{group['types'][k]['mapped_later']}/{group['types'][k]['positive']}" if group['types'][k]['positive'] else '—'
               for k in 'SWP']
        mapped.append(f"|{name}|{by_cond[name]['roundtrip_exact']}/100|"+'|'.join(rates)+'|')
    text=f"""# LLaDA-V 已提交重复结构的离线诊断

**已完成两套 E1 统计。** COCO100 的 6 组 600 条已逐条核对原始状态，COCO500 的 15 组复现及 3 组附加词级限制基线共 9,000 条已用相同口径扫描。P5-V 的 600 个保存状态、8,400 个分支已复核。新 E2/E3 GPU 调用为 0。

## E1 · 两套数据的全量结果

### COCO100：固定 P2 原始输出

L128、B128，原始提示词为 `Please describe the image in detail.`。同一 100 张图在六个条件重复出现。

{table(rows100,'Steps')}

### COCO500：固定 final500 复现

每组使用同一 500 张图，`L=B=Steps`。前五种方法是原复现，`Cache_WordAdjacentBan` 为后来完成的补充基线。两张表分别使用各自分母。

{table(rows500,'L/B/Steps')}

### 现象与解释

- COCO100 中 S、W、P 分别为 {a['totals']['Sentence']}/600、{a['totals']['Word']}/600、{a['totals']['Punctuation']}/600。S 中有 {a['totals']['sentence_adjacent']} 条含相邻句重复，有 {a['totals']['sentence_intervening']} 条含间隔句循环。两者允许出现在同一输出。CoTA++ S32 的标点标记为 29/100，Vanilla S32 为 4/100。
- COCO500 的 L512 下，Vanilla 的 R1 为 1/500、S 为 280/500，CoTA++ 为 12/500 和 194/500。长生成中的整句循环与相邻词的发生率可以明显分离。
- 两种相邻限制在 L512 下表现不同。Cache、Cache_AdjacentBan、Cache_WordAdjacentBan 的 R1 为 486/500、107/500、0/500，R3 为 220/500、357/500、258/500，P 为 236/500、4/500、256/500。禁止相邻同 ID 可以把重复转到不同 Token 组成的词或更长的结构。词级限制消除了本指标的 R1，仍可留下跨标点、跨句或布局层面的重复。表格是保存输出的结果，不能判断每次拒绝导致了哪一种后续变化。
- 两套图像名单重合 **{b['overlap_with_p2_n']} 张**，合计 550 张不同图。只在 L128/B128/S128 的重合图上做同配置描述性核对。Vanilla 的 S 为 2/50 与 2/50，CoTA++ 的 P 为 2/50 与 2/50，均落在同一批图。COCO100 的 S32/S64 保持 L128，而 COCO500 的 L64 用 L64/B64/S64，不能解释成只改变数据规模或推理步数。

### 统计口径与位置覆盖

R1/R2/R3 沿用项目词级检测器。大小写统一，数字保留，R1/R2 把标点和换行作为硬边界，R2 周期为 2–16 且排除同一词的纯 R1 串。R3 用至少四个按项目正则提取的词，项目口径保留功能词。Type S 在 R3 基础上要求两个副本都有终止标点，排除只以省略号作句尾的片段。记录首次副本、第二次及后续副本，以及连续两个相同副本是否相邻。Type W 为 R1 或 R2。W 的对象、属性、动作、数量、空间关系和功能词标签是透明词表线索，一词多义和未分类词留给上下文审阅。P 单列四个及以上连续句点、三个及以上连续感叹/问号、三个及以上相同逗号等分隔符、三个及以上连续换行等规则标记。正常三点省略号和普通段落空行保留。P 标记本身也需要上下文审阅。

所有 S/W/P 都以样本为单位，多标签不相加。COCO500 旧版 `Cache_AdjacentBan` 禁相邻原始 Token ID，新增 `Cache_WordAdjacentBan` 禁本项目定义的相邻词。两者与布局过滤指标都分开报告。

{original_examples()}

### 诊断面板与 Token 位点覆盖

{chr(10).join(mapped)}

COCO100 的全部 600 条最终 128 位状态、原生输出、实际 NFE 和逐步提交均与原保存轨迹及 SHA 对齐。{a['totals']['roundtrip_exact']}/600 条通过整段 decode/re-encode IDs 回环。未通过的行仍进入文字全量表，排除其 Token 位点干预。只允许已验证的首个 EOS 之前位置，特殊 Token 与未保存位置不合法。一个 Token 同时覆盖两副本时，不能用于只撤销第二副本的对照。原生末态 KV 和原生逐位置末态旧 Token 概率未保存。COCO500 此轮只做全量文字统计，未将其复现输出当成可复用的 P5-V 状态。

面板冻结种子为 {SEED}。先扫全量再在 Vanilla/CoTA++ Steps32/64 的各 S/W/P 层各取至多 2 个，优先可映射案例，在同等条件下允许复用多标签样本并优先未用图像。另保留无词面重复对照、Steps128 自然参照和 8 份无重复表面标记的事实筛查文案。最终 {a['panel_size']} 条、{a['panel_unique_images']} 张不同图。空层和映射失败均原样保存。冻结 SHA256 为 `{a['panel_sha256']}`，详情在 [e1_audit.json](e1_audit.json) 和 [图文面板](e1_review.html)。

从固定 8 份筛查文本中，助手对照原图标出 3 处明确可定位的矛盾候选，包括斑马朝向、鞋上可见品牌和披萨形状。另有 1 份含跨逗号词面重复而剔除，4 份没有足够证据定位明确错误。此处是单人探索性图像核验，人工独立审阅字段保持待审。H 层目前集中于 Vanilla S64，不能与各条件的重复案例直接归因为不同机制。见 [quality_review.json](quality_review.json)。

**视觉事实对照例。** Vanilla S64 的图 35197，原文写 `white Crocs sneakers`，原图的鞋侧和鞋舌可见 DC 标识。这条描述通过词面重复筛查，但有可定位的品牌矛盾。后续可用它检验定点编辑是否纠正了视觉事实，当前只有原文核验。[查看原图](sources/images/images/COCO_val2014_000000035197.jpg)

## P5-V · 已有固定状态的离线复核

### Real 同预算对照

表中“消失”分母是原阳性，“新增”分母是原阴性。按原文 S/W/P 的全篇标签复算，不能定位为原处消失。

{p5_table()}

{repair_examples()}

### 现象、替代解释与证据边界

+4 Forward 的重复感知分支清除 W 阳性 175/284、P 阳性 23/48，没有观察到 S 阳性转阴（0/7）。S 阳性少，且三类在 Mask 是否命中重复、重复跨度、原有副本数量上不同。现有位置选择混合 Token 重复、按置信度补齐，不能把这些比例当作内在修复难度排序。随机 8 位也清除部分 W/P。对所有干预真正遮盖的 6,000 个分支，K 都等于 8，现有数据没有同一重复状态上的 K=1 与 K=2/4 对照。

复核覆盖 600 原始状态、8,400 分支、84 汇总单元、50,400 次历史实验 Forward 和 1,800 次历史视觉准备。原始 IDs、改动位置、补全轨迹、EOS 及其后冻结、状态恢复记录与原 `analysis.json` 一致。P5-V 可复用的代码入口是运行时 SHA 对应的 `sources/p5v/repair_core_executed.py`。它比仓库旧副本多一次 `logits.clone()`，使推理结果可写。显式位置、4/8 Forward、1–8 个 Mask 可以沿用。它以模型原生层重新计算完整上下文，绕过缓存，历史分支粒度没有逐分支显存峰值或延迟。超 8 位整段和需要恢复原生 KV 的分支需要其他实现或额外保存状态。

## E2 · 尚未执行的新位置和联合干预

| 阶段 | 已冻结/列出的记录 | 实测 |
|---|---:|---|
| 单状态 NoEdit 验收 | 1 个已保存的完整终态 | 待执行 |
| E2-A 位置条目 | {e2['planned_single_rows']} 行，含同位置角色合并及 missing | 0 条 |
| E2-B 联合与同 K 对照 | {e2['planned_joint_rows']} 个候选条目，含不可执行与条件待定 | 0 条 |

首先使用真实图重建固定末态，运行单状态 NoEdit，检查 IDs、旧概率、EOS/后缀、无残留 MASK、缓存对象与 Hook、RNG 恢复和实际预算。原始 P2 生成只读复用。随后在小面板用相同 4 Forward 分别遮盖起、中、末、最低旧 Token 概率、随机和能定位的视觉词 Token。同一位置的多个别名共享一次实测。低置信位参考已保存的 Real 未编辑探测，后续应复核同状态概率。S/W/P/H 的当前候选类型覆盖为 {e2['e2_states_by_type']}，同一状态可出现在多类型中。

E2-A 有明确位置差异时，再冻结联合样本。关联 Pair 对比相同 K 的随机 Pair，包含固定一个命中锚点的非关联对，以及可行时在同一副本内换一对。局部 2/4 位和整段分别统计，超核心上限、共享 Token 或不连续跨度保留 missing。相同 K 的对照才用于判断关联位置是否有额外价值。若要写“所有单 Token 均失败”，须先枚举联合臂范围内每个合法位置，包括联合臂若编辑第一副本的对应位置；任何不支持或无效臂均不能算失败。预选六种角色不足以支持该句。

结果列区分原重复片段消失、全文同类消失、同签名迁移、原 IDs 恢复、新增重复、有效完成和视觉质量。后态不能可靠映射时，按原锚点的判定留空。若只减少重复副本却仍有全文重复，分别记录；EOS 截断或未填 MASK 不算修复。未来逐臂记录真实 Forward、峰值显存、同步单次延迟、视觉准备及总计算量。见 [位置表](e2_position_results.csv) 和 [联合表](e2_joint_results.csv)。

## E3 · 已有视觉配对与待执行的新干预

{visual_table()}

每个对照×预算的分母为六条件×100 状态，重复使用相同 100 张图。一共 2,400 个历史成对比较。每对固定原始 Token、Real 选出的位置、预算、几何与视觉 Token 数，黑图和固定循环下一图分别重建视觉输入。更换图像常改变最终 IDs，而 S/P 标签在这些配对中相同，W 二元标签差异很少。相同标签不代表相同内容。仅凭控制图敏感性无法判断视觉事实正确，历史同位 8 Mask 分支也不能替代新 E2 联合配对。

{visual_examples()}

新 E3 根据 E2 的位置差异筛选，固定位置和 Mask 数后仅补缺失的 Real/Blank/Mismatched 配对。三种图像分别准备视觉 Prompt，禁止沿用 Real KV。优先比较原事实保留、错误纠正、信息损失和只删除重复等情况。已生成 [匿名图像与候选文本](quality_blind_review.html)，另存揭盲键。当前新修复输出没有人工事实评分。机器可读 [视觉配对](e3_visual_pairs.csv) 每行注明历史 P5-V 及其来源 SHA。

## 问题与判断

| 问题 | 判断 | 已观测证据 |
|---|---|---|
| Q1 三类的修复难度是否不同 | INCONCLUSIVE | P5-V 的全文清除率不同，目标覆盖、跨度和阳性分母不同，新位置试验待执行。 |
| Q2 所有单 Token 失败而关联联合成功，且超出 Mask 数效应 | INCONCLUSIVE | 可复用的遮盖分支均 K=8。缺少穷尽单点和相同 K 随机/非关联对照。 |
| Q3 Real 和控制图是否呈现不同修复表现 | SUPPORTED（历史 8 Mask 的输出敏感性）；INCONCLUSIVE（联合收益与视觉质量） | 300–326/600 个配对的最终 IDs 不同，词面类型标签差异很少。没有新联合视觉实验。 |
| Q4 与普通视觉幻觉的局部修复是否明显不同 | INCONCLUSIVE | 已有 3 个经图像核验的探索性对照候选，缺少同规则定点修复及独立质量对照。 |
| Q5 是否支持结构驱动的联合 Remasking | SUPPORTED（部分 W/P 的普通固定状态 T2M 可修复性）；INCONCLUSIVE（联合结构机制） | 可继续小批验证。历史结果无法把结构依赖与编辑范围、自然填充或长度机会分离。 |

当前没有足够直接反事实把联合假说判为 `NOT_SUPPORTED`。该标签留给有足够支持覆盖和对照的已执行实验，且其中未出现假说预测。先完成单状态验收，再运行小规模单点实验。只有固定位置差异成立时才扩展联合及缺失的视觉配对。

CoTA++ 研究生成过程中缓存引起的相邻 Token 重复与信息流。这里分别测量生成完成后的句、词/短语与标点，以及固定状态撤销后的可修复性。VGR 使用去噪置信波动定位可疑视觉跨度，补充局部图像证据并就地 remask。与普通幻觉的比较应匹配原状态、位置机会和预算，才可能显示重复的独有机制。[CoTA++](https://arxiv.org/abs/2610.23290) · [VGR](https://proceedings.mlr.press/v306/song26d.html)
"""
    (HERE/'report.md').write_text(text)
    exact_match=sha((HERE/'sources/p5v/repair_core_executed.py').read_bytes())
    files=[path for path in HERE.iterdir() if path.suffix in ('.py','.csv','.jsonl','.json','.html','.md') and path.name!='run_manifest.json']
    dump(HERE/'run_manifest.json',dict(experiment='postcommit_remask_20261118',time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        execution='offline E1 and saved P5-V only',row_counts=dict(coco100=600,coco500_base=7500,coco500_word_constraint_supplement=1500,
        p5v_existing_states=600,p5v_existing_branches=8400,new_GPU_counterfactuals=0),new_forward_calls=0,
        historical_p5v_forward_calls=50400,historical_vision_preparations=1800,
        model='GSAI-ML/LLaDA-V',model_revision='a10ba1790083e10e07cfcab6e7be93e1823f5792',
        vision_revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f',
        weight_sha_provenance='Copied pinned historical weight manifest; this offline run did not load or rehash weight bytes',
        model_files_from_archived_manifest=model_files,
        original_run_env=dict(cuda='12.1',torch='2.4.1+cu121'),
        local_env=dict(python=platform.python_version(),platform=platform.platform(),tokenizers=tokenizers.__version__,pillow=PIL.__version__),
        model_training_performed=False, weights_loaded=False,p2_original_rerun=False,p5v_rerun=False,
        e1_seed=SEED, original_seed=0,temperature=0,batch_size=1,
        p2_configuration=dict(length=128,block=128,steps=[32,64,128],prompt='Please describe the image in detail.',
            source_order='fixed P2 reference, distinct from the unrelated local budget100 manifest'),
        coco500_configuration=dict(length_block_steps=[64,128,512],cohort='coco500_final',
            source_manifest='sources/coco500/source_manifest.json',audit='e1_coco500_audit.json'),
        sources=dict(p2_refs=dict(path=str(REFS.relative_to(ROOT)),sha256=sha(REFS.read_bytes())),
            tokenizer=dict(path=str(TOKENIZER.relative_to(ROOT)),sha256=sha(TOKENIZER.read_bytes()),
                           config_sha256=sha((meta_dir/'tokenizer_config.json').read_bytes())),
            image_manifest_sha256=sha((HERE/'sources/images/source_manifest.json').read_bytes()),
            p5v_source_manifest_sha256=sha((HERE/'sources/p5v/source_manifest.json').read_bytes()),
            existing_content_metric_sha256=sha((ROOT/'experiments/p4/analyze_editing.py').read_bytes()),
            span_source_sha256=sha((ROOT/'experiments/p5l/content_spans.py').read_bytes()),
            p5v_executed_core_sha256=exact_match),
        planned_e2_budget=dict(per_arm_forward=4,reconstruction_forward=2,probe_forward=1,audit_forward=1,
            planned_joint_conditionally_enabled=True),final_panel_sha256=a['panel_sha256'],
        artifacts={f.name:sha(f.read_bytes()) for f in sorted(files)}))
    print('wrote report.md and run_manifest.json',flush=True)


if __name__=='__main__':main()
