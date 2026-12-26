"""Generate paired tables, review HTML and the EXP18 research report from evidence."""
from collections import Counter
import csv
from html import escape
import json
import re

from archive import H,R,jl,panel,write_csv

ARMS={'A':'原生 Remask','B':'联合 Hard Anchor','C':'冻结终态后缀的局部重建',
      'D':'在线保护已提交上下文','E':'固定网格人工编辑','F':'可变长度人工编辑'}

def cap(text):
    seen=Counter()
    for s in re.findall(r'[^.!?。！？\n\r]+[.!?。！？](?![.!?。！？])',text):
        words=tuple(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*",s.casefold()))
        if len(words)>=4:
            seen[words]+=1
    return sum(v-1 for v in seen.values())

def main():
    choices=panel()
    all_outputs=jl(H/'EXP-B/full_outputs.jsonl')
    quality={(int(r['image_id']),r['arm']):r for r in csv.DictReader((H/'EXP-B/quality_review.csv').open())}
    semantic={(int(r['image_id']),r['arm']):r for r in csv.DictReader((H/'EXP-B/semantic_counts.csv').open())}
    compared=[]
    for r in all_outputs:
        i,a=r['image_id'],r['arm']
        k=(i,'B' if a=='D' else a)
        q=quality.get(k,{})
        result=semantic.get((i,a),{})
        c=choices[i]['case']
        full_nfe=c['frame']-1+c['archive_remaining_nfe']
        remaining=r.get('NFE')
        if remaining is None and a in {'A','B'}:
            remaining=r.get('historical_NFE')
        if a=='D':
            logical=c['frame']-1+r['reference_NFE']
        elif a in {'C','E','F','Native'}:
            logical=full_nfe+(remaining or 0)
        elif remaining is not None:
            logical=c['frame']-1+remaining
        else:
            logical=None
        compared.append(dict(image_id=i,arm=a,source=r['source'],status=r['status'],
                             target_text=r['target_text'],target_hit=q.get('target_hit','NO' if a in {'A','Native'} else 'UNREVIEWED'),
                             strict_local=q.get('strict_local','NO' if a in {'A','Native'} else 'UNREVIEWED'),
                             quality_preserving_with_no_migration=q.get('quality_preserving_with_no_migration','NO' if a in {'A','Native'} else 'UNREVIEWED'),
                             outside_changed_ids=r['outside_changed_ids'],effective_tokens=r['token_count'],R1=r['R1'],R2=r['R2'],
                             formal_R3_redundant_copies=cap(r['text']),exact_native=r['exact_native'],hard_writes=r['forced_count'],
                             actual_new_nfe=remaining if a=='C' else 0,historical_continuation_nfe=remaining if a in {'A','B'} else r.get('reference_NFE'),
                             full_logical_nfe=logical,latency=r.get('latency'),prefill_s=r.get('prefill_s'),peak_reserved_mib=r.get('peak_reserved_mib'),
                             redundant_mentions=result.get('redundant_mentions'),delta_redundant_mentions=result.get('delta_redundant_mentions'),
                             redundancy_rate=result.get('redundancy_rate'),new_supported=result.get('new_supported'),lost_supported=result.get('lost_supported'),
                             new_errors=result.get('new_errors'),new_unverifiable=result.get('new_unverifiable'),note=q.get('note')))
    write_csv(H/'EXP-B/paired_results.csv',compared)
    b={(r['image_id'],r['arm']):r for r in compared}
    t=list(csv.DictReader((H/'EXP-A/fact_timeline.csv').open()))
    s=['# EXP18 局部重建与命题约束',
       '',
       '## EXP18-A 历史质量损伤时间线',
       '',
       '七张 Oracle 开发图沿用 VEGR-v0 和 EXP17 的目标事实、Anchor 数量及坐标。所有时刻按对应分支的真实写入轨迹编号。首次 Virtual 仅表示相同命题措辞在当前可见靶段中出现。完成轮次取覆盖最小命题的最后一次真实写入。强制写入记录于开始续推前。',
       '',
       '| 图 | 现象 | 原图或轨迹证据 | 区域 | 首次 Virtual | 完成轮 |',
       '| --- | --- | --- | --- | ---: | ---: |']
    for r in t:
        s.append(f'| {r["image_id"]} | {r["event"]} | {r["analysis"]} | {r["location"]} · 块 {r["blocks"]} | {r["first_exact_target_virtual_forward"]} | {r["completion_forward"] or "—"} |')
    s+=['','桌沿绑定和斑马进食推断发生在靶段内。盘子及容器、芝士袋、冰箱和摩托车设备的复述可在靶段外重建。芝士袋在相同的块内回写，摩托车设备在下一个块回写。空位预留和底座材料出现在目标事实写入之后。这些情况需要分别解释。','',
        '## EXP18-B 同事实局部对照','',
        '| 条件 | 正确命中 | 严格局部保质替换 | 保质且无迁移 | 本轮新增 GPU Forward |',
        '| --- | ---: | ---: | ---: | ---: |']
    for a,name in ARMS.items():
        rs=[r for r in compared if r['arm']==a]
        assessed=[r for r in rs if r['strict_local']!='UNREVIEWED']
        k=len(assessed)
        hits=sum(r['target_hit']=='YES' for r in assessed)
        good=sum(r['strict_local']=='YES' for r in assessed)
        final=sum(r['quality_preserving_with_no_migration']=='YES' for r in assessed)
        nfe=sum(r['actual_new_nfe'] or 0 for r in rs)
        s.append(f'| {a} {name} | {f"{hits}/{k}" if k else "—"} | {f"{good}/{k}" if k else "—"} | {f"{final}/{k}" if k else "—"} | {nfe} |')
    s+=['','C 用原生终态填充全部靶段外位置，续推时仅允许原靶段内未锚定的位置写入。未来后缀仅用于离线诊断。D 的保护条件已经由 B 的原调度实现，因此 D 是 B 的严格复用。C 与两个直接编辑对照区分报告。严格局部沿用历史事实判断，全文另查保留与迁移。','',
        '| 图 | 原文重复提及 | B/D 联合 | C 固定外部上下文 | E 等长直接编辑 | F 可变长直接编辑 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for i in choices:
        vals=[str(b.get((i,a),{}).get('redundant_mentions') or '—') for a in ('Native','B','C','E','F')]
        s.append(f'| {i} | '+' | '.join(vals)+' |')
    s+=['','冗余绝对提及采用 EXP4 的原子命题口径，错误和不可核实命题分列。R1、R2、正式闭合整句 R3、槽外 Token 变化和时延在配对表中各自记录。固定长度和可变长编辑分别使用真实原网格与可读文本边界。','',
        '## EXP18-C 正负命题约束离线验证','']
    score=json.loads((H/'EXP-C/review_summary.json').read_text())
    data=json.loads((H/'EXP-C/runtime_summary.json').read_text())
    s+=[
        f"复用了 {data['frames']} 个真实 Virtual 帧，去重后为 {score['distinct_candidates']} 个图像与候选组合。覆盖七张图，任何帧或候选都不计为独立图像。命题判定只读当前 Virtual 文本与冻结的正向、负向、保护事实定义，未读取终态。",
        '',
        '| 阶段 | 离线操作 | 核验结果 |',
        '| --- | --- | --- |',
        '| M0 | 原候选评分为零 | 保留全部候选基线 |',
        f"| M1 | 识别实体与关系绑定完整的正命题 | {score['positive_proposition_flags']} 条命中，只有 {score['fully_well_formed_supported_positive']} 条是语法完整且可核实的干净正向候选 |",
        f"| M2 | 对只包含完整旧命题的候选记负分 | {score['old_repeat_flag_correct']}/{score['old_repeat_flags']} 条标记包含旧命题，部分候选还带残串 |",
        '| M3 | 允许共享实体及必要关系，对新旧混合候选保留待审标记 | 没有可验证的同候选新旧完整混合正例。保护事实的在线有效性未验收 |',
        '',
        f"判定与写表耗时 {data['elapsed_seconds']*1000:.2f} 毫秒，新增 GPU Forward 为 0。规则依赖七图已知事实，是开发诊断。正向命题命中可以伴随猜测或语言破损。负向命题在槽外重新出现，也超出仅给当前目标候选打分的控制范围。实际去噪干预 **NOT_RUN**。",
        '',
        '## 统一判断','',
    ]
    local=[r for r in compared if r['arm']=='C']
    if local:
        total=sum(r['actual_new_nfe'] for r in local)
        sec=sum(r['latency'] for r in local)
        pre=sum(r['prefill_s'] for r in local)
        peak=max(r['peak_reserved_mib'] for r in local)
        good=sum(r['strict_local']=='YES' for r in local)
        s+=[f'C 在 A800-80G 卡 0 新增 {total} 次实际 Forward，语言续推 {sec:.2f} 秒，预填充 {pre:.2f} 秒，峰值保留显存 {peak:,.0f} MiB。{len(local)}/{len(choices)} 图完成固定后缀对照，严格局部合格 {good}/{len(local)}。B 的历史续推与 C 的新续推来自不同主机。七图原生预填充 SHA 均一致，跨主机逐步 logits 等价未单独补测，延迟按主机和分支分别解释。D 复用 B 的同一条结果。','']
    s+=['1. **失败发生在两个位置。** 386912 的桌沿绑定、131019 的进食推断，在靶段内就已出现。181446 和 394199 把旧命题带到槽外，504977 在正确空位命题之后续写了未经核实的预留与材料。',
        '2. **固定后缀能隔离传播，也会改变靶段预测。** 394199 和 504977 由线上失败变为离线合格，405444 保持合格。261757 的线上局部句原本合格，固定后缀后却增加番茄酱归因。7/7 图槽外 Token 完全一致，只有 3/7 图在严格口径下保质。394199 离线局部合格但重复提及仍增加 1 次，原因是新句沿用了女士与红色摩托车的关系和属性。',
        '3. **负向约束值得作为诊断信号，必要性仍未验证。** 它可以标记旧命题，无法由此保证保留正确事实或拦截新幻觉。混合命题保护缺足够的真实对照，未启动在线约束。',
        '4. **当前没有观察到扩散重建超过同事实直接编辑。** 固定网格编辑 6/7，变长编辑 7/7，离线扩散 3/7。同事实编辑使用审核者提供的正确语义，属于可行性基线。在线联合 Anchor 尚无同时保质且防迁移的案例。保持冻结结果，不扩大 Anchor 或 QA 面板。',
        '',
        '[位置时间线](EXP-A/fact_timeline.csv) · [逐图质量与成本](EXP-B/paired_results.csv) · [全文事实](EXP-B/semantic_counts.csv) · [候选复核](EXP-C/candidate_review.csv) · [图文审阅](quality_review.html)','']
    (H/'EXP18_REPORT.md').write_text('\n'.join(s))
    html=["<meta charset='utf-8'><title>EXP18 图文审阅</title><style>body{max-width:980px;margin:2rem auto;font:16px system-ui}pre{white-space:pre-wrap}img{max-width:580px}section{border-bottom:1px solid #999}</style><h1>EXP18 固定后缀与 Oracle Anchor</h1>"]
    for i in choices:
        image=choices[i]['case']['image_row']['image']
        html.append(f"<section><h2>{i}</h2><img src='../EXP4_EXP6_COCO100/images/{escape(image)}'>")
        for r in all_outputs:
            if r['image_id']==i and r['arm']!='D':
                q=b[(i,r['arm'])]
                html.append(f'<h3>{r["arm"]}</h3><p>{escape(q["note"] or "")}</p><pre>{escape(r["text"])}</pre>')
        html.append('</section>')
    (H/'quality_review.html').write_text(''.join(html))

if __name__=='__main__':
    main()
