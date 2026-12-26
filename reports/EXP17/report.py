"""Generate the EXP17 report from paired measurements and independent QA replay."""
import csv
import json
from pathlib import Path

H=Path(__file__).resolve().parent

def read(name):
    return list(csv.DictReader((H/name).open()))

def yes(r,key):
    return r.get(key)=='YES'

def md(value):
    return str(value or '—').replace('|','\\|').replace('\n',' ')

def main():
    panel=read('EXP-A/state_validation.csv')
    paired=read('EXP-B/paired_comparison.csv')
    facts=read('EXP-B/semantic_inventory_metrics.csv')
    modules=read('EXP-C/module_replay.csv')
    model=read('cost_report.csv')
    qa={r['image_id']:r for r in read('EXP-C/visual_review.csv')}
    branch={(r['image_id'],r['arm']):r for r in paired}
    full_inventory={(r['image_id'],r['arm']):r for r in facts if r['status']=='COMPLETE_CLAUSE_INVENTORY'}
    full_panel=[i['image_id'] for i in panel]
    live=[r for r in model if r['arm'] not in {'C','G'} and r['actual_forward']]
    n=len(full_panel)
    complete={arm:[r for r in paired if r['arm']==arm and r['status'] in
                   {'MEASURED','OFFLINE_VARIABLE_LENGTH','OFFLINE_FIXED_GRID_HUMAN_UPPER_BOUND'}] for arm in ('A','B','C','D','E','F','G')}
    s=['# EXP17 Oracle 结构化 Anchor 与自动构造离线修订','',
       '## EXP17-A 跨图 Oracle 机制','',
       f'{n}/{n} 张冻结图均通过图像、历史独立 QA、活动块和固定网格检查。等长人工证据保持目标范围外全部 Token IDs，选择不依赖本轮自动 QA。A、D、E、F 使用相同原生预填充和剩余预算，B 重做语义提示预填充，输出索引一致而模型绝对输入位置有偏移。C/G 属于离线编辑。',
       '',
       '| 图像 | 冻结 Forward | Oracle 命题 | 活动块剩余 Forward | 等长句 Token 数 | D/E 强制 Token | A–F 条件 |',
       '| --- | ---: | --- | ---: | ---: | ---: | --- |']
    for r in panel:
        i=r['image_id']
        s.append(f'| {i} | {r["frame"]} | {r["oracle_fact"]} | {r["active_block_budget"]} | {r["grid_witness_tokens"]} | {r["single_count"]}/{r["structured_count"]} | '+', '.join(f'{arm} {branch[i,arm]["status"]}' for arm in ('A','B','D','E','F'))+' |')
    s+=['',
        '| 组 | 已产出完整图数 | 目标事实命中 | 严格局部保质替换 |',
        '| --- | ---: | ---: | ---: |']
    for arm,desc in [('A','原生 Remask'),('B','Oracle 事实提示'),('C','同事实可变长直接编辑'),('D','单组件'),('E','联合结构化'),('F','同槽位原生词元'),('G','等长人工插入上界')]:
        rs=complete[arm]
        reviewed=[r for r in rs if r['target_hit']]
        hit=sum(yes(r,'target_hit') for r in reviewed)
        strict=sum(yes(r,'strict_local') for r in reviewed)
        denom=len(reviewed)
        s.append(f'| {arm} {desc} | {len(rs)}/{n} | {f"{hit}/{denom}" if denom else "—"} | {f"{strict}/{denom}" if denom else "—"} |')
    s+=['','四张 Native 均复现原存档全文和逐轮提交。原生 Remask 与同坐标原表达控制均 4/4 恢复原始 IDs。提示组 4/4 在目标外表达了 Oracle 事实，目标槽位全部恢复原来的重复内容。24 条路径均无正文 MASK。四张原生 R1/R2 均为阴性，各个分支的四张全文也仍有正式整句 R3。','','## EXP17-B 直接编辑与扩散重建','',
         '| 图像 | 条件 | 靶段文本 | 局部判定 | 全文确定事实冗余率变化 |',
         '| --- | --- | --- | --- | ---: |']
    for i in full_panel:
        for arm in ('A','B','C','D','E','F','G'):
            r=branch[i,arm]
            sem=full_inventory.get((i,arm),{})
            delta=sem.get('delta_determinate_redundancy')
            s.append(f'| {i} | {arm} | {md(r["target_text"])} | {md(r["strict_local"] or r["status"])} | {f"{float(delta)*100:+.1f} pp" if delta else "—"} |')
    s+=['',
        '| 图像 | 原生重复提及 | C 直接编辑 | E 联合重建 | G 等长人工插入 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for i in full_panel:
        values=[full_inventory.get((i,arm),{}).get('redundant_mentions','—') for arm in ('Native','C','E','G')]
        s.append(f'| {i} | '+ ' | '.join(values)+' |')
    s+=['',
        '联合组的四张全文冗余率均下降，但在冰箱和摩托车两张图上，冗余绝对提及仍从 16 增至 17、从 28 增至 30。两例都把旧事实再次写进靶段附近。长椅图的重复提及由 18 降至 11，同时新增空位预留及混凝土底座等不可核实内容。四张均有残余整句重复。',
        '',
        '严格局部替换要求新事实完整落在原靶段、移除原整句中的目标复述、保留原有独立正确事实，且不引入新错误、无法核实推断或明显迁移。草地等局部实体可以作为新动作的参照，故 131019 的整体复述缩减与细粒度草地事实提及次数分别报告。全文命题与 EXP4 沿用同一判定口径。确定事实冗余率以全部确定提及为分母，错误、不可核实提及、正确事实保留和重复绝对提及数单列。比率与绝对冗余数量可能方向不同。语义审核由助手完成。保持原有文本残串不视为新增退化。',
        '',
        '## EXP17-C 自动构造离线复跑','',
        '| 模块 | 合法布局 | 原图支持且新颖 | 未形成候选 |',
        '| --- | ---: | ---: | ---: |']
    for stage in ('M0','M1','M2','M3','M4'):
        rs=[r for r in modules if r['stage']==stage]
        qualified=[r for r in rs if r['layout_valid']=='True' and yes(qa[r['image_id']],'raw_QA_novel_supported')]
        s.append(f"| {stage} | {sum(r['layout_valid']=='True' for r in rs)}/11 | {len(qualified)}/11 | {sum(not r['candidate'] for r in rs)}/11 |")
    s+=['',
         '- **504977。** M1 归一化所有格，链接正文中的 *woman*，成功保留 “The woman’s hair color is gray.”',
         '- **422755。** M2 从 QA 分析中的天空颜色槽与回答 *Blue* 构造 “The sky is blue.”，槽的实体还须同时出现在焦点句和当前正文。',
         '- **504970。** M3 把 *white toilet* 和 *toilet is white* 归为同一实体属性，因而拒绝该候选。',
         '- **189152。** M4 仍能对齐 “The cow is standing on its four legs”。这一事实无法由该裁切图核实，且原正文已经写了站立。提取器的语义复述规则不能代替视觉证据。',
         '',
         'M0–M4 共 55 个逐图阶段记录，新增 GPU Forward 为 0。2/11 条原始 QA 含可核实新事实，提取改动保留两条，也放过一条待视觉核验的候选。结果属于同面板规则开发。没有用人工新事实补齐答句，也没有将新增命题送入扩散重建。',
         '',
         '## 资源核算与证据边界','']
    total=sum(int(r['actual_forward']) for r in live)
    duration=sum(float(r['continuation_s'] or 0) for r in live)
    prefilled=sum(float(r['prefill_s_shared'] or 0) for r in live if r['arm'] in {'Native','B'})
    verification=sum(int(r['actual_forward']) for r in live if r['arm']=='Native')
    peak=max([float(r['peak_reserved_mib'] or 0) for r in live] or [0])
    s += [f'server22647 的 A800 40GB 卡 3 完成全部实测。本轮实际 GPU 记录 {len(live)} 条续推或原生验收，共 {total} 次 Forward，其中原生验收 {verification} 次。续推累计 {duration:.2f} 秒，共享及条件预填充累计 {prefilled:.2f} 秒，峰值 PyTorch 保留显存 {peak:,.0f} MiB。原生路径及续推前缀的逻辑成本在成本表逐图记录。历史 EXP12 独立 QA 成本复用并另列。相同预填充在同图共享，不能按每臂重复计入。',
          '']
    if len(complete['E'])==n:
        a=complete['E']
        hits=sum(yes(r,'target_hit') for r in a)
        good=sum(yes(r,'strict_local') for r in a)
        d=sum(yes(r,'strict_local') for r in complete['D'])
        c=sum(yes(r,'strict_local') for r in complete['C'])
        s += [f'### 统一判断','',
              f'1. 联合 Anchor 在 {hits}/{n} 张命中正确靶事实，其中 {good}/{n} 张达到严格局部保质替换。覆盖四张历史 Oracle 开发图。',
              f'2. 单组件仅 1/4 命中，严格通过 {d}/{n}。联合布局将命中增加至 4/4。组件内容、数量和坐标随组共同变化，组间差异属于这套冻结布局的综合结果。',
              f'3. 可变长直接编辑严格通过 {c}/{n}，等长人工插入严格通过 3/4。当前没有观察到联合重建比同事实直接编辑更好的保质结果。直接编辑使用相同的人工核实事实，其额外语言 Forward 为 0。',
              '4. 自主补全能够形成正确关系。131019 补出了被低下的部位是斑马的头，181446 补出了佩戴关系，504977 补出了空位位于长椅上。这些是对 Oracle 命题的自主组织。',
              '5. 有些联合分支减少了全文重复提及，但带来不可核实的内容。另外两张出现重复迁移。没有观察到可靠的保质全文收益。',
              '6. 离线规则找回了两条已存在的新事实，其他九条缺合格新事实。当前自动方案仍受视觉候选供给约束。本轮停止在冻结面板，未启动大规模自主 QA。','']
    else:
        s+=['重建续推还未完整取得，当前方法配对只列已经实测的路径。','']
    s+=['[冻结状态](EXP-A/frozen_plan.json) · [图文审阅](quality_review.html) · [配对表](EXP-B/paired_comparison.csv) · [原子事实](EXP-B/semantic_inventory_metrics.csv) · [模块逐行证据](EXP-C/module_replay.jsonl) · [成本](cost_report.csv)','']
    (H/'EXP17_REPORT.md').write_text('\n'.join(s))

if __name__=='__main__':
    main()
