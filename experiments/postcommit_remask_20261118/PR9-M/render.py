"""Render fixed, generated and mechanism conditions with separate evidence scopes."""
from collections import Counter,defaultdict
import json
from statistics import mean
from common import HERE,rows,readdata,write_json

M="MISSING"
plan=readdata("PR9-M/pr9m_plan.json")


def short(x,n=3):
    if x in (None,"",M):return "—"
    return f"{float(x):.{n}f}"


def table(path):
    fixed=list(rows("PR9-M/pr9m_fixed_metrics.csv"))
    text=["# PR9-M2 · 同状态固定预测","",
      "P1–P5 全部增加 12 个 Token，插入原用户消息末尾。视觉 Token 绝对坐标和 Embedding 逐位相同。"
      "正文相对坐标、已有正文、MASK、EOT 原样保留。正文 RoPE 绝对位置相对 P0 后移 12，"
      "P1–P5 的位置一致。Chat Template、原始模型全窗口 Attention 及原生打分规则固定。"
      "D0 复现保存的完整 Virtual 和原生拟写集合。P4 对 P1/P3 是同几何对照，P4 对 P0 同时改变长度。",
      "",
      "| 图像状态 | 臂 | 风险位置 | 风险 Top‑1 改变 | 完整 Virtual 变位 | 旧候选概率（原生→该臂） | JS (nat) | 审阅 |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in fixed:
        if "arm" not in r:continue
        text.append(f'| {r["case"]} | {r["arm"]} | {r["nq"]} | {r["flips"]} | {r["virtual_changes"]} | '
                    f'{short(r["mean_old_p"])}→{short(r["mean_new_old_p"])} | {short(r["mean_js"],6)} | {r["classification"]} |')
    text+=["","完整词表 log-probability 逐风险位置以 NumPy 压缩数组保存。位置和词表顺序沿用原生模型。非目标位置保存完整 Virtual 预测与实际排序，不用 Top‑K 重归一化。",
           "单 Token 或 Virtual 变化均只属于预测级结果。D5 已给事实的内容单独标记回显或复述。 [分布与 Top‑10](pr9m_prediction_distribution.csv) · [回显](pr9m_prompt_echo_analysis.csv)"]
    path.write_text("\n".join(text)+"\n")
    return fixed


def full():
    return list(rows("PR9-M/pr9m_generation_results.csv"))


def main():
    fixed=table(HERE/"pr9m_fixed_state_report.md")
    result=full()
    totals=readdata("PR9-M/summary.json")
    snap=readdata("PR9-M/evidence/dispatch.json")
    assert totals["fixed_arms"]<=24
    focus=[r for r in result if r["arm"]=="B5" and r["case"]!="toilet_natural_control"]
    positive=[r for r in focus if r.get("level_D")=="True"]
    paired= readdata("PR9-M/outcome_audit.json") if (HERE/"outcome_audit.json").exists() else {}
    b54=[r for r in paired.get("pair_terminal_ids",[]) if r["contrast"]=="B5 vs B4"]
    bare=[r for r in paired.get("pair_terminal_ids",[]) if r["contrast"]=="B1 vs B0" and r["case"]!="toilet_natural_control"]
    old_b5=[r for r in paired.get("veto_writeback",[]) if r["archive_outcome"]=="A" and r["arm"]=="B5"]
    nvalid=sum(r.get("quality_review")=="IMAGE_PAIRED_ASSISTANT" for r in focus)
    unresolved=(totals["reviewed_generation"]!=56)
    gate="INCONCLUSIVE_PENDING" if unresolved else "NOT_SUPPORTED_TESTED_PANEL" if len(positive)<2 else "SUPPORT_REQUIRES_ABLATION"
    lines=["# PR9-M · 语义目标条件与提交前暂缓","",
      f'**固定诊断 {totals["fixed_arms"]}/24，续推与静态合计 {totals["completed_generation"]}/56，图文已审阅 {totals["reviewed_generation"]}/56。**',
      f'实际计算状态为 {snap["status"]}。各图同一条件的原生 F0 预测可共享；物理 Forward、归档前缀及线上触发额外成本单列。',
      "",
      "## M0 · 归档勘误",
      "",
      "PR8 A1→A2 四图中，1 增、2 平、0 降、1 不可比较。87038 的 A1 无可确认正确命题，复述比 0/0。原报告及原区域阴性 Gate 保留。"
      "PR5 动态修订等长增加 23 Token，出现指令回显，其冻结修订不包含具体未表达对象。 [完整勘误与历史核验](pr9m_pr8_audit.md)",
      "",
      "## M1–M2 · 冻结面板与预测",
      "",
      "| 场景 | 触发 Forward | 冻结正负类别 | 已表达焦点 | 未表达焦点 | 剩余 MASK |",
      "| --- | ---: | --- | --- | --- | ---: |"]
    for c in plan["cases"]:
        category="自然消失" if c["outcome_offline"]=="C" else "后续形成并保留"
        lines.append(f'| {c["case"]} / {c["image"]["image_id"]} | {c["forward"]} | {category} | {c["covered"]["fact"]} | {c["uncovered"]["fact"]} | {c["remaining_active_masks"]} |')
    d4=[r for r in fixed if r.get("arm")=="D4"]
    if d4:
        lines+=["",f'D4 的风险 Top‑1 改变 {sum(int(r["flips"]) for r in d4)}/{sum(int(r["nq"]) for r in d4)} 处，完整 Virtual 改变 {sum(int(r["virtual_changes"])>0 for r in d4)}/{len(d4)} 个状态。'
               "浴室 D4 出现 “shower enclosure enclosure” 的不完整名词短语，羊图 D5 出现 “bell bell bell from its collar” 的已给信息复述。"
               "所有动态臂按固定方案续推，不用单帧未翻转作为停止规则。 [固定状态完整表](pr9m_fixed_state_report.md)",
               ""]
    lines+=["## M3 · 续推与实际写入","",
              "| 场景 | 臂 | 状态 | 轨迹 NFE | 实际 Veto 数 | 目标事件同坐标 | 正确事实 | 正确复述比 | Level D |",
              "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |"]
    emit=lambda r: f'| {r["case"]} | {r["arm"]} | {r["status"]} | {r.get("trajectory_nfe",M)} | {r.get("trigger_veto_count",M)} | {r.get("target_original_coordinates",M)} | {r.get("correct_distinct",M)} | {short(r.get("semantic_ratio"))} | {r.get("level_D",M)} |'
    lines += [emit(r) for r in result if r["arm"].startswith("B")]
    if b54:
        lines+=["",f'B5 对 B4 目前 {sum(r["terminal_ids_equal"] for r in b54)}/{len(b54)} 终点 IDs 完全一致。'
              f'纯 Veto 在阳性状态中 B1 对 B0 有 {sum(r["terminal_ids_equal"] for r in bare)}/{len(bare)} 完全一致。'
              + (f'阳性 B5 实际暂缓 {old_b5[0]["veto"]} 处，其中 {old_b5[0]["restored"]} 处最终写回原候选。' if old_b5 else ""),
              "自然消失对照的目标本来会消失。B1 因转为长串功能词循环丢失右侧金属桶等信息，属于全局质量退化。 [逐位置写回与延迟](pr9m_veto_writeback.csv)",""]
    lines+=["","Veto 仅会暂缓 F0 条件下实际拟写且与冻结风险位置相交的合法普通 Token。每臂自己的候选排名决定补位，Veto 次数可不同。"
       "留 MASK 与改写已提交内容分别定义，本轮没有严格 T2M。"
       "相同全文可复用同图审阅，方法及配置在 HTML 默认折叠，仍属于助手定性事实判断。 [逐 Forward](pr9m_commitment_trace.jsonl) · [目标事实提交](pr9m_target_commitment.csv) · [完整图文](pr9m_quality_review.html)",
       "",
       "### 因子对照","",
       "| 场景 | 对照 | 正确事实差 | 正确复述比差 | 词面重复并集差 |",
       "| --- | --- | ---: | ---: | ---: |"]
    for r in rows("PR9-M/pr9m_factorial_ablation.csv"):
        lines.append(f'| {r["case"]} | {r["contrast"]} | {short(r["facts_delta"])} | {short(r["semantic_ratio_delta"])} | {short(r["lexical_union_delta"])} |')
    lines+=["","正值表示事实计数增加；复述比为负表示正确复述减少。交互只是固定小面板差分，触发轮实际 Veto 数不完全等同。"
       "同坐标词面签名消失后可能换成另一类循环，复述和语言损伤分别审阅。 [完整配对](pr9m_factorial_ablation.csv)",
       "",
       "三个阳性状态中，Native+Veto 的 7/7 个实际暂缓位置最后仍写回原 ID；B5 的 6/6 个实际暂缓位置也写回原 ID。"
       "自然消失对照的 B5 因该位置未进新分布 Top‑K，实际 Veto 为 0。B5/B4 四状态终点 IDs 全相同。"
       "在自然消失对照里，Native+Veto 的全文从原整句循环退化成几乎全是 `the` 的循环，失去垃圾桶位置。"
       "B5 仍复述垃圾桶位置并反复生成桶从马桶顶部延伸到地板的错误关系。 [Veto 写回](pr9m_veto_writeback.csv)",
       "",
       "羊图显式指定项圈后，B4/B5 的短语 “a blue collar with a silver bell attached to it” 都在 F31 证据 Token 完整。"
       "项圈蓝色与铃铛存在可见，铃铛材质不可核实。B5 同时复述项圈、出现 `notornorn`，"
       "不能计入保质降重。B8 的小铃铛已经由 Oracle 提供，不能计为自行新增。"
       "浴室阳性组的 B8 也复述已给玻璃隔断命题，但保留了错误的洗手池及垃圾桶句模板。"
       "街道图的动态 B4/B5 无停放汽车描述，左/右碎句循环仍在。 [终点事实与原句证据](pr9m_target_commitment.csv)",

       "",
       "## M4 · 静态 Prompt 对照","",
       "| 场景 | 臂 | 状态 | 轨迹 NFE | 实际 Veto 数 | 目标坐标签名 | 正确事实 | 正确复述比 | Level D |",
       "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |"]
    lines += [emit(r) for r in result if r["arm"].startswith("S")]
    lines += ["","静态条件从全 MASK 开始，未复用动态正文。相同图像、配置和指令的静态路径仅生成一次并引用，报告仍保留对照行。"
              "动态与静态是历史与目标引入时机共同变化的对照。 [逐图静态动态比较](pr9m_static_dynamic_comparison.csv)",
       "",
       "S4 四状态都提及指定对象，B4/B5 只在其中两个状态提及目标，且自然消失浴室和阳性浴室来自同一张独立图。"
       "羊图 S4 同样生成项圈和铃铛，并复述整段、添加不确定白牌和错误朝向。"
       "浴室 S4 对隔断的玻璃材质和左侧关系有正确描述，却把垃圾桶位置改错、出现‘盖子关闭却露出便池’的矛盾。"
       "街道 S4 提及停放汽车后陷入冠词循环。S1 的普通静态指令反而能产出更丰富街景，同时误报汽车停在人行道上。"
       "这些案例显示对象控制和保质降重需要分别判断，尚未观察到动态方式的保质增益。",

       "",
       "## M5 · EOT、成本与文献边界","",
       "L0/E8 120/120、ST0 32/32、PR8 独立 24/24 首轮实际写入末位 EOT，协议分别报告。L0 在一条路径上随后实际写入内部 EOT。"
       "原生规则允许更早的停止串改变边界，F1 末位高概率与生成窗口的关系目前是观测证据。"
       "并非所有来源保存了内部 EOT 的候选和概率。ST0 的 T100 早于结束的少数路径说明语义完成与去噪结束可以分离。 [EOT 审计](pr9m_eot_capacity_analysis.md)",
       "",
       f'已可审计的物理生成 Forward 为 {totals["measured_forwards"]}。冻结上限 {plan["budget"]["max_total_new"]}；共享触发和静态复用不重复加总。'
       "动态路径每轮多 12 个输入 Token，理论线上还需原生触发和一次条件化重新预测。运行延迟受共享卡和当前长序列影响。 [成本表](pr9m_cost_report.csv)",
       "",
       "覆盖感知图像描述、对象条件生成和扩散条件控制均有成熟先例。本轮 Research Gap 是否成立须同时依赖同几何、写入及静态对照。"
       "部分语义目标正确匹配原图也不能从本实验单一图像条件中分离视觉输入与语言先验。 [原始文献重合审计](pr9m_related_work_overlap.md)",
       "",
       "## 最终问题及研究 Gate","",
       "| 问题 | 判断 |","| --- | --- |",
       "| Q1 形成前预测 | D4 可改变一些预测，固定状态未见一致的新视觉命题 |",
       "| Q2 尚未表达 vs 一般防重复 | 羊图 B5 的项圈细节更准确，且仍有病句；街道与阳性浴室均未达到保质改善 |",
       "| Q3 尚未表达 vs 已表达 | 羊图 B5 产生蓝项圈与铃铛，B6 主要保留草地与羊的循环。尚无跨图保质优势 |",
       "| Q4 新内容真实提交 | 羊图 B4/B5 的蓝色项圈与铃铛进入最终文本；精确可映射坐标及首次完成时刻独立记录 |",
       "| Q5 是否自主看图 | B8 明示铃铛，后续相同事实不得算新增；B4/B5 指定项圈，蓝色和铃铛未在提示中给出且与原图一致，仍未隔离语言先验 |",
       "| Q6 全文语义冗余 | 逐图观察可变，语义比例下降需结合循环、语法及错误 |",
       "| Q7 原有视觉事实 | 逐图保留、损失分列，位置改变不等于事实改写正确 |",
       f"| Q8 保质降重 | B5 阳性图已审阅 {nvalid}/3，Level D {len(positive)}/{nvalid} |",
       f'| Q9 Veto 独立贡献 | B5 对 B4 已获得 {sum(r["terminal_ids_equal"] for r in b54)}/{len(b54)} 完全相同终点 IDs，当前未观察独立优势 |',
       "| Q10 互补 | 三个阳性状态中的语义目标条件与普通条件均无 Veto 终点变化。无保质互补证据 |",
       "| Q11 静态是否足够 | S4 已能在四状态提及对象，动态没有额外的保质优势。S4 自身也有错误或复述 |",
       "| Q12 EOT 与容量 | 首轮偏末位与窗口长度同行，内部 EOT 仍可写入，现有审计无法分离因果 |",
       "| Q13 区别普通 Prompt | 只有保质收益胜过同几何及静态对照才具备证据 |",
       f"| Q14 自动目标选择 | {gate}；不开发选择器 |",
       "| Q15 路线 | 现有证据只用于判断当前固定条件及一次 Veto 组合，不启动 PR10 |",
       "",
       "后续仍按何时识别风险、何种目标仍未表达、何种条件让合理候选真实提交来解释。生成器、停止规则及现有 阴性 Gate 原样保留。"]
    (HERE/"pr9m_report.md").write_text("\n".join(lines)+"\n")
    write_json("pr9m_research_gate.json",dict(M1="PASS_FROZEN_COHORT",M2="MEASURED" if totals["fixed_arms"]==24 else "PENDING",
      M3="COMPLETE_WITH_QUALITY" if not unresolved else "IN_PROGRESS",M4=gate,M5=gate,PR10="NOT_RUN",strict_T2M=False,
      B5_positive_reviewed=nvalid,B5_level_D=len(positive),M6="STOP_CURRENT_PROMPT_VETO_SCHEME_RETAIN_SINGLE_CASE_TARGET_CONTROL",formal=totals))


if __name__=="__main__":
    main()
