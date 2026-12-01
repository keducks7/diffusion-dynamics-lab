"""Render the L0 research report and image/text evidence from the offline tables."""
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median
import json
import os

from analyze_l0 import BASE, HERE, ROOT, read, lines, compact, sha, write_csv, FACT_HASH, CASE_HASH

EXTRA = {
    "051": ("原句有断裂和时态问题", "历史同状态 full span 缺测"),
    "069": ("原文有位置自相矛盾，重复水槽无法核实", "仍重复水槽，并新增马桶在自身右侧"),
    "066": ("原文有残句与相反的水槽左右关系", "水槽左右仍重复，并出现新的残句；末段马桶刷右侧仍保留"),
    "071": ("原文有孤立标点及摄像头复述", "历史同状态 full span 缺测"),
    "015": ("原文有缺词及 a awn 等异常", "同图 E14 来自 S32，与当前 S64 原始路径不等价"),
    "001": ("原文已将手中两面旗帜作不实归因，包含断句", "历史同状态 full span 缺测"),
    "059": ("原文 a is wearing 等句式不完整", "减少逐字整句，改成列表和未证实的手机用途，丢水泥地面"),
    "055": ("原文有日文误读、不可见起重机和冠词循环", "逐字重复消失，新增黄色屋顶错误，起重机命题近义重复"),
}


def table(headers, values):
    safe = lambda v: ("—" if v is None or v=="" else str(v)).replace("|", r"\|").replace("\n"," ")
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+
                     ["| "+" | ".join(safe(v) for v in row)+" |" for row in values])


def perc(x):
    return None if x is None else f"{x*100:.2f}%"


def roundn(x,n=2):
    return f"{x:.{n}f}"


def update_quality(controls):
    notes={}
    file=HERE/"deletion_quality_notes.tsv"
    for line in file.read_text().splitlines():
        case,c2,c3,c4=line.split("\t")
        orig,hist=EXTRA[case]
        notes[case]=dict(C0=orig,C1=hist,C2=c2,C3=c3,C4=c4)
    for row in controls:
        short=row["case"][-3:]
        arm=row["arm"]
        row["image_language_review"]=notes[short][arm]
        if row["status"]!="MEASURED_TEXT":
            row.update(grammar_review="NOT_AVAILABLE",anaphora_review="NOT_AVAILABLE",readability_review="NOT_AVAILABLE")
        elif arm=="C0":
            row.update(grammar_review="original defects recorded",anaphora_review="original baseline",
                       readability_review="original baseline")
        elif arm=="C1":
            row.update(grammar_review="historical branch with recorded defects",anaphora_review="compare full output",
                       readability_review="no verified quality gain")
        elif arm=="C2":
            row.update(grammar_review="pre-existing defects remain; no new broken clause found",
                       anaphora_review="no new unresolved reference found",
                       readability_review="shorter with less annotated redundancy; full quality unresolved")
        elif arm=="C3":
            row.update(grammar_review="whole sentence boundary retained",anaphora_review="prefix retains original antecedents",
                       readability_review="refer to matched length and retained redundancy")
        else:
            row.update(grammar_review="original defects retained; see edit-specific issue",
                       anaphora_review="context continuity reduced" if short in ("051","071","055") else "see deletion notes",
                       readability_review="ordinary content removed")
    return controls


def render_html(inventory, perimage, groups):
    css="""body{font:15px/1.6 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#182237}
    nav a{margin-right:.55em}article{margin:1.3rem 0;border-top:1px solid #cfd7de;padding:.8rem 0}
    img{max-width:100%;max-height:320px}pre{white-space:pre-wrap;background:#f2f4f7;padding:.8rem;border-radius:.35rem}
    summary{cursor:pointer;font-weight:600} li{margin:.18em 0}.meta{color:#4b586d}"""
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>L0 图文核查</title><style>'+css+'</style><h1>L0 · 真实图像、事实与删除核查</h1>',
            '<p>F 是图像冻结清单的支持事实，V 是清单外可见命题，U 未核实，E 与原图冲突，M 为衔接或元话语，A? 为断裂或不可判。'
            '英文全文与标注均为原文只读复核或文本删除。词面与事实口径分开。</p>']
    page.append("<nav>"+ " ".join(f'<a href="#case{a["panel_index"]}">{escape(a["case"][-3:])}</a>' for a in inventory)+"</nav>")
    for r in inventory:
        i=r["panel_index"]
        case=r["case"]
        image=BASE/r["image"].removeprefix("./")
        assert sha(image)==r["image_sha256"]
        url=os.path.relpath(image,HERE)
        page.append(f'<article id="case{i}"><h2>{escape(case)} · COCO {r["image_id"]}</h2><img src="{escape(url,quote=True)}" alt="COCO 原图">')
        page.append('<details><summary>冻结事实清单与 E8 原五锚点</summary><ul>')
        page.extend(f'<li>{escape(a["fact_id"])} · {escape(a["type"])} · {escape(a["proposition"])}</li>' for a in r["frozen_reference"])
        page.append('</ul><p class="meta">E8 五锚点：'+escape(" / ".join(r["legacy_five_anchors"]))+'</p></details>')
        for s in perimage[i]:
            page.append(f'<details><summary>{escape(s["condition"])} · 冻结支持事实 {s["supported_frozen_facts"]}/{s["frozen_fact_denominator"]} · '
                        f'冗余 {perc(s["semantic_redundancy_fraction"]) or "不可评估"}</summary>')
            for item in s["proposition_evidence"]:
                evidence=", ".join(item["codes"])
                state=item["supporting_sentence_complete_by_forward"]
                page.append(f'<p><strong>#{item["sentence"]}</strong> {escape(item["text"].strip())}<br><span class="meta">{escape(evidence)} · 证据句完成上界 {state}</span></p>')
            page.append('</details>')
        if case in groups:
            page.append('<h3>Oracle Deletion 固定对照</h3>')
            for a in groups[case]:
                label=a["arm"]+" · "+a["status"]
                if a.get("effective_tokens_reencoded") is not None:
                    label+=f' · {a["effective_tokens_reencoded"]} Token'
                page.append(f'<details><summary>{escape(label)}</summary><p>{escape(a["image_language_review"])}</p>')
                if a.get("version_text"):
                    page.append(f'<pre>{escape(a["version_text"])}</pre>')
                if a.get("edit_char_intervals"):
                    page.append('<ul>')
                    page.extend(f'<li>删除句 {d["sentence"]}，字符 {d["chars"]} · {escape(d["text"].strip())}</li>' for d in a["edit_char_intervals"])
                    page.append('</ul>')
                page.append('</details>')
        page.append('</article>')
    (HERE/"l0_quality_review.html").write_text('\n'.join(page+["</html>\n"]))


def main():
    analysis=read(HERE/"analysis.json")
    inventory=lines(HERE/"l0_visual_fact_inventory.jsonl")
    semantics=analysis["semantics"]
    controls=update_quality(analysis["controls"])
    write_csv("l0_oracle_deletion_results.csv",controls)
    group=defaultdict(list)
    perimage=defaultdict(list)
    for r in semantics: perimage[r["panel_index"]].append(r)
    for r in controls: group[r["case"]].append(r)
    render_html(inventory,perimage,group)
    c2=[r for r in controls if r["arm"]=="C2"]
    comparisons=[]
    quality_gate=[]
    for case, records in group.items():
        r={z["arm"]:z for z in records}
        b=r["C2"]; p=r["C3"]; o=r["C0"]; q=r["C4"]
        near=p["within_8_tokens_of_c2"]
        fact_win=len(b["frozen_facts_lost"])<len(p["frozen_facts_lost"])
        both=b["semantic_redundancy_fraction"]<p["semantic_redundancy_fraction"] and fact_win
        quality_gate.append(near and both and not b["frozen_facts_lost"] and not b["extra_supported_lost"])
        arm_value=lambda a,k: a.get(k,"—")
        lengths=" / ".join(str(arm_value(r[arm],"effective_tokens_reencoded")) for arm in ("C0","C1","C2","C3","C4"))
        repetition=" / ".join(str(arm_value(r[arm],"formal_r3_pairs")) for arm in ("C0","C1","C2","C3","C4"))
        loss=" / ".join(str(len(r[arm]["frozen_facts_lost"])) if "frozen_facts_lost" in r[arm] else "—"
                        for arm in ("C0","C1","C2","C3","C4"))
        comparisons.append((case[-3:],lengths,p["length_difference_from_c2"],q.get("length_difference_from_c2"),loss,
                             repetition,perc(o["semantic_redundancy_fraction"]),perc(b["semantic_redundancy_fraction"]),
                             b["image_language_review"]))
    matched=sum(r["within_8_tokens_of_c2"] for r in controls if r["arm"]=="C3")
    assert sum(quality_gate)==1
    nremoved=[r["removed_tokens_from_c0_text"] for r in c2]
    b_rows=[]
    for cfg in ("L64_S16","L128_S32","L256_S64","L64_S32","L256_S32"):
        g=[r for r in semantics if r["condition"]==cfg]
        av=lambda k: mean(r[k] for r in g if r[k] is not None)
        b_rows.append((cfg,len(g),roundn(av("effective_length")),roundn(av("supported_frozen_facts")),
                      perc(av("frozen_coverage")),roundn(av("frozen_correct_facts_per100_effective_tokens")),
                      perc(av("semantic_redundancy_fraction")),perc(av("confirmed_redundancy_fraction")),
                      f'{roundn(av("erroneous_mentions"))} / {roundn(av("unsupported_mentions"))}',
                      f'{sum(r["word_r1_present"] for r in g)} / {sum(r["word_r2_present"] for r in g)} / {sum(r["formal_r3_present"] for r in g)}'))
    pair_groups=defaultdict(list)
    for item in analysis["paired"]:
        pair_groups[(item["design"],item["A"],item["B"])].append(item)
    path_label={"fixed_nominal_four":"固定名义每步4 Token","fixed_nominal_32_forwards":"固定名义32步",
                "same_capacity_64":"同L64","same_capacity_256":"同L256"}
    pair_rows=[]
    for (kind,x,y),rows in pair_groups.items():
        delta=[r["supported_frozen_facts_delta"] for r in rows]
        dist=Counter((d>0)-(d<0) for d in delta)
        pair_rows.append((path_label[kind],x+" → "+y,len(rows),f"{dist[1]} / {dist[0]} / {dist[-1]}",
                          f"{mean(delta):+.2f}",roundn(mean(len(r["added_frozen_facts"]) for r in rows)),
                          roundn(mean(len(r["lost_frozen_facts"]) for r in rows))))
    exact=[p for r in semantics for p in r["exact_evidence_phrase_completion"]]
    timed=(sum(r["fact_support_sentences_timed"] for r in semantics),sum(r["fact_support_sentences_total"] for r in semantics))
    nvalid=sum(p["status"]=="EXACT_ATTESTED_PHRASE" for p in exact)
    lead=[
      "# L0 · 固定生成容量、视觉事实与可删除冗余","",
      "**现有证据支持长输出中存在可删除冗余。对比近等长截断，保留更多冻结事实且减少冗余的例子只有一张，未通过进入可变长度方法开发的门槛。**",
      "E14 仍按原停止条件结束。L0 独立归档，不新增模型 Forward，未启动 E15 或 L0-D。","",
      "## L0-A · 结束符的模型预测与实现","",
      table(["测量","实测或代码依据","边界"],[
        ("F1 末位 EOT 首次写入","120/120","24条L128仅观察已提交末位及其概率"),
        ("F1 完整分布中只有末位 EOT 为 Top-1","96/96","其它位置最大概率 9.28×10⁻⁶；raw EOS/EOT logits MISSING"),
        ("正文达到 L−1","119/120","017 L256/S64 在 F56 写位置113 EOT，F57 提前结束"),
        ("结束何时生效","已提交 EOT 出现且其前无 MASK 时结束","固定容量决定候选位置，采样器未预写末位 EOT"),
      ]),"",
      "训练行为与停止规则无法从现有反事实中独立分解。具体 Token ID、代码定位、逐位概率和 017 的尾部处理见专项审计。 [结束符实现审计](l0_eos_implementation_audit.md) · [时间线](l0_eos_timeline.csv)","",
      "## L0-B · 五种自然配置的配对语义容量","",
      table(["配置","图","有效 Token 均值","冻结正确事实 / 图","覆盖率","正确事实 / 百 Token","语义冗余","仅正确事实的冗余","错误 / 未核实提及 / 图","R1 / R2 / 正式R3阳性图"],b_rows),"",
      "原图审阅先冻结 24 图的 261 条可核实命题，再采用相同索引标注所有 120 条文本。物体、数量、属性、关系、动作和场景按事实 ID 审阅。分母为各图冻结条数，覆盖率以图为单位取平均。对同一事实的跨句再提及记作重复，同一命题的字面复现和跨句改写分别标注。分母为有可辨认视觉命题的提及次数，包含标明未核实及与图像冲突的命题；另报告仅正确事实的口径。"
      "语言衔接和不可判残片单列。单句内循环、同句同命题多次重复和无法解析的残串主要反映在 R1/R2 上。清单外可核实标签在审阅证据中保留，容量主表聚合冻结事实。错误/未核实为提及次数，重复出现可以叠加。此为助手定性标注，覆盖集合和判读均不是独立人工金标准。","",
      "E8 的五锚点继续逐输出归档。五个配置按 L64/S16、L128/S32、L256/S64、L64/S32、L256/S32 排列的原均值分别为 1.125、3.375、3.125、1.000、2.125/5。 [冻结事实清单](l0_visual_fact_inventory.jsonl) · [逐输出与命题证据](l0_semantic_capacity.csv) · [E8 旧锚点](../E8/e8_visual_fact_coverage.csv)","",
      table(["比较口径","A → B","配对图","事实增加 / 持平 / 减少","每图净变化","每图新增","每图丢失"],pair_rows),"",
      "固定名义每轮 4 Token，从 L64 到 L128 的独立正确事实明显增加；再到 L256，平均仅多 0.21 条，同时事实往往替换，且冗余均值更高。固定名义 32 步时，L128 到 L256 的支持事实反降，R1 24/24，词面退化挤压了可解释的命题。"
      "较少的可核实或错误提及有时来自大量残串，不能按更少幻觉解释。不同路径下 NFE、名义提交配额和生成窗口变化分别记账。017 的 S64 实际 NFE 为57。 [配对明细](l0_paired_length_comparison.csv)","",
      f"按严格 Token 回环及保存的首写时间，{timed[0]}/{timed[1]} 个含支持事实的证据句获得完整句写入时间上界。{nvalid}/{len(exact)} 个手工标定证据短语可定位到精确 Token 完成步，其它标 MISSING。"
      "例如 066 的末段马桶刷右侧短语在 F16 已完成，阅读顺序却位于末尾。句子时间上界和明确短语完成步分列。","",
      "## L0-C · 同一原文的 Oracle Deletion 对照","",
      "冻结前使用 E8 原始正式 R3 阳性标签，按面板序选全部八条合格 L256/S64，排除 022、007。C2 只删除后出现且完整闭合、规范化词序与事实标签均等同的句子，保留第一次出现。"
      "C3 选择与 C2 重编码长度差最小的闭句前缀；C4 从含独立已支持事实且与重复签名无关的普通句中选最近长度。C1 验收相同原始 IDs、图像、Prompt、S64 的原生后缀及合法历史输出，只复用 E10-D Full-span、无 Hold，共四图。"
      "同图但不同状态的 E14 不算可用历史 C1。所有长度对照用同一 Tokenizer 离线重编码，原生及历史实际 ID 长度在附表单列。","",
      table(["图","C0/C1/C2/C3/C4 长度","C3−C2 Token","C4−C2 Token","各臂丢失冻结事实数","各臂正式R3句对","C0 冗余","C2 冗余","C2 图文核查"],comparisons),"",
      f"C2 在八图均保留原文已标注的正确事实和清单外可核实标签，全部减少语义重复提及，删去 {min(nremoved)}–{max(nremoved)} 个重编码 Token（中位 {median(nremoved):.1f}）。这反映按重复签名选择删除的可行性。"
      f"以绝对长度差≤8 Token 为近等长描述性标准，C3 有 {matched}/8 图可比，其中 001 与 C2 逐字符相同。只有 066 同时出现 C2 比 C3 保留更多冻结事实、降低语义冗余。"
      "069 和 015 的选删比近等长前缀减少更多冗余，但保留的冻结事实数量相同。059 的前缀丢失清单外的墙面暖色信息，长度差10 Token，作为弱线索保留。"
      "C4 是按会牺牲普通信息的方式选取，结果展示不同内容的去除后果。015 无合格句，069 与 059 的 C4 长度差分别为 117 与17，不作等长对照。"
      "C2 没有新增已复核的指代断裂，原先病句、错误视觉陈述和同义复述仍可保留。 [原文与删除坐标](l0_oracle_deletion_results.csv) · [逐图全文核查](l0_quality_review.html)","",
      "## 统一判断与后续决策","",
      table(["问题","判断","依据"],[
        ("1. 末位 EOT 来自哪里","SUPPORTED · 观察路径","完整窗口条件下模型极高概率预测末位 EOT，采样提交与终止规则将该偏好转化为 L−1 输出。独立的训练与实现归因仍未知。"),
        ("2. 更长窗口是否增加独立正确事实","INCONCLUSIVE · 超过 L128","短到中等窗口增加支持事实，L128→L256 的方向取决于 S 和配额。长输出可增加冗余与未核实提及。"),
        ("3. 是否存在可删的语义冗余","SUPPORTED · 预选八图","保守 Oracle 逐例保持已标注正确事实，八图均减少被标注的复述。"),
        ("4. 针对性删除是否优于近等长截断","INCONCLUSIVE","066 同时达到事实保留与更少冗余。其余近等长案例的事实优势没有复现。"),
        ("5. 等长度局部修订是否值得切换为可变长度","INCONCLUSIVE","删除与固定态重新生成的操作不同，只有4图历史 C1 可复用，目标跨度与成本也不同。"),
        ("6. 能否进入新方法开发","NOT_SUPPORTED · 本轮 Gate","多独立近等长案例的联合优势条件未满足，停止当前算法开发。本轮未执行 L0-D。"),
      ]),"",
      "固定生成容量与可用视觉信息量的不匹配继续作为待验证假说。归档预先冻结的面板、原始证据和未匹配对照已保留。 [运行清单](l0_manifest.json)",""
    ]
    (HERE/"l0_report.md").write_text("\n".join(lead))
    old=BASE/"E8"
    upstream=ROOT/"backups/server22648_20261101_before_reboot/code_snapshot/project/runtime/p1/llada_v_native/train/llava/model/language_model/modeling_llada.py"
    current=ROOT.parent/"diffusion-dynamics-lab/runtime/lladav/train/llava/model/language_model/modeling_llada.py"
    assert sha(current)==read(old/"panel.json")["source_lock"]["live_original_sampler_sha256"]
    pinned=read(old/"e8_manifest.json")
    frozen_sources=[old/n for n in ("e8_length_generation.jsonl","e8_visual_fact_coverage.csv","quality_facts.json","quality_facts_seal.json",
                                             "e8_manifest.json","panel.json","seal.json","length_worker.py","runtime_e8.py","length_stats.json")]
    for f in frozen_sources:
        if f.name in pinned["deliverable_sha256"]:
            assert sha(f)==pinned["deliverable_sha256"][f.name], f
    source_paths=frozen_sources+[upstream,current,BASE/"E10/plan.json",BASE/"E10/e10_manifest.json",
                                 BASE/"E10/e10_independent_span_controls.csv",BASE/"E14/e14_manifest.json"]
    source_paths.extend(BASE/"E10/evidence/run"/f"{r['case']}_D.json" for r in controls if r["arm"]=="C1" and r["status"]=="MEASURED_TEXT")
    files=("l0_eos_implementation_audit.md","l0_eos_timeline.csv","l0_visual_fact_inventory.jsonl","l0_semantic_capacity.csv",
           "l0_paired_length_comparison.csv","l0_oracle_deletion_results.csv","l0_quality_review.html","l0_report.md",
           "oracle_case_freeze.json","proposition_annotations.tsv","deletion_quality_notes.tsv","analyze_l0.py","report_l0.py")
    result=dict(experiment="L0 Semantic Capacity Mismatch and Variable-length Revision",date_local="2026-11-29",
                status="complete_fixed_offline_scope",new_model_forwards=0,new_gpu_forwards=0,E14="closed_preserved",E15="NOT_STARTED",
                methods_development="STOPPED_GATE_NOT_MET",L0_D="NOT_RUN",EOS={ "config_eos":126081,"stop_eot":126348,"mask":126336 },
                E8_settings=pinned["model"], frozen_reference_sha256=FACT_HASH, case_selection_sha256=CASE_HASH,
                reference_facts=sum(len(row["frozen_reference"]) for row in inventory), images=len(inventory),
                paths=len(semantics),comparison_rows=len(analysis["paired"]),control_rows=len(controls),
                c3_approximate_limit_tokens=8, matched_prefix_evidence=matched,
                strict_gate_supporting_independent_images=sum(quality_gate),
                quality_source="image-first facts then assistant proposition and deletion review; exploratory, no independent human reviewer",
                tokenization_and_timing={"sentence_upper_bounds":timed,"exact_phrase":nvalid,"exact_phrase_candidates":len(exact)},
                source_sha256={os.path.relpath(f,HERE):sha(f) for f in source_paths},
                deliverable_sha256={n:sha(HERE/n) for n in files})
    (HERE/"l0_manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(len(semantics),len(controls),matched,sum(quality_gate),nvalid)

if __name__=="__main__":
    main()
