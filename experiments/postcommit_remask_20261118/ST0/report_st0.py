"""Summarize measured ST0 pairs and distinguish deployment from experiment results."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from analyze_st0 import HERE, EVIDENCE, RESUME, HEADROOM, HEADROOM_22986, GPU0_22986, MISSING, atomic, read, sha, table

ARMS=("P1","P2")
LENGTHS=(128,256)


def known(values):
    return [v for v in values if isinstance(v,(int,float))]


def format_mean(values,digits=2):
    x=known(values)
    return f"{mean(x):.{digits}f}" if x else "MISSING"


def status(r,n):
    if isinstance(r.get(n),dict):
        d=r[n]
        if d["status"]=="REACHED":
            return f"F{d['forward']}（余 {d['remaining_forward']}）"
        if d["status"]==MISSING and d.get("latest_verified_upper_bound") is not None:
            return f"MISSING · 上界 F{d['latest_verified_upper_bound']}"
        return d["status"]
    return "MISSING"


def report(plan,panel,result,eot,timeline,pairs,quality,complete):
    previous=read(HERE/"evidence_22986_resource_abort/launcher_state.json")
    state_file=EVIDENCE/"launcher_state.json"
    scheduler=read(state_file) if state_file.exists() else {}
    recovery_state=read(RESUME/"launcher_state.json") if (RESUME/"launcher_state.json").exists() else {}
    headroom=read(HEADROOM/"launcher_state.json") if (HEADROOM/"launcher_state.json").exists() else {}
    handover_path=HEADROOM/"handover_to_22986.json"
    handover=read(handover_path) if handover_path.exists() else {}
    on22986=HEADROOM_22986/"launcher_state.json"
    active_22986=read(on22986) if on22986.exists() else {}
    gpu0_file=GPU0_22986/"launcher_state.json"
    gpu0=read(gpu0_file) if gpu0_file.exists() else {}
    weight_pairs={}
    for name,path in (("A800-80G",HEADROOM),("22986",GPU0_22986 if gpu0 else HEADROOM_22986)):
        fp=path/"weight_verification.json"
        if fp.exists():
            lock=read(fp)
            weight_pairs[name]=sorted(tuple(row[k] for k in ("model","name","size","sha256")) for row in lock["verified"])
    parity=dict(verified_weight_files=len(weight_pairs.get("22986",[])),
                equal_archived_file_hashes=(weight_pairs["A800-80G"]==weight_pairs["22986"]
                                             if len(weight_pairs)==2 else MISSING),
                software_lock=plan["environment"],sampler_lock=plan["source_lock"],
                model_and_prefill_precision="FP16", attention_implementation="SDPA")
    approved=[r for r in result if r["status"]=="MEASURED_NATIVE"]
    reviewed=[r for r in approved if r["visual_fact_annotation_status"]=="ASSISTANT_IMAGE_REVIEWED"]
    paired=[r for r in pairs if r["status"]=="MEASURED"]
    progress=f"{len(approved)}/32 原生路径通过保存结果复核，事实审阅 {len(reviewed)}/32。"
    phase=active_22986.get("stage",handover.get("stage",headroom.get("stage",recovery_state.get("stage",scheduler.get("stage","UNKNOWN")))))
    phase=gpu0.get("stage",phase)
    final=(complete is not None and len(approved)==len(reviewed)==32 and phase=="complete")
    text=[
        "# ST0 · 语义完成与序列完成","",
        "**"+progress+"**","",
        "E14 和 L0 已按原停止条件收尾。ST0 使用独立面板和配对协议。本轮未执行 E15、L0-D，未引入提前停止或动态压缩。","",
        "## ST0-A · 固定图像、事实及输入","",
        f"按冻结种子从 {len(read(HERE/'selection.json')['eligible_pool'])} 张候选中选出 8 图，排除 E1–E14/L0 的重点开发样本，以及曾用于 P4-A 单例恢复的图 68050。"
        "这些图可能曾出现在全量原生评测中。它们来自同一 COCO100 池且没有使用原先生成质量选样。","",
        table(["图 ID","原数据序号","简要任务所需事实","详细任务所需事实","详细独有"],
              [(r["image_id"],r["source_index"],5,len(r["facts"]),len(r["facts"])-5) for r in panel]),"",
        f"- **P1（18 Token）** {panel[0]['prompts']['P1']['text']}\n"
        f"- **P2（18 Token）** {panel[0]['prompts']['P2']['text']}","",
        "同一个聊天模板和图像位置。两种文本的措辞、指令强度及具体语义有意不同。独立 Tokenizer 检验为 18 对 18。"
        "GPU 路径另验收整个输入位置、视觉 Token 范围及实际 ID 长度。所需核心事实是完整集合的真子集。"
        "L=B=128/S32 与 L=B=256/S64，每图四条，温度 0，seed 0，原生置信度提交。"
        "F1 概率和排名取自同次真实 Forward 的屏蔽后 logits。使用 EOT 126348 的原生停止串，提示词没有指令强制结束符或输出 Token 数。"
        "当前入口只旁路读状态，不更改模型权重、Logits、配置或选择。 [清单](st0_prompt_and_fact_inventory.jsonl) · [执行入口](worker.py)","",
        "## 执行证据","",
        table(["尝试","状态","保存正式路径","证据"],[
            ("22986 0号卡（共享）","RESOURCE_ABORT",0,
             f"启动后余量 {previous['resource_abort']['free_MiB']} MiB 低于 4096；本研究进程被保护停止。未见原生等价断言失败。"),
            ("A800-80G 0号卡",scheduler.get("stage","UNKNOWN"),
             sum(r["host_in_evidence"]=="A800-80G" for r in approved),
             f"准入 27,000 MiB、持续30秒。低显存停止时余 {((scheduler.get('resource_abort') or {}).get('free_MiB','—'))} MiB。"),
            ("22986 0号卡（内存恢复）",recovery_state.get("stage","UNKNOWN"),
             sum((RESUME/"run"/(r["path"]+".json")).exists() and
                 not (EVIDENCE/"run"/(r["path"]+".json")).exists() for r in approved),
             f"语言阶段卸载不再调用的视觉编码器，释放约759 MiB；仍在保存新路径前触发保护，余 {((recovery_state.get('resource_abort') or {}).get('free_MiB','—'))} MiB。"),
            ("A800-80G 高余量续跑",handover.get("stage",headroom.get("stage","UNKNOWN")),
             sum(r["status"]=="MEASURED_NATIVE" and (HEADROOM/"run"/(r["path"]+".json")).exists()
                 and not (EVIDENCE/"run"/(r["path"]+".json")).exists() for r in result),
             "维持 32,000 MiB 持续 60 秒准入。无子进程时退出等待器，避免跨主机重复领取。"),
            ("22986 高余量续跑",active_22986.get("stage",MISSING),
             sum((HEADROOM_22986/"run"/(r["path"]+".json")).exists() and
                 not (EVIDENCE/"run"/(r["path"]+".json")).exists() for r in approved),
             f"复用 3 条归档，新增 16 条。该次运行保护停止时全卡剩余 {((active_22986.get('resource_abort') or {}).get('free_MiB','—'))} MiB。"),
            ("22986 0号卡续跑",gpu0.get("stage",MISSING),
             sum((GPU0_22986/"run"/(r["path"]+".json")).exists() and
                 not (HEADROOM_22986/"run"/(r["path"]+".json")).exists() for r in approved),
             "复用 19 条逐条核过 SHA 的路径。准入与运行保护维持 32,000 MiB / 60 秒和 4,096 MiB。"),
        ]),"",
        "两次 22986 历史资源停止与 A800 未保存尾部的 Forward 计数均为 MISSING。"
        "A800 三条原生路径按 SHA 原样纳入。机制分析使用真实保存的原生 Forward、提交和返回 IDs。"
        "跨主机配对在表中保留来源和 GPU UUID，单独展示。软件版本、预填充/模型精度和采样器锁一致时，仍保留硬件和共享负载差异。"
        f"两机归档权重逐文件 SHA 一致性为 {parity['equal_archived_file_hashes']}（{parity['verified_weight_files']} 个文件）。 "
        "[22986 启停证据](evidence_22986_resource_abort/launcher_state.json)","",
        "## ST0-B · 结束表现及事实需求响应","",
        table(["配置","保存 / 计划","首步末位EOT","最终有效长度均值","实际Forward均值","核心事实均值","详细独有事实均值","正确事实/百Token","语义冗余均值","R1/R2/正式R3阳性"],[
            (f"L{l} {p}",f"{len(group)}/8",
             f"{sum(z['first_eot_forward']==1 and z['first_eot_position']==l-1 for z in group)}/{len(group)}" if group else MISSING,
             format_mean(z.get("effective_length") for z in group),
             format_mean(z.get("actual_forward") for z in group),
             format_mean(z.get("core_facts") for z in group),
             format_mean(z.get("detail_only_facts") for z in group),
             format_mean(z.get("correct_frozen_facts_per100_tokens") for z in group),
             format_mean(100*z["semantic_redundancy_fraction"] for z in group if isinstance(z.get("semantic_redundancy_fraction"),(int,float))),
             "/".join(str(sum(z[k] for z in group)) for k in ("r1","r2","formal_r3")) if group else MISSING)
            for l,p in [(l,p) for l in LENGTHS for p in ARMS]
            for group in [[z for z in approved if z["length"]==l and z["prompt"]==p]]
        ]),"",
        "主判断只用同图、相同 L/S 的 P1/P2 配对。P1 自己的小分母和 P2 大分母的‘任务覆盖率’不能用作操纵是否奏效的唯一标准。"
        "两臂在相同核心与详细独有集合上比较，同时保留各自目标覆盖率、视觉事实密度和错误/未核实项。"
        "语义冗余按已标注命题的重复提及 / 全部可辨认命题提及测量，错误和未核实标签保留。R1/R2 与正式闭句 R3 分列，碎片不可解释时另外计数。"
        "视觉标签为逐图助手审阅。画面事实集合和可接受表述覆盖有限。提示词差异不只改变需求，还可能改变词汇、语体或模型先验。"
        "跨长度比较只作辅助。 [F1 分布](st0_eot_distribution.csv) · [逐路径](st0_generation_results.csv) · [同图配对](st0_paired_semantic_demand.csv)",""
    ]
    if paired:
        pr=[]
        for l in LENGTHS:
            for same, label in ((True,"同主机"), (False,"跨主机")):
                group=[p for p in paired if p["length"]==l and p["same_host"]==same]
                if not group:
                    continue
                g=[p for p in group if p["pair_quality_status"]=="REVIEWED"]
                eot_same=sum(isinstance(p["first_eot_position_p1"],int) and
                             p["first_eot_position_p1"]==p["first_eot_position_p2"] and
                             p["first_eot_forward_p1"]==p["first_eot_forward_p2"] for p in group)
                def wins(k):
                    deltas=known(r[k+"_p2_minus_p1"] for r in g)
                    return "/".join(str(sum((x>0)-(x<0)==direction for x in deltas))
                                    for direction in (1,0,-1)) if deltas else MISSING
                pr.append((l,label,len(group),len(g),f"{eot_same}/{len(group)}",wins("core_facts"),
                           wins("detail_only_facts"),wins("correct_frozen_facts_per100_tokens"),
                           wins("semantic_redundancy_fraction")))
        text.extend([table(["窗口","配对来源","完整对数","图文已审阅对数","首次EOT同位置同轮","核心事实↑/平/↓",
                            "详细独有事实↑/平/↓","每百Token事实↑/平/↓","语义冗余↑/平/↓"],pr),""])
    text.extend([
        "## ST0-C · 事实提交时间","",
        "使用最终输出中的已核对视觉命题，离线将其证据定位到原始 Token。只有完整或可证的局部回环、合法词界、原始生成态与真实提交记录同时成立时计入。"
        "提交完成步是对应证据最后一个 Token 的首写。目标覆盖率按冻结事实分母。"
        "最终确认事实不足阈值为 NOT_REACHED。最终已出现而时间映射不足为 MISSING，绝不按未达到处理。"
        "覆盖不全时保留上下界。阈值 80% 只是描述，位置靠前也未必先提交。","",
        table(["路径","COCO ID","目标正确事实 / 分母","T80","T100","Tlast","Tseq","Tseq−T100","占Tseq","Tseq−Tlast"],[
            (r["path"],r["image_id"],
             f"{r['correct_task_facts']}/{r['task_required_facts']}" if "correct_task_facts" in r else MISSING,
             status(r,"time_80"),status(r,"time_100"),status(r,"time_last"),r.get("actual_forward",MISSING),
             r.get("tseq_minus_t100",MISSING),
             f"{r['tseq_minus_t100_ratio']:.2%}" if isinstance(r.get("tseq_minus_t100_ratio"),(int,float))
                 else r.get("tseq_minus_t100_ratio",MISSING),
             r.get("post_last_fact_observation_interval",MISSING)) for r in result]),"",
        "Tlast 是各独立可核实正确命题首次完成时间的最大值；已出现命题的后续复述单独计数。"
        "Tseq−Tlast 仅是最后新正确事实后的观察间隔。T100 未达到为 NOT_REACHED，无法确定时刻为 MISSING。"
        "提交完成采用证据跨度；连续前缀从生成区第一个位置起，到首个 MASK 为止，使用词界与原始 Token 回环验证其中能定位的事实。"
        "阈值后的未对齐命题单列；观察间隔未验证可删除计算或实际加速。"
        " [事实覆盖时间线](st0_fact_completion_timeline.csv) · [图文对照](st0_quality_review.html)","",
        "## 统一判断与停止条件",""
    ])
    priority=next((r for r in reviewed if str(r["image_id"])=="70125" and r["length"]==128 and r["prompt"]=="P1"),None)
    if priority:
        evidence=[]
        for label,name in (("T80","80"),("T100","100"),("Tlast","last")):
            d=priority[f"time_{name}"]; post=priority[f"after_{name}"]
            fields=("needed_correct_first_attested","additional_correct_first_attested","observed_redundant_after",
                    "contradicted_mentions_after","unverifiable_mentions_after","fact_or_assertion_occurrences_unmapped")
            evidence.append((label,d.get("forward",d["status"]),*(post.get(k,MISSING) if isinstance(post,dict) else MISSING for k in fields),
                             d.get("total_mask_after",MISSING),d.get("contiguous_body_prefix_tokens",MISSING),
                             ",".join(d.get("target_facts_in_verified_prefix",[])) or "—"))
        text[-2:-2]=[
            "### 70125 · L128 / P1","",
            table(["时点","Forward","后续必要事实","后续额外事实","后续正确事实复述","后续错误","后续未核实","未映射","剩余MASK",
                   "连续前缀Token","前缀证据覆盖"],evidence),"",
            "F14 后仍有一条必要事实形成。到 F22，五条所需事实的证据均已提交，其中三条位于当时的连续前缀。"
            "原生继续到 F32。剩余 MASK 的完整零基位置和命题完成步见时间线。","",
        ]
    if final:
        groups=[]
        for l in LENGTHS:
            for p in ARMS:
                rows=[r for r in reviewed if r["length"]==l and r["prompt"]==p]
                full=[r for r in rows if isinstance(r["t100"],int)]
                gaps=[r["tseq_minus_t100"] for r in full]
                groups.append((l,p,len(rows),sum(isinstance(r["t80"],int) for r in rows),len(full),
                               sum(r["t100"]=="NOT_REACHED" for r in rows),sum(r["t100"]==MISSING for r in rows),
                               sum(gap>0 for gap in gaps),median(gaps) if gaps else MISSING,
                               sum(r["post_last_fact_observation_interval"]>0 for r in rows
                                   if isinstance(r["post_last_fact_observation_interval"],int))))
        early=[r for r in reviewed if isinstance(r.get("tseq_minus_t100"),int) and r["tseq_minus_t100"]>0]
        early_images={r["image_id"] for r in early}
        only_redundant_or_errors=[]
        for r in early:
            post=r["after_100"]
            if (not post["fact_or_assertion_occurrences_unmapped"] and not post["additional_correct_first_attested"]
                    and sum(post[k] for k in ("observed_redundant_after","contradicted_mentions_after",
                                             "unverifiable_mentions_after"))):
                only_redundant_or_errors.append(r)
        fact_limited_images={r["image_id"] for r in only_redundant_or_errors}
        same_host=[p for p in paired if p["same_host"]]
        def directions(metric):
            deltas=known(p[f"{metric}_p2_minus_p1"] for p in same_host)
            return tuple(sum((d>0)-(d<0)==direction for d in deltas) for direction in (1,0,-1))
        core_up,core_flat,core_down=directions("core_facts")
        detail_up,detail_flat,detail_down=directions("detail_only_facts")
        density_up,density_flat,density_down=directions("correct_frozen_facts_per100_tokens")
        red_up,red_flat,red_down=directions("semantic_redundancy_fraction")
        terminal_f1=sum(r["first_eot_forward"]==1 and r["first_eot_position"]==r["length"]-1 for r in reviewed)
        rank_shift=sum(p["positions_with_different_eot_rank"]>0 for p in paired)
        max_shift=max(p["first_eot_profile_max_abs_delta"] for p in paired)
        facts_rows=[]
        for r in early:
            mark,post=r["time_100"],r["after_100"]
            retained=mark["target_facts_in_verified_prefix"]
            facts_rows.append((r["image_id"],r["path"],r["t100"],r["tlast"],r["tseq"],r["tseq_minus_t100"],
                               f"{r['tseq_minus_t100_ratio']:.2%}",post["additional_correct_first_attested"],
                               post["observed_redundant_after"],post["contradicted_mentions_after"],
                               post["unverifiable_mentions_after"],
                               len(retained) if isinstance(retained,list) else MISSING,mark["contiguous_body_prefix_tokens"]))
        text.extend([
            table(["L","Prompt","路径","T80可定时","T100可定时","T100未达","T100时间缺失","T100早于Tseq",
                   "差距中位数（已达）","Tlast早于Tseq"],groups),"",
            table(["图ID","路径","T100","Tlast","Tseq","差距","占步数","后续额外正确事实","复述","错误","未核实","前缀目标事实","前缀Token"],
                  facts_rows),"",
            f"观察到 {len(early)} 条路径、{len(early_images)}/8 张独立图的 T100 早于 Tseq。"
            f"其中 {len(only_redundant_or_errors)} 条路径、{len(fact_limited_images)}/8 张图在 T100 后有复述、错误或未核实提及，"
            "且未观察到新增正确事实。"
            "其余时序脱节路径仍可能补充正确细节。连续前缀保留事实的数量可能少于已在分散位置提交的事实。","",
            table(["问题","判断","实测依据"],[
                ("Q1 同窗口下任务需求是否改变结束行为","NOT_SUPPORTED（提交位置和时刻）",
                 f"首轮排名在 {rank_shift}/{len(paired)} 对中有变化，首轮位置概率的跨对最大绝对差 {max_shift:.3g}。"
                 f"{terminal_f1}/{len(reviewed)} 路径仍在 F1 提交末位 EOT。各路径的收尾位置和有效长度均见 ST0-B。"),
                ("Q2 低需求是否产生更多语义冗余","NOT_SUPPORTED（当前面板）",
                 f"同主机 P2−P1 冗余比例升/平/降为 {red_up}/{red_flat}/{red_down}。"),
                ("Q3 P2 是否提高正确事实密度","NOT_SUPPORTED（当前面板）",
                 f"同主机核心事实增/平/减 {core_up}/{core_flat}/{core_down}，详细独有事实 {detail_up}/{detail_flat}/{detail_down}，"
                 f"每百 Token 冻结正确事实 {density_up}/{density_flat}/{density_down}。"),
                ("Q4 早期完成与后续内容","SUPPORTED（时序现象） / INCONCLUSIVE（后续主要冗余）",
                 f"早期完成见 {len(early_images)} 张图；后续只观察到复述、错误或未核实提及的完整映射见 {len(fact_limited_images)} 张图。"),
                ("Q5 是否具备语义提前终止开发证据","INCONCLUSIVE",
                 "P2 未稳定提高详细独有事实；早完成并不保证连续前缀完整保留任务事实，后续也可增加正确细节。"),
            ]),"",
            "冻结事实是基于图像的有限参照，事实审阅由助手完成。四种路径来自同一组图，按独立图计数，配对方向只用描述统计。"
            "局部概率和末位 EOT 的观察适用于当前两种窗口与这对提示词。"
            "按 ST0 停止条件收尾。","",
            f"保存的 32 条原生路径共 {complete['actual_language_forwards']} 次语言 Forward。"
            f"最终续跑新增 {complete['newly_executed_nfe']} 次，复用 {complete['archived_carry_nfe']} 次，另记录 "
            f"{complete['visual_preparations_new']} 次新视觉预填充，额外诊断 Forward 为 {complete['additional_diagnostic_forwards']}。"
            "历史停止时未保存的尾部成本为 MISSING。",""
        ])
    else:
        text.extend([
            table(["问题","当前状态","尚缺证据"],[
                ("Q1 相同窗口的EOT语义响应","NOT_RUN" if not paired else "INCONCLUSIVE","足量原生P1/P2配对及逐位首轮分布"),
                ("Q2 低需求是否增加冗余","NOT_RUN" if not reviewed else "INCONCLUSIVE","真实输出与图文审阅"),
                ("Q3 语义需求是否增加有效事实密度","NOT_RUN" if not reviewed else "INCONCLUSIVE","同图同L/S的核心与详细事实"),
                ("Q4 语义早完成与后续冗余","NOT_RUN" if not timeline else "INCONCLUSIVE","合法证据Token映射、保留及后续事实"),
                ("Q5 是否支持语义完成感知","INCONCLUSIVE","需求操纵有效性、独立图的一致时序证据"),
            ]),"",
            "既有 L0 的相关性只形成假设。当前等待已部署的原生路径完成，尚未评价各停止条件。",""
        ])
    text.append("[冻结与执行清单](st0_manifest.json)\n")
    atomic(HERE/"st0_report.md","\n".join(text))
    deliverables=("st0_prompt_and_fact_inventory.jsonl","st0_eot_distribution.csv","st0_generation_results.csv",
                  "st0_fact_completion_timeline.csv","st0_paired_semantic_demand.csv","st0_quality_review.html","st0_report.md")
    references=[HERE/n for n in ("freeze_selection.py","selection.json","selection_before_p4_holdout_audit.json","selection_before_prompt_token_match.json",
                                 "plan.json","seal.json","worker.py","runtime_st0.py","launch.py","deploy_a800.py","analyze_st0.py","report_st0.py",
                                 "deploy_22986_headroom.py","worker_22986_continue.py","sync_22986_headroom.zsh",
                                 "deploy_22986_gpu0.py","worker_22986_gpu0.py","sync_22986_gpu0.zsh","carry_20261130.json")]
    references.extend((HERE/"evidence_22986_resource_abort").glob("*.json"))
    for root in (EVIDENCE,RESUME,HEADROOM,HEADROOM_22986,GPU0_22986):
        references.extend(root.glob("*.json"))
        references.extend((root/"run").glob("*.json"))
    if (HERE/"proposition_annotations.jsonl").exists():
        references.append(HERE/"proposition_annotations.jsonl")
    manifest=dict(experiment="ST0 Semantic Completion vs Sequence Completion",date_local="2026-11-30",
                  status="complete" if final else "incomplete_waiting_or_review",planned=32,measured=len(approved),
                  reviewed=len(reviewed),completed_pairs=len(paired),planned_pairs=16,verified_plan_sha256=sha(HERE/"plan.json"),
                  inventory_sha256=plan["inventory_sha256"],clean_image_policy="COCO100 held out from archived focused method panels",
                  model=dict(revision="a10ba1790083e10e07cfcab6e7be93e1823f5792",vision_revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                             version_lock=plan["environment"],sampler_source_lock=plan["source_lock"]),
                  gpu=dict(previous_22986=previous,active_a800=scheduler,recovery_22986=recovery_state,headroom=headroom,headroom_22986=active_22986,
                           a800_handover=handover,cross_host_parity=parity,complete=complete,gpu0_22986=gpu0,
                           known_forward_from_audited_saved_paths=sum(z["actual_forward"] for z in approved),
                           previous_incomplete_actual_forward=MISSING,diagnostic_extra_forward_planned=0),
                  new_methods_started=False,source_sha256={str(f.relative_to(HERE)):sha(f) for f in references},
                  deliverable_sha256={p:sha(HERE/p) for p in deliverables})
    atomic(HERE/"st0_manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
