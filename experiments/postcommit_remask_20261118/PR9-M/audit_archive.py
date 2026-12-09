"""Read-only PR8 correction, archived prompt geometry and EOT evidence."""
from collections import Counter,defaultdict
import json
from hashlib import sha256
from statistics import median

from common import HERE,ROOT,rows,jsonlines,readdata,write_csv,write_json

MISSING="MISSING"


def loadcell(s):
    return json.loads(s) if s not in ("",None,MISSING) else None


def correction():
    history=list(rows("PR8-M/pr8m_unified_semantic_metrics.csv"))
    index={(r["image_id"],r["arm"]):r for r in rows("PR8-M/pr8m_independent_capacity_results.csv")}
    pr8_hash=sha256((ROOT/"PR8-M/pr8m_report.md").read_bytes()).hexdigest()
    got=[]
    for img in sorted({i for i,arm in index}):
        a,b=index[img,"A1"],index[img,"A2"]
        ratio=[r["semantic_repeat_ratio"] for r in (a,b)]
        flags=[r["correct_mentions"] for r in (a,b)]
        direction="UNDEFINED_ZERO_DENOMINATOR" if MISSING in ratio else (
            "INCREASE" if float(ratio[1])>float(ratio[0]) else "DECREASE" if float(ratio[1])<float(ratio[0]) else "TIE")
        got.append(dict(image_id=img,A1_ratio=ratio[0],A2_ratio=ratio[1],A1_A2_correct_mentions=flags,direction=direction))
    ct=Counter(r["direction"] for r in got)
    assert ct=={"INCREASE":1,"TIE":2,"UNDEFINED_ZERO_DENOMINATOR":1}
    missed=next(r for r in got if r["direction"].startswith("UNDEFINED"))
    assert missed["image_id"]=="87038" and missed["A1_A2_correct_mentions"][0]=="0"
    write_csv("pr9m_pr8_a1_a2_erratum.csv",got)
    write_csv("pr9m_archived_semantic_metrics.csv",history)
    pr5=readdata("PR5/run_plan.json")
    d4=[]
    for file in sorted((ROOT/"PR5/gpu_evidence/worker_results").glob("*_D.json.gz")):
        projected=readdata(file)
        d4.append(dict(file=file.name,keys=list(projected)))
    gate=readdata("PR8-M/pr8m_research_gate.json")
    write_json("pr9m_archive_audit.json",dict(pr8_original_report_sha256=pr8_hash,excluded_direction=missed,
        direction_counts=ct,PR8_gate_unchanged=gate,pr5_prompt_control=pr5["prompt_controls"],pr5_evidence_index=d4))
    (HERE/"pr9m_pr8_audit.md").write_text("""# PR9-M0 · 归档核查与 PR8 勘误

PR8 正式四图 A1→A2 有 1/3 可比较图增加，2/3 持平，0/3 下降。第四图 COCO 87038 的 A1 可确认正确命题提及为 0，因此复述比为 0/0，方向未定义。它仍是合法生成及质量审阅样本。四图清点为 1 增、2 平、0 降、1 不可比较。保留原报告和完整 SHA，修正记录单独归档。

PR8 定向视觉区的 Attention Mass 上升，风险位置 0/31 翻转。原区域阴性 Gate 和续推 NOT_RUN 保留。统一命题数据按开发/独立面板分列，历史等级与定量复述率不互换。

PR5 面板采用原用户消息末尾追加普通或修订指令，两版均增加 23 Token，使用同一 Chat Template，图像 Token 坐标不变。检查固定后正文生成区绝对位置后移 23，原生默认以连续 Position IDs 计算 RoPE。059 修订臂出现 “To generate the detailed” 指令回显。历史修订是一般图像事实准确和避免复述的指令，没有冻结的未表达对象或具体视觉命题。PR5 没有完整静态开始路径与续推结果。历史精确位置仅来自锁定实现和输入长度，缺失的内部逐层 RoPE 张量保留 MISSING。

[逐图勘误](pr9m_pr8_a1_a2_erratum.csv) · [原报告](../PR8-M/pr8m_report.md) · [PR5](../PR5/pr5_report.md)
""")


def eot_audit():
    out=[]
    l0=defaultdict(list)
    end_quality={(r["case"],r["condition"]):r for r in rows("L0/l0_semantic_capacity.csv")}
    for r in rows("L0/l0_eos_timeline.csv"):
        l0[r["case"],r["condition"]].append(r)
    for (case,config), seq in l0.items():
        n=int(seq[0]["L"]);z=end_quality[case,config]
        new=[(int(r["forward"]),p) for r in seq for p in (loadcell(r["new_eot_positions"]) or [])]
        first_pred=next(((int(r["forward"]),loadcell(r["eot_top1_positions"])) for r in seq
                         if loadcell(r["eot_top1_positions"])),None)
        p1=loadcell(seq[0]["eot_probs_and_ranks_by_mask_position"])
        complete=int(seq[0]["unobserved_mask_positions"])==0
        internal=[(int(r["forward"]),p) for r in seq for p in (loadcell(r["eot_top1_positions"]) or []) if p<n-1]
        out.append(dict(source="L0_E8_SAME_120_PATHS",path=case+"_"+config,image_id=z["image_id"],
             L=n,S=seq[0]["S"],protocol="COCO native Prompt",nfe=seq[0]["actual_nfe"],first_prediction=first_pred,
             first_write=new[0] if new else None,term_f1=seq[0]["first_forward_terminal_eot_prob"],
             f1_prob_rank=p1,f1_complete_distribution_across_positions=complete,
             f1_internal_max=max(v[0] for j,v in p1.items() if int(j)<n-1) if complete else None,
             internal_predicted=internal,internal_written=[j for j in new if j[1]<n-1],
             terminal_retained_by_monotonic_native=any(j[1]==n-1 for j in new),
             mask_after_f1=seq[0]["mask_before_stop_after"],final_raw_mask=seq[-1]["final_raw_mask_n"],
             length=seq[-1]["effective_length"],facts_final=int(z["supported_frozen_facts"]),
             repeated_correct_mentions=z["repeated_confirmed_mentions"]))
    for r in rows("ST0/st0_generation_results.csv"):
        assert r["status"]=="MEASURED_NATIVE"
        out.append(dict(source="ST0_DIFFERENT_PROMPT",path=r["path"],image_id=r["image_id"],
              L=int(r["length"]),S=r["steps"],protocol=r["prompt"],nfe=r["actual_forward"],
              first_prediction=[1,loadcell(r["f1_top1_eot_positions"])],first_write=[int(r["first_eot_forward"]),int(r["first_eot_position"])],
              term_f1=r["f1_terminal_eot_probability"],f1_internal_max=r["f1_max_internal_eot_probability"],
              internal_predicted=loadcell(r["post_f1_internal_eot_top1"]),
              internal_written=[p for p in loadcell(r["eot_commits"]) if p[1]<int(r["length"])-1],
              length=r["effective_length"],t100=r["t100"],tseq=r["tseq"],tlast=r["tlast"],facts_final=r["correct_frozen_facts"]))
    for r in rows("PR2/pr2_fixed_threshold_comparison.csv"):
        out.append(dict(source="PR2",path=r["path"],image_id=r["image_id"],L=int(r["L"]),S=r["S"],protocol=r["policy"],
                    nfe=r["nfe"],first_write=loadcell(r["eot_first_commit"]),length=r["length"],
                    facts_final=r["independent_correct_facts"],repeated_grade=r["semantic_redundancy"]))
    for r in rows("PR3/pr3_nfe_matched_comparison.csv"):
        if r["status"]=="COMPLETE":
            out.append(dict(source="PR3",path=r["tag"],image_id=r["image_id"],L=int(r["L"]),
                  S=r["planned_steps"],protocol=r["arm"],nfe=r["nfe"],first_write=[int(r["first_eot_forward"]),int(r["first_eot_position"])],
                  length=r["effective_length"],facts_final=r["independent_correct_facts"],repeated_grade=r["semantic_redundancy"]))
    for r in rows("PR7-M/pr7m_eot_analysis.csv"):
        n=int(r["L"]);d=loadcell(r["F1_eot_distribution"])
        term=None;mx=None
        if d and isinstance(d,list):
            if isinstance(d[0],list):
                if len(d)==n:
                    term=next(v for j,v,*_ in d if j==n-1)
                    mx=max(v for j,v,*_ in d if j<n-1)
            elif len(d)==n:
                term=d[-1];mx=max(d[:-1])
        out.append(dict(source="PR7_REUSE_E8_PR3_PLUS_L64",path=r["path"],image_id=r["image_id"],L=n,S=r["S"],protocol=r["phase"],
                nfe=r["actual_nfe"],first_prediction=[1,loadcell(r["F1_eot_positions"])] if loadcell(r["F1_eot_positions"]) else None,
                first_write=loadcell(r["first_eot"]),length=r["effective_length"],f1_prob_rank=d,term_f1=term,f1_internal_max=mx))
    sem={(r["image_id"],r["arm"]):r for r in rows("PR8-M/pr8m_independent_capacity_results.csv")}
    for r in rows("PR8-M/pr8m_independent_eot.csv"):
        p=loadcell(r["F1_eot_p"]); ranks=loadcell(r["F1_eot_rank"])
        n=int(r["L"]); quality=sem[r["image_id"],r["arm"]]
        out.append(dict(source="PR8_INDEPENDENT_24",path=r["arm"],image_id=r["image_id"],L=n,S=r["S"],protocol=r["arm"],
                nfe=r["nfe"],first_prediction=[1,[j for j,z in enumerate(ranks) if z==1]],
                first_write=loadcell(r["first_eot"]),length=r["length"],term_f1=p[-1],f1_internal_max=max(p[:-1]),
                f1_prob_rank=list(zip(p,ranks)),internal_written=[j for j in loadcell(r["all_eot_writes"]) if j[1]<n-1],
                facts_final=quality["correct_unique"],repeated_correct_mentions=quality["repeated_correct_mentions"]))
    write_csv("pr9m_eot_boundary_audit.csv",out)
    summaries=defaultdict(list)
    for row in out:summaries[row["source"]].append(row)
    stats=[]
    for src,data in summaries.items():
        counts=sum(r["first_write"]==[1,r["L"]-1] or r["first_write"]==(1,r["L"]-1) for r in data)
        f1=[float(r["f1_internal_max"]) for r in data if r.get("f1_internal_max") not in (None,"",MISSING)]
        stats.append(dict(source=src,count=len(data),term_F1_write=counts,f1_internal_p_present=len(f1),max_internal_F1_p=max(f1,default=None),
            observed_internal_write=sum(bool(r.get("internal_written")) for r in data),
            observed_internal_predicted=sum(bool(r.get("internal_predicted")) for r in data)))
    write_json("eot_summary.json",stats)
    lines=["# PR9-M5 · EOT 与生成容量","","| 来源 | 路径 | F1 首写末位 EOT | 完整内部 F1 概率摘要 | 其中最高内部 EOT 概率 | 已确认内部写入 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in stats:
        maximum=f'{s["max_internal_F1_p"]:.6g}' if s["max_internal_F1_p"] is not None else "MISSING"
        rendered=s["observed_internal_write"] if any("internal_written" in r for r in summaries[s["source"]]) else "MISSING"
        lines.append(f'| {s["source"]} | {s["count"]} | {s["term_F1_write"]} | {s["f1_internal_p_present"]} | {maximum} | {rendered} |')
    lines+=["","各来源有复用路径。L0 与 E8 的 120 条是同批证据，PR7 中部分路径复用 PR3/E8，勿加总为独立结果。"
        "PR2/PR3 端点表能确认首写位置，无法由此排除内部预测。ST0 采用独立 Prompt 协议。",
        "",
        "冻结模型的内部分数仍能在生成区内选择 EOT。原生停止逻辑在实际写入后扫描停止串，选到更早 EOT 会前移边界；"
        "只把前边界之前的 MASK 计为待填充。F1 末位偏好是当前模型、输入及解码共同实现的观察，"
        "未发现将 EOT 硬编码到末位的规则。后续高概率内部 EOT 的全量时序只在部分归档可查。L0 的具体反例保留首个末位 EOT，"
        "但后来在窗口内部提交了更早 EOT。 [原生源码与 L0 反例](../L0/l0_eos_implementation_audit.md)",
        "",
        "ST0 32 条中 T100 可确认且早于生成结束的有 3 条。仅 1 张独立图在 T100 之后有冗余或错误而没有新增正确事实。"
        "早写末位 EOT 不说明语义已完成；长窗口中的复述和早期边界共存，边界因果影响需要独立控制。"
        "本轮未移动 EOT、未修改容量或终止规则。 [ST0 时序](../ST0/st0_report.md) · [逐路径](pr9m_eot_boundary_audit.csv)"]
    (HERE/"pr9m_eot_capacity_analysis.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    correction()
    eot_audit()
