"""Render PR6-R per-configuration tables from validated artifacts."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("B0", "B1", "B2", "B3_B1", "B3_B2")
TYPES = ("R1", "R1_FUNCTION", "R2", "R3")


def rows(file):
    with (HERE / file).open() as source:
        return list(csv.DictReader(source))


def key(row):
    return row["path"], row["arm"]


def index(file):
    return {key(row): row for row in rows(file)}


def avg(numeric, scale=1):
    values = [float(value) * scale for value in numeric if value not in ("", "MISSING", None)]
    return f"{mean(values):.2f}（n={len(values)}）" if values else "MISSING"


def table():
    paths = rows("pr6r_completed_paths.csv")
    coverage = index("pr6r_repetition_coverage.csv")
    costs = index("pr6r_cost_report.csv")
    older = index("../PR6/pr6_generation_results.csv")
    interventions = rows("pr6r_deferred_candidate_dynamics.csv")
    quota = rows("pr6r_commitment_cost.csv")
    quality = {}
    for row in rows("pr6r_paired_quality.csv"):
        for example in json.loads(row["examples"]):
            quality[key(example)] = row
    parts = []
    for length, steps in [("128", "32"), ("256", "32"), ("256", "64")]:
        group = [r for r in paths if r["L"] == length and r["S"] == steps]
        by_arm = {}
        transitions = []
        for arm in ARMS:
            registered = [r for r in group if r["arm"] == arm]
            completed = [r for r in registered if r["status"] == "COMPLETE"]
            confirmed = [coverage[key(r)] for r in completed if coverage[key(r)]["aligned"] == "True"]
            # Reuse source grades only if the prior audit already marked exact equivalence.
            reviewed = [older[key(r)] for r in completed if key(r) not in quality and
                        older.get(key(r), {}).get("visual_quality") == "REUSED_EXACT_PR2"]
            new_reviewed = [quality[key(r)] for r in completed if key(r) in quality]
            deltas = [r for r in interventions if r["L"] == length and r["S"] == steps and r["arm"] == arm]
            q = [r for r in quota if r["L"] == length and r["S"] == steps and r["arm"] == arm]
            perf = [costs[key(r)] for r in completed]
            comparable = [r for r in q if r["deferred_p_mean"] not in ("", "MISSING") and
                          r["replacement_p_mean"] not in ("", "MISSING") and
                          r["deferred_observed"] == r["deferred_count"] and
                          r["replacement_observed"] == r["replacement_count"]]
            by_arm[arm] = [
                f"{len(completed)}/{len(registered)}",
                *[f'{sum(int(r[k + "_events"]) > 0 for r in confirmed)}/{len(confirmed)}' for k in TYPES],
                avg([r["union_coverage"] for r in confirmed], 100),
                f'{sum(r["semantic_redundancy"] == "MATERIAL" for r in reviewed)}/{len(reviewed)}',
                avg([r["independent_correct_facts"] for r in reviewed] +
                    [r["verified_fact_count"] for r in new_reviewed]),
                avg([r["false_unique_facts"] for r in reviewed] +
                    [len(json.loads(r["wrong"])) for r in new_reviewed]),
                f'{sum(r["language_quality"] in ("FLUENT", "NATURAL") for r in reviewed + new_reviewed)}/{len(reviewed + new_reviewed)}',
                avg([r["nfe"] for r in completed]), avg([r["length"] for r in completed]),
                str(len({(r["path"], r["forward"]) for r in deltas})),
                f'{len({(r["path"], r["position"]) for r in deltas})} 个 / {len(deltas)} 次',
                f'{sum(r["original_written"] == "True" for r in deltas)}/{sum(r["original_written"] in ("True", "False") for r in deltas)}' if deltas else "—",
                str(sum(r["quota_fallback"] == "True" for r in q)),
                avg([float(r["deferred_p_mean"])-float(r["replacement_p_mean"]) for r in comparable],100),
                avg([r["selector_seconds"] for r in perf]),
                avg([r["total_seconds"] for r in perf]),
                avg([r["peak_reserved_mib"] for r in perf]),
            ]
            if arm == "B0":
                continue
            for kind in TYPES:
                outcome = Counter()
                for row in registered:
                    native = coverage.get((row["path"], "B0"))
                    other = coverage.get(key(row))
                    if not native or not other or native["aligned"] != "True" or other["aligned"] != "True":
                        outcome["?"] += 1
                        continue
                    pair = tuple(int(r[kind + "_events"]) > 0 for r in (native, other))
                    outcome[pair] += 1
                transitions.append([arm, kind, *(str(outcome[x]) for x in
                                    ((True, False), (False, True), (True, True), (False, False), "?"))])
        labels = [
            "合法完成", "内容 R1 阳性", "功能词 R1 阳性", "周期 R2 阳性", "整句 R3 阳性",
            "全部检测类型位置并集（%）", "明显语义复述（已量化子集）", "独立正确事实（均值）",
            "明确错误事实（均值）", "无退化流畅输出", "实际 NFE（均值）", "有效 Token（均值）",
            "发生实际暂缓的轮次", "真正暂缓位置 / 事件", "最终旧 ID 写回", "配额回退轮次",
            "补位置信度损失（百分点）", "选择器耗时（秒）", "端到端生成耗时（秒）",
            "峰值 Torch reserved（MiB）",
        ]
        parts += [f"### L{length} / B{length} / S{steps}", "",
                  "| 指标 | " + " | ".join(ARMS) + " |", "| --- |" + " ---: |"*5]
        for i, label in enumerate(labels):
            parts.append("| " + " | ".join([label, *(by_arm[arm][i] for arm in ARMS)]) + " |")
        parts += ["", "| 实验臂 | 类别 | 阳→阴 | 阴→阳 | 阳→阳 | 阴→阴 | 不可核实 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        parts += ["| " + " | ".join(row) + " |" for row in transitions]
        parts += [""]
    return "\n".join(parts)


if __name__ == "__main__":
    print(table())
