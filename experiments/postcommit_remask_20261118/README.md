# LLaDA-V 重复形成与修复

| 目录 | 研究问题 | 代码入口 |
| --- | --- | --- |
| E1–E4 | 固定生成结果分类、位置修复与跨副本依赖 | `e1.py`、`e2a/`、`e2b/`、`e3/`、`E4-0/`、`E4-1_E4-2/` |
| E5-A 至 E7 | 注意力、上下文视图、提交时机及结构化撤销 | 各阶段的冻结、工作与分析脚本 |
| E8、E9 | 生成长度、去噪预算、EOS 和图像条件 | `E8/length_worker.py`、`E8/condition_worker.py`、`E9/analyze_a.py` |
| E9-R 至 E14 | 整段修复、锚点、参考隔离、协同提交、视觉引导与早期预防 | 各阶段的 `worker.py` 与分析脚本 |
| L0、ST0 | 视觉信息容量和语义完成时序 | `L0/analyze_l0.py`、`ST0/worker.py`、`ST0/analyze_st0.py` |
| PR0 | 原生隐藏状态、视觉注意力和预测熵采集 | `PR0/worker.py`、`PR0/analyze.py` |
| PR1 | 区域注意力、Logit Lens、候选碰撞 | `PR1/replay.py`、`PR1/worker_attention.py`、`PR1/lens.py`、`PR1/replay_r2.py`、`PR1/report.py` |

`shared/` 保存部分历史工作器依赖的观测与回放代码。`publication_source_map.json` 记录发布版本的路径和导入适配及 SHA256。工作器依赖相应阶段的冻结清单、结果目录和原始轨迹。跨服务器时按照[迁移说明](../../docs/MIGRATION.md)准备模型视图，将所需代码与数据放进当次运行目录，并核对冻结摘要。历史脚本中的相对目录或输入根依照归档布局；旧机器调度入口和历史结果由实验归档保存。每个阶段的预算、显存准入与验收沿用对应冻结协议。

PR0/PR1 的分析需要各阶段保存的表、隐藏状态或回放证据。PR1 的两个冻结清单分别对应注意力回放与 R2 对照。Logit Lens 需要 `lens_jobs.json`、`hidden_subset.npz` 和 `hidden_receipt.json`。注意力工作器的运行目录需要固定图像、封存清单和本机生成的 `weight_verification.json`。`runtime_e8.py` 从其所在的运行目录读取图像与权重验收，部署回放时将其放到该运行目录。
