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

## PR2–PR9-M

| 阶段 | 研究问题 | 工作器与分析入口 |
| --- | --- | --- |
| PR2 | 虚拟重复与纯置信度阈值提交 | [threshold_worker.py](PR2/threshold_worker.py)、[virtual.py](PR2/virtual.py)、[summarize.py](PR2/summarize.py) |
| PR3 | 单位置提交、预算匹配与早期 T2M | [worker.py](PR3/worker.py)、[audit_granularity.py](PR3/audit_granularity.py) |
| PR4 | 旧 ID 恢复与替代候选 | [probe.py](PR4/probe.py)、[revise.py](PR4/revise.py)、[analyze_revision.py](PR4/analyze_revision.py) |
| PR5 | 上下文联合撤销、视觉与 Prompt 引导 | [worker.py](PR5/worker.py)、[summarize_gpu.py](PR5/summarize_gpu.py) |
| PR6 / PR6-R | 固定配额主动预防、普通扰动与重复迁移 | [policy.py](PR6/policy.py)、[worker.py](PR6/worker.py)、[analyze.py](PR6-R/analyze.py) |
| PR7-M | 重复预测动力学与视觉信息容量 | [dynamics.py](PR7-M/dynamics.py)、[capacity.py](PR7-M/capacity.py) |
| PR8-M | 区域视觉引导与独立容量面板 | [region_worker.py](PR8-M/region_worker.py)、[capacity_worker.py](PR8-M/capacity_worker.py)、[continuation_worker.py](PR8-M/continuation_worker.py) |
| PR9-M | 语义目标条件与提交前暂缓 | [worker.py](PR9-M/worker.py)、[audit_outcomes.py](PR9-M/audit_outcomes.py)、[audit_archive.py](PR9-M/audit_archive.py) |

运行前按[跨机器迁移](../../docs/MIGRATION.md)准备环境和权重。各阶段的 `prepare.py`、`freeze.py` 或工作器声明所需的冻结输入及 SHA。迁移历史运行时，恢复它所引用的面板、原生状态、复用结果和审阅记录。新运行应在自己的工作目录生成计划，并使用本机路径、GPU 和输出目录。

原始部署会把共享依赖放进运行目录。`E8/runtime_e8.py` 应与当前运行使用的图像目录及 `weight_verification.json` 放在同一运行目录，并配合 `shared/` 已发布的依赖。`pr2_native_helpers.py` 可从 `PR3/` 取用。历史入口若导入 `pr3_worker`，复用 `PR4/pr3_worker.py`，该文件与 `PR3/worker.py` 的归档版本内容一致。冻结分析的输入路径相对于实验目录，按各脚本引用恢复。历史模型视图、SSH 调度与回收日志属于单独的部署归档。

## BC0

[analyze.py](BC0/analyze.py)、[diagnostics.py](BC0/diagnostics.py) 和 [finalize.py](BC0/finalize.py) 依次核对冻结面板、匹配对照及文件哈希。离线入口需要 E8 图像和原生轨迹、L0 命题标注、PR7-M Top1 与 PR9-M 固定状态归档，以及相同 tokenizer。所需文件名见分析脚本里的输入清单。历史脚本还会读取留在原始归档目录中的 tokenizer 或导入依赖。迁移时需让对应路径指向同一 SHA 的文件。离线分析使用 Python 3.10 或更新版本。

[历史观察协议](BC0/protocol.json) 与 [100 图后续基线](BC0/bc0_followup_baselines.md) 分别记录探索配置和后续配置。后续三组以该计划为准。
