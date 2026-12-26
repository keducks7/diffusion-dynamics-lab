# dVLM 重复研究代码与迁移

目录名沿用原实验归档，保留跨阶段导入所需的相对位置。运行数据保存在单独工作目录。主线采用 LLaDA-V、SigLIP2、L256/B32、TH0.90、温度 0、无 Cache。S256 为名义上限，阈值分支实际 NFE 从轨迹读取。其他配置以各阶段冻结协议为准。

| 阶段 | 代码入口与范围 |
| --- | --- |
| 原生生成与完整观测 | [DVLM-Repetition](../experiments/postcommit_remask_20261118/DVLM-Repetition) 包含协议、采集、分析、反事实和绘图入口 |
| EXP4–10 | [COCO100 事实审计](EXP4_EXP6_COCO100)、[Virtual 与 QA](EXP7_EXP10_SEMANTIC) |
| EXP11–16 | [固定状态](EXP11)、[活动块](EXP12)、[检测](EXP13-A)、[预提交干预](EXP13-A2)、[恢复诊断](EXP13-A3)、[重写](EXP14-P)、[提交解耦](EXP14-P4)、[语义重建](EXP15)、[针对性问答](EXP16) |
| VEGR、EXP17–23 | [v0](VEGR-v0)、[v1](VEGR-v1)、[v2](VEGR-v2)、[跨图对照](EXP17)、[失败归因](EXP18)、[视觉证据](EXP19)、[编辑上界](EXP20)、[自动去重](EXP21)、[事实保护](EXP22)、[双向恢复](EXP23) |
| EXP24–28 | [COCO500 原生采集](EXP24)、[样本库](EXP25-A)、[正向回放](EXP25-B)、[C/D 时序与持续性](EXP25-C)、[E 恢复](EXP25-E)、[视觉网格](EXP26)、[共用 GPU 工作器](EXP27/gpu_worker.py)、[跨块实验](EXP28) |
| EXP29–33 | [视觉干预](EXP29)、[历史候选](EXP31)、[官方任务审计](EXP32)、[LLaVA-Bench](EXP33)。EXP30 为条件启动阶段 |
| EXP34–36 | [置信度时序](EXP34-A)、[逐 Head 统计](EXP34-B)、[单轮视觉引导](EXP35)、[持续视觉引导](EXP36) |

## EXP36 离线迁移与复核

在仓库外创建干净的工作目录。将单独保存的 `exp36-private-inputs.tar.gz` 放到当前目录。该包包含 36 张图、C6 归档输入、A/B 参照、首次引导验收记录、115 个状态的 C/D/E 结果及逐轮写入。仓库中的 [输入校验清单](EXP36/input_sha256.json) 用于核对这次迁移。模型与私有归档分别保管。

以下 CPU 命令使用 Python 3.11 及以上版本和支持符号链接的文件系统。解包和回放不需要加载模型。

```bash
git clone https://github.com/keducks7/diffusion-dynamics-lab.git
mkdir exp36-work
tar -xzf exp36-private-inputs.tar.gz -C exp36-work
python3 diffusion-dynamics-lab/scripts/stage_exp36.py exp36-work
cd exp36-work
python3 -B EXP36/audit_schedule.py
python3 -B EXP36/summarize.py
```

检查 `EXP36/progress.json` 的 115 个状态、345 条新分支和 36 张图。打开 `EXP36/LATEST.md`、`EXP36/paired_all_cases.csv`、`EXP36/representative_cases.html` 查看分支、预算及案例。相同输入的后缀归档复用单列。残留 MASK 的分支记为失败。

迁移脚本会核对冻结输入、图像及原生轨迹，链接源码目录，按历史布局放置工作器。若工作目录中的代码与当前检出版本冲突，请使用新的工作目录。重新汇总默认读取 `EXP36/evidence/run`。重跑 GPU 请另设输出目录，避免与原实验混合。

## GPU 环境与历史依赖

使用[迁移文档](../docs/MIGRATION.md)中的 Python 3.10、PyTorch 2.4.1+cu121、Transformers 4.39.3 和固定权重。将仓库、模型、环境和工作目录放在同一个工作根下。按迁移文档第 4 节生成当前机器的模型视图，输出位置设为工作目录中的 `profile`。权重校验及实际视觉预填充校验均需通过。

在已获授权的 A800 上进入工作目录，设置 `CUDA_VISIBLE_DEVICES` 为单卡 UUID。启动脚本默认使用 `checkout/.envs/lladav/bin/python`，可使用 `VEGR_PYTHON` 指定对应解释器，使用 `LLADAV_PACKAGES` 指定独立依赖目录。仅在需要新推理时执行下列命令。去掉 `--smoke-only` 后，使用相同输出目录会复用已完成的两项验收状态。

```bash
bash EXP36/run_a800.sh --out EXP36/replay --smoke-only
```

EXP36 采用冻结的单轮首帧记录验证写入、fallback、Top-1 和概率。跨设备无法复现视觉预填充 SHA 时会停止。重新运行 `freeze.py` 还需完整 EXP35 原始包和 EXP34-A 表，现成迁移包可直接从已冻结状态复核。

更早的实验按各自日期和实验编号读取原始轨迹、图像、标签与模型记录。历史任务的主机迁移、常驻和远程调度脚本留在原实验环境。部分分析依赖专用 Python 包及历史归档目录，EXP13-A、EXP25-B 可用 `PR0_TOKENIZER_PATH` 指定固定 tokenizer.json。EXP36 迁移包只覆盖该实验复核所需的资产。
