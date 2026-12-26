# Diffusion Dynamics Lab

研究扩散语言与视觉语言模型的重复生成、分块与缓存，以及生成后和中间状态的重复修复。此仓库用于版本管理和跨服务器迁移实验代码。

最新的 EXP4–EXP36 与 VEGR 系列见[源码索引和迁移步骤](reports/README.md)。复核 EXP36 时可直接使用保留的逐轮轨迹。

## 按实验类型查找

| 类型 | 实验与代码入口 |
| --- | --- |
| 论文复现与强基线 | [CoTA/CoTA++ 固定 COCO 面板](experiments/cotapp500)，[相邻词限制](experiments/word_adjacent_20261116)，[L128 正式运行](experiments/server22372/reproduce128_direct)，[L512 正式运行](experiments/server22372/reproduce512/direct) |
| 分块与 Prefix KV | [ScienceQA / LLaVA-Bench](experiments/visual_prefix_20261117)，[后缀可见对照](experiments/visual_suffix_20261119)，[MathVista 原型](experiments/mathvista_prefix_20261117) |
| 生成轨迹与重复指标 | [LLaDA-V P2 / LLaDA2.1 P3](experiments/p2p3)，[跨块观察和文本指标 P4](experiments/p4)，[通用评测](eval) |
| 固定状态修复 | [视觉修复 P5-V](experiments/p5v)，[文本编辑 P5-L](experiments/p5l)，[E1–E14 跨副本、长度与 Remasking](experiments/postcommit_remask_20261118) |
| 语义容量与完成时序 | [L0](experiments/postcommit_remask_20261118/L0)，[ST0](experiments/postcommit_remask_20261118/ST0) |
| 重复形成前的内部状态 | [PR0](experiments/postcommit_remask_20261118/PR0)，[PR1](experiments/postcommit_remask_20261118/PR1)，[代码入口与输入](experiments/postcommit_remask_20261118/README.md) |
| 提交、重复迁移与视觉条件 | [PR2–PR9-M 的工作器与分析](experiments/postcommit_remask_20261118/README.md#pr2pr9-m) |
| 生成与语义完成边界 | [BC0 代码与复用输入](experiments/postcommit_remask_20261118/README.md#bc0)，[后续观察基线](experiments/postcommit_remask_20261118/BC0/bc0_followup_baselines.md) |
| 无缓存阈值解码与重复分析 | [原生采集与检测](experiments/postcommit_remask_20261118/DVLM-Repetition)、[COCO500](reports/EXP24)、[Virtual 回放](reports/EXP25-B)、[LLaVA-Bench](reports/EXP33) |
| 视觉依赖与持续干预 | [时序](reports/EXP34-A)、[逐 Head 读出](reports/EXP34-B)、[单轮引导](reports/EXP35)、[持续引导](reports/EXP36) |
| 文本模型与对照 | [文本复现实验与预算对照](experiments/our_study)，[文本模型适配器](text_models)，[配置](configs/our_study) |
| 共用模型代码 | [LLaDA-V 推理运行时](runtime/lladav/train)，[两种相邻重复约束的补丁](runtime/patches) |

## 在新机器上检出

```bash
git clone https://github.com/keducks7/diffusion-dynamics-lab.git
cd diffusion-dynamics-lab
python3 scripts/install_env.py lladav
```

需要复现同一次运行时，请检出该次记录的 Git commit，并在运行日志中记录 `git rev-parse HEAD`。模型、数据、轨迹、结果和集群配置单独准备。安装其他环境和迁移实验输入见[跨机器迁移](docs/MIGRATION.md)。

源码目录保留脚本依赖的相对结构。日常修改可以通过 Git 同步，运行输出建议放在仓库之外。历史目录名标识实验来源，目录本身可检出到新机器。

[许可证](LICENSE) · [上游来源与运行时](runtime/README.md)
