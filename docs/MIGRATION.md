# 跨机器迁移

## 1. 检出代码与准备运行时

安装脚本需要可用的 Python 3.10（含 venv 和 ensurepip）。如已安装在自定义位置，用 `--python /path/to/python3.10` 指定。进入仓库后执行对应命令。

```bash
python3 scripts/install_env.py lladav
python3 scripts/install_env.py visual
python3 scripts/install_env.py mini21
python3 scripts/install_env.py mini20
# 一次安装以上四套
python3 scripts/install_env.py all
```

| 参数 | 用途 | 虚拟环境 | PyTorch / Transformers |
| --- | --- | --- | --- |
| `lladav` | CoTA/CoTA++、P2、P4、P5-V、E1–E4 | `.envs/lladav` | 2.4.1 / 4.39.3 |
| `visual` | ScienceQA、LLaVA-Bench、MathVista | `.envs/visual_prefix` | 2.4.1 / 4.39.3 + lmms-eval |
| `mini21` | LLaDA2.1-mini、P3、P5-L | `.envs/mini21` | 2.8.0 / 5.0.0 |
| `mini20` | LLaDA2.0-mini 对照 | `.envs/mini20` | 2.8.0 / 4.57.1 |

在配有 NVIDIA 驱动的 Linux x86_64 上，脚本默认选取 LLaDA-V 的 cu121 或 Mini 的 cu128 wheel。容器内看不到 `nvidia-smi` 时可显式传 `--device cuda`。使用 `--device cpu` 可在 Linux x86_64 或 Apple Silicon 上安装 CPU 检查环境，实际 GPU 推理仍需可用 GPU 和合适的驱动。用 `--dry-run` 预览选择，用 `--env-root` 改安装位置。包源可通过 `--pypi-index` 或 `PIP_INDEX_URL` 设置。

脚本仅使用独立虚拟环境，重复执行可续装同一环境；同名的其他环境要求换一个 `--env-root`。视觉环境需要 Git，按固定的 [lmms-eval v0.3.3 源码提交](https://github.com/EvolvingLMMs-Lab/lmms-eval/commit/514082ea326d903f7dfed9ec04bdbc70b7018015) 安装实验所需的适配器依赖。安装完检查依赖和主要导入，并写入虚拟环境中的 `install.json` 及 `pip-freeze.txt`。历史 LLaDA-V 包版本可参考 [lladav_requirements.txt](../experiments/p4/host22642/lladav_requirements.txt)。CUDA wheel 的版本对应取自 [PyTorch 历史版本说明](https://pytorch.org/get-started/previous-versions/)。

使用对应虚拟环境的解释器执行命令。LLaDA-V 推理源码和通用评测目录由安装器加入导入路径。

```bash
export DIFFUSION_LAB_LLADAV_TRAIN="$PWD/runtime/lladav/train"
.envs/lladav/bin/python experiments/cotapp500/paper_driver.py --help
.envs/visual_prefix/bin/python experiments/visual_prefix_20261117/run.py --help
```

模型权重、数据和历史状态按下面各实验的说明另行准备。

视觉实验使用这些权重 revision：

| 模型 | 仓库 | Revision |
| --- | --- | --- |
| LLaDA-V | [GSAI-ML/LLaDA-V](https://huggingface.co/GSAI-ML/LLaDA-V) | `a10ba1790083e10e07cfcab6e7be93e1823f5792` |
| SigLIP2 视觉塔 | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) | `e8e487298228002f3d8a82e0cd5c8ea9c567f57f` |
| LLaDA2.1-mini | [inclusionAI/LLaDA2.1-mini](https://huggingface.co/inclusionAI/LLaDA2.1-mini) | `20e64e2ad21644d0e5248586ed9c942cdd45de0f` |

LLaDA-V 的 `--model` 路径指向目标机器上可加载的模型视图。把该视图内 `config.json` 的 `mm_vision_tower` 指向本机 SigLIP2 目录。保留 `config.json` 原件、实际加载的权重 revision、模型文件 SHA256 和改写后的配置。

## 2. 按实验启动

### COCO 五臂复现

`paper_driver.py` 接收 `--images`、`--model`、`--train-root` 和 `--out`。COCO 清单含 `src` 图片目录、`files` 固定文件顺序及 `seed`。精确复现从历史实验记录迁移同一张清单和图像并核对 SHA。另一份随机清单会改变固定样本。

```bash
.envs/lladav/bin/python experiments/cotapp500/paper_driver.py \
  --model "$MODEL_VIEW" --train-root "$DIFFUSION_LAB_LLADAV_TRAIN" \
  --images "$COCO_IMAGE_LIST" --length 128 --steps 128 --block 128 \
  --mode baseline --out "$RUN_ROOT/vanilla_L128"
```

CoTA、CoTA++ 参数及单次生成的 Token/NFE 记录见 [正式 worker](../experiments/server22372/reproduce512/direct/child.py)。原始 Token 限制与词级 R1 限制使用[各自的运行时补丁](../runtime/patches/README.md)。每组输出使用独立目录。

### 分块与前缀缓存

使用 [prepare_dataset.py](../experiments/visual_prefix_20261117/prepare_dataset.py) 冻结数据，再用 `run.py` 执行一个条件。

```bash
.envs/visual_prefix/bin/python experiments/visual_prefix_20261117/run.py \
  --task scienceqa --condition block32_prefix --visibility prefix_current \
  --train-root "$DIFFUSION_LAB_LLADAV_TRAIN" --model "$MODEL_VIEW" \
  --dataset "$FROZEN_SCIENCEQA" --out "$RUN_ROOT/scienceqa_block32_prefix"
```

后缀可见对照选择 `--visibility full_suffix`，保存到另一目录。LLaVA-Bench 的冻结输入还需官方题目、图片和参考回答；运行与重复统计可以先于质量评分。

### P2/P3/P4 与固定状态修复

先迁移该实验版本记录中使用的输入。P2/P3 要原始样本与面板；P5-V 要固定的 P2 输出与图像；E1–E4 还依赖历史 manifest、Token ID、原生帧及相应 SHA。路径锚点和必需的具体文件由各阶段 `prepare.py`、`freeze.py` 或分析入口核验。缺历史证据时应先恢复输入。

历史 GPU 脚本依赖相应的远端目录布局。使用原路径或调整入口中声明的工作根与模型环境后再运行。E4 的启动脚本从 `DIFFUSION_LAB_SSH_HOST` 读取调用者的 SSH 配置。旧 E4-0 共享模块仍使用原目录约定，`runtime_20261108/lladav_runview/runtime/train` 对应本仓库的 `runtime/lladav/train`，`runtime_20261108/lladav_runview/paper_model` 对应本机模型视图。其余历史布局可通过相应入口核对。E4-2 继续使用 E4-1 的冻结门槛。

## 3. 迁移检查

- 验证 Git commit、模型和数据 SHA，保留实验协议。
- 本地可运行纯 CPU 检查。涉及 Torch 或模型的检查使用对应环境。
- 为新一轮运行选择独立输出目录，并先核对该机器是否有同一条件的运行进程。

```bash
python -m unittest discover -s experiments/p4 -p 'test_analyze_editing.py'
python -m unittest discover -s experiments/p5l -p 'test_content_spans.py'
```

## 4. 复用已有机器的 LLaDA-V 环境

已装好 Python 3.10、PyTorch 和模型时，可以仅验证并创建独立模型视图。将仓库检出到工作根下，再执行：

```bash
root=/root/likeda
python3 scripts/prepare_research_host.py \
  --root "$root" --output "$root/research_profile" \
  --python "$root/.envs/lladav/bin/python" \
  --language-model "$root/Models/LLaDA-V" \
  --vision-model "$root/Models/siglip2-so400m-patch14-384"
```

如果依赖分开放置，加上 `--packages /path/to/packages`，依赖目录也要位于工作根下。若环境尚未安装，从第一节的 `install_env.py lladav` 开始。模型文件应来自固定 revision，可通过镜像下载后以仓库权重清单校验。准备脚本逐文件核对 SHA256，模型视图链接已有权重，仅在新目录生成本机视觉塔配置。成功后生成 `cpu_ready.json` 和 `python_lladav.sh`。CPU 检查涵盖 Python、PyTorch、Transformers、Tokenizer、LLaDA-V 推理源码以及 PR0/PR1 的主要复用模块。GPU 的真实轨迹等价性需要按对应实验协议检查。
