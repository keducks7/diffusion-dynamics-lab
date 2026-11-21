# 跨机器迁移

## 1. 检出代码与准备运行时

检出 Git commit 后，用独立环境安装实验依赖。已验证的 LLaDA-V 主环境为 Python 3.10.12、PyTorch 2.4.1+cu121、Transformers 4.39.3。LLaDA2.1-mini 实验使用 PyTorch 2.8+cu128 与 Transformers 5.0 系列，使用独立环境。CUDA wheel 根据实际驱动选择。LLaDA-V 历史环境清单位于 [lladav_requirements.txt](../experiments/p4/host22642/lladav_requirements.txt)。该清单用于核对，机器相关的包必须按目标环境安装。框架实验使用 lmms-eval v0.3.3 源码及其数据插件。

```bash
cd diffusion-dynamics-lab
export DIFFUSION_LAB_CODE="$PWD"
export DIFFUSION_LAB_LLADAV_TRAIN="$PWD/runtime/lladav/train"
export DIFFUSION_LAB_EVAL="$PWD/eval"
export PYTHONPATH="$DIFFUSION_LAB_LLADAV_TRAIN:$DIFFUSION_LAB_EVAL${PYTHONPATH:+:$PYTHONPATH}"
python experiments/cotapp500/paper_driver.py --help
python experiments/visual_prefix_20261117/run.py --help
```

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
python experiments/cotapp500/paper_driver.py \
  --model "$MODEL_VIEW" --train-root "$DIFFUSION_LAB_LLADAV_TRAIN" \
  --images "$COCO_IMAGE_LIST" --length 128 --steps 128 --block 128 \
  --mode baseline --out "$RUN_ROOT/vanilla_L128"
```

CoTA、CoTA++ 参数及单次生成的 Token/NFE 记录见 [正式 worker](../experiments/server22372/reproduce512/direct/child.py)。原始 Token 限制与词级 R1 限制使用[各自的运行时补丁](../runtime/patches/README.md)。每组输出使用独立目录。

### 分块与前缀缓存

使用 [prepare_dataset.py](../experiments/visual_prefix_20261117/prepare_dataset.py) 冻结数据，再用 `run.py` 执行一个条件。

```bash
python experiments/visual_prefix_20261117/run.py \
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
