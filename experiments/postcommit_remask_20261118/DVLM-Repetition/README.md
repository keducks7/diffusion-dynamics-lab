# dVLM Repetition · 四组 100 图

用户修订后的正式矩阵有 400 条路径。四组用同一冻结图像和 Prompt，分组单独运行、归档、审阅和训练诊断模型。跨组仅报告同图配对或明确标记的描述性差异。

| 配置名 | L/B | 提交 |
| --- | --- | --- |
| `full_top1` | 256/256 | 总 S256，名义每轮 1 个位置 |
| `block32_threshold_090` | 256/32 | 当前块合法 Top-1 概率 ≥0.90 全提交，空集回退一个；每块至多 32 轮 |
| `block32_top1` | 256/32 | 总 S256，8 块 × 32 步，名义每轮 1 个位置 |
| `full_fixed_s128` | 256/256 | 总 S128，名义每轮 2 个位置 |

全部是同一原生 LLaDA-V、FP16、温度 0、seed 0、无特征/KV 缓存复用、无 T2M。B32 的 Forward 仍含完整后缀 MASK，只在活动块提交。阈值使用 PR2 的绝对概率规则，阈值相等视为达标。原生 EOT 未改动。名义步数只定义配额，实际 NFE 单独计数。旧 COCO24、PR2/PR3 审计与新四组分开；当前四组之外的步数或阈值不自动加入。

## 1. 冻结输入与历史审计

准备原项目归档 `STUDY_ARCHIVE`（其下有 `E8/`、`BC0/`、`PR2/` 与 `PR3/`），以及一个未按重复筛选的预先声明 COCO 图片名单，例如历史随机 `coco500_seed42.json`。复现论文的筛选版 final500 有重复率先验，不能直接用来估计自然发生率。名单形如 `{"files":["COCO_val2014_000000000428.jpg",...]}`，或包含 `image`、`image_id`、可选 `image_sha256` 的对象数组。JPEG 根目录由你提供。程序排除 E8/BC0 和 PR2/PR3 图像 ID，`--exclude` 可传其他已使用开发图像 ID 的 JSON 数组。若排除后不足 100 张，准备阶段报错。

```bash
LAB=/path/to/diffusion-dynamics-lab
EXP="$LAB/experiments/postcommit_remask_20261118/DVLM-Repetition"
RUN=/path/to/unique-dvlm-run
python "$EXP/prepare.py" --archive "$STUDY_ARCHIVE" --image-pool "$COCO_POOL_JSON" \
  --images "$COCO_IMAGE_DIR" --out "$RUN"
```

`prepare.py` 只读旧结果，实际校验旧 PR2/PR3 完整文件 SHA、E8/BC0 逐条轨迹 SHA、100 张新图像 SHA 和图像解码。早期 S32/S64 轨迹与新组的配置或图片不符，只列在历史审计。生成 manifest 后，改代码或协议必须建新目录冻结。报告 `code_commit` 为准备时仓库 HEAD，实际新目录代码另有逐文件 SHA。

## 2. 自行验收与运行

使用仓库 [LLaDA-V 环境准备](../../../docs/MIGRATION.md) 产生的独立 profile。代码严格核对同一权重 revision、模型视图 SHA、原生采样器 SHA、Torch 2.4.1 CUDA 12.1、Transformers 4.39.3 及 FP16。若服务器环境不同，需先准备对应 profile。每条命令只接受一个配置。运行前选择 GPU 并使用所在主机统一的研究 GPU 锁目录。运行器记录实际共享显存，等至少 32,000 MiB 持续 60 秒才启动，低于 4,096 MiB 仅停止本进程。程序不登录服务器、不排队运行其他组。

```bash
export CUDA_VISIBLE_DEVICES=0
PROFILE=/path/to/research_profile
LOCKS=/path/to/shared-gpu-lock-directory
GROUP=full_top1  # 分别替换为四个配置名
"$PROFILE/python_lladav.sh" "$EXP/generate.py" smoke --config "$GROUP" \
  --out "$RUN" --weight-receipt "$PROFILE/weight_verification.json" --lock-root "$LOCKS"
"$PROFILE/python_lladav.sh" "$EXP/generate.py" run --config "$GROUP" \
  --out "$RUN" --weight-receipt "$PROFILE/weight_verification.json" --lock-root "$LOCKS"
```

smoke 比较只读提交记录与详细预测＋Attention 观察路径的逐步选择、输出 IDs、真实 NFE、内部及终点 EOT。固定配额另比较未注入的原生函数。阈值组的基准是相同 τ 策略、关闭详细观察的路径，和原生 Top-K 的差异属于实验定义。smoke 单列算量。正式路径在 `groups/<配置>/measured/`；smoke、重放与正式分开目录。

全词表预测熵和相邻有效轮次 JS 在线从完整分布算，存标量，分布只保留上一轮。Attention 旁路读取真实 SDPA Q/K，在第 8、16、24、31 层逐 Head 汇总。默认每轮活动块最多记录 8 个 MASK Query 和 4 个已提交 Query，保存原生生成的代表性覆盖而非全矩阵。图像换行分隔向量从视觉区排除。视觉内部 JS 只比较同坐标相邻有效帧，视觉质量接近零的熵和漂移记缺测。ROI 空间热图未开启，不能把视觉 Token 序号当像素。

## 3. 离线分析与事实审阅

```bash
python "$EXP/analyze.py" --run "$RUN" --tokenizer "$TOKENIZER_JSON" --out "$RUN/analysis_first"
# 审阅并另存 JSONL 后，在新分析目录重算
python "$EXP/analyze.py" --run "$RUN" --tokenizer "$TOKENIZER_JSON" \
  --review "$REVIEW_JSONL" --out "$RUN/analysis_reviewed"
G="$RUN/analysis_reviewed/$GROUP"
python "$EXP/detect.py" --group "$G" --out "$G/detection"
python "$EXP/figures.py" --group "$G" --detection "$G/detection" --out "$G/figures"
```

依赖见 `requirements-analysis.txt`。每组的 `semantic_review_queue.jsonl` 绑定输出文本指纹与图片 SHA。审阅后将记录改为 `status=REVIEWED`，填写 `reviewer_type=HUMAN_INDEPENDENT|ASSISTANT|AUTOMATED`、`language`、`refusal`、`invalid`，以及 `claims`。每条命题含 `fact_id`、`type`、`chars=[起,止)`、`quote` 和 `label`。标签为 `NOVEL_SUPPORTED|REPEATED_SUPPORTED|CONTRADICTED|UNVERIFIABLE|NON_VISUAL|UNPARSED`。复述使用相同 fact ID；配对事实保留要求两臂明确共享同一个图像命题清单 SHA。检测只读取当前和过去的预测特征，未来只用于真值。Task B 取每个确切跨度和观测类型的首次候选。Task A 每轮系统抽取至多 8 个当前合法 MASK。预测窗的 1 包括当前判定后即将执行的提交，2 和 4 含相应后续；不足完整预测窗单列缺测。同图所有位置与轮次走同一折。报告只提供真实结果与待判 Gate；独立验证或新增探针均由用户决定并手动运行。

## 4. 冻结的详细回放和图像反事实

分析导出 `reference_query_plan.json`，用于在选定原生路径里采集事件 Query/Reference（每轮最多 64 Query）。挑选少量路径，按以下方式回放。回放保存于 `replays/` 并核对全轨迹，诊断成本不算新的正式样本。

```bash
"$PROFILE/python_lladav.sh" "$EXP/generate.py" replay --config "$GROUP" --image-id "$IMAGE_ID" \
  --out "$RUN" --weight-receipt "$PROFILE/weight_verification.json" --lock-root "$LOCKS" \
  --replay-reference "$MEASURED_RECORD" --reference-sha256 "$MEASURED_SHA" \
  --query-plan "$G/reference_query_plan.json"
```

`counterfactual.py` 启动前验证人工填写的视觉 Gate 文件（`status`、`allow_fixed_state_probe`、`evidence`、`evidence_sha256`）。冻结 spec 含 `frozen_before_probe=true`、`gate_sha256`、`cases`，每例含 `path`、`native_sha256`、`forward`、`state_sha256`（规范 JSON SHA）、`positions`、`donor_image_id`、可选 `reviewed_fact_candidate_ids`。探针保持已验收文本状态，可选同几何黑图和另一真实图重新 Prefill，逐状态算 Real/Blank、Real/Mismatch 分布差，未执行续推。对照图几何不匹配时失败并保留已有记录。
