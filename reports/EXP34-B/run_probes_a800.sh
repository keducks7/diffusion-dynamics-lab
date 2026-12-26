#!/usr/bin/env bash
set -euo pipefail
cd "${VEGR_ROOT:-$PWD}"
study="$PWD/checkout/experiments/postcommit_remask_20261118"
export PYTHONPATH="${LLADAV_PACKAGES:+$LLADAV_PACKAGES:}$PWD/checkout:$study/shared:$study/E8:$study/PR1:$study:$study/e3:$study/sources/p5v:$PWD/checkout/runtime/lladav/train:$PWD/checkout/eval:$PWD/checkout/experiments/p4:$PWD/checkout/experiments/p5l"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_OFFLINE=1 PYTHONUNBUFFERED=1 LLADA_CONF_GEN_ONLY=1
export DIFFUSION_LAB_LLADAV_TRAIN="$PWD/checkout/runtime/lladav/train"
export DYNAMICS_MODEL_VIEW="$PWD/profile/paper_model"
export PR0_TOKENIZER_PATH="$DYNAMICS_MODEL_VIEW/tokenizer.json"
exec "${VEGR_PYTHON:-$PWD/checkout/.envs/lladav/bin/python}" -B EXP34-B/probes.py --panel EXP34-B/counterfactual_plan.json "$@"
