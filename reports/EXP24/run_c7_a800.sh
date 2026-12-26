#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?GPU UUID required}"
root="${VEGR_ROOT:-$PWD}"
cd "$root"
study="$root/checkout/experiments/postcommit_remask_20261118"
export PYTHONPATH="${LLADAV_PACKAGES:+$LLADAV_PACKAGES:}$root/checkout:$study/shared:$study/E8:$study/PR1:$study:$study/e3:$study/sources/p5v:$root/checkout/runtime/lladav/train:$root/checkout/eval:$root/checkout/experiments/p4:$root/checkout/experiments/p5l"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_OFFLINE=1 PYTHONUNBUFFERED=1 LLADA_CONF_GEN_ONLY=1
export DIFFUSION_LAB_LLADAV_TRAIN="$root/checkout/runtime/lladav/train"
export DYNAMICS_MODEL_VIEW="$root/profile/paper_model"
export PR0_TOKENIZER_PATH="$DYNAMICS_MODEL_VIEW/tokenizer.json"
exec "${VEGR_PYTHON:-$PWD/checkout/.envs/lladav/bin/python}" -B EXP24/run_threshold08.py "$@"
