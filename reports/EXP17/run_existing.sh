#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Set this to the UUID of a GPU authorized for the experiment}"
root="${VEGR_ROOT:-$PWD}"
cd "$root"
study="$root/checkout/experiments/postcommit_remask_20261118"
export PYTHONPATH="$root/checkout:$study/shared:$study/E8:$study/PR1:$study:$study/e3:$study/sources/p5v:$root/checkout/runtime/lladav/train:$root/checkout/eval:$root/checkout/experiments/p4:$root/checkout/experiments/p5l"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_OFFLINE=1
export PYTHONUNBUFFERED=1
python="${VEGR_PYTHON:-$root/checkout/.envs/lladav/bin/python}"
export DIFFUSION_LAB_LLADAV_TRAIN="$root/checkout/runtime/lladav/train"
export DYNAMICS_MODEL_VIEW="$root/profile/paper_model"
export PR0_TOKENIZER_PATH="$DYNAMICS_MODEL_VIEW/tokenizer.json"
export LLADA_CONF_GEN_ONLY=1
exec "$python" -B VEGR-v2/../EXP17/run.py "$@"
