#!/usr/bin/env bash
set -euo pipefail
P=/root/lkd/dLLM-dVLM-Phenomena
export PYTHONPATH=/root/lkd/cota-22938/paper_runtime/train:$P/eval
export HF_ENDPOINT=https://hf-mirror.com HF_HOME="$P/.cache/p2" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True LLADA_CONF_GEN_ONLY=1
exec /root/lkd/cota-22938/env/bin/python -u "$P/experiments/p2p3/p2.py" --gpu 0
