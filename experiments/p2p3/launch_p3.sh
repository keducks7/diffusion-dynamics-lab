#!/usr/bin/env bash
set -euo pipefail
P=/root/lkd/dLLM-dVLM-Phenomena
export HF_ENDPOINT=https://hf-mirror.com HF_HOME="$P/.cache/p3/huggingface" HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
export TMPDIR="$P/.cache/p3/tmp" PIP_CACHE_DIR="$P/.cache/p3/pip"
export PYTHONPATH="$P/experiments/p2p3"
mkdir -p "$TMPDIR" "$P/outputs/p3" "$P/.envs"
PY=/root/lkd/cota-22938/env/bin/python
"$PY" -u "$P/experiments/p2p3/prepare_p3.py" > "$P/outputs/p3/download.log" 2>&1
for pair in mini21:5.0.0 mini20:4.57.1; do
    model=${pair%%:*};version=${pair#*:};env="$P/.envs/p3_$model"
    if ! test -x "$env/bin/python"; then /opt/miniconda3/envs/lkd/bin/python -m venv "$env"; fi
    if ! test -f "$env/install.ready"; then
      "$env/bin/pip" install --index-url https://pypi.org/simple torch==2.8.0 "transformers==$version" accelerate==1.12.0 safetensors==0.8.0 sentencepiece pillow numpy > "$P/outputs/p3/install_$model.log" 2>&1
      "$env/bin/pip" freeze > "$P/outputs/p3/environment_$model.freeze.txt"
      touch "$env/install.ready"
    fi
    "$env/bin/python" -u "$P/experiments/p2p3/p3.py" --gpu 3 --model "$model" > "$P/outputs/p3/run_$model.log" 2>&1 || { "$env/bin/python" "$P/experiments/p2p3/report.py" p3; echo "$model failed or blocked; see log"; }
done
