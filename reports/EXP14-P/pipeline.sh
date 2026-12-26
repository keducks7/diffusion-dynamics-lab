#!/bin/sh
set -eu
phase="$1"
gpu="$2"
cd "${VEGR_ROOT:-$PWD}"
export CUDA_VISIBLE_DEVICES="$gpu"
for stage in dev test; do
  "${VEGR_PYTHON:-$PWD/checkout/.envs/lladav/bin/python}" EXP14-P/worker.py --phase "$phase" --panel "EXP14-P/${phase}_${stage}.json" --out "EXP14-P/${phase}_${stage}_attempt1" > "EXP14-P/${phase}_${stage}.log" 2>&1
  test -s "EXP14-P/${phase}_${stage}_attempt1/complete.json"
done
