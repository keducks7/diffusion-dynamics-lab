#!/bin/sh
set -eu
mode="$1"
gpu="$2"
cd "${VEGR_ROOT:-$PWD}"
for count in $(seq 1 240); do
    if test -s EXP13-A3/dev_gpu0_attempt1/complete.json && test -s EXP13-A3/dev_gpu1_attempt1/complete.json; then
        exec env CUDA_VISIBLE_DEVICES="$gpu" "${VEGR_PYTHON:-$PWD/checkout/.envs/lladav/bin/python}" EXP13-A3/diagnostics.py --mode "$mode" --out "EXP13-A3/${mode}_attempt1"
    fi
    sleep 2
done
exit 2
