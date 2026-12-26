#!/bin/sh
set -eu
cd "${VEGR_ROOT:-$PWD}"
case "$1" in
    joint) : "${CUDA_VISIBLE_DEVICES:?GPU UUID required}"
           set -- 181446 ;;
    single) : "${CUDA_VISIBLE_DEVICES:?GPU UUID required}"
            set -- 197350 308160 386912 532503 ;;
    *) exit 2 ;;
esac
if [ "$#" = 1 ]; then stage=joint; else stage=single; fi
exec "${VEGR_PYTHON:-$PWD/checkout/.envs/lladav/bin/python}" EXP14-P4/worker.py --out "EXP14-P4/${stage}_attempt1" --images "$@"
