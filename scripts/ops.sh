#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ $(uname -s) == Linux ]] || exit 1
python -c 'from vox.assets import require_gpu; require_gpu()'
[[ ! -e $VOX_RUN/ops.so && ! -e $VOX_RUN/ops.json ]] || exit 2
nvcc -std=c++17 -O3 -arch=sm_120 -Xcompiler=-fPIC -shared cuda/check_ops.cu -o "$VOX_RUN/ops.so"
python -m bench.check_ops --tag ops --all-lengths
