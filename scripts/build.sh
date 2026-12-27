#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ $(uname -s) == Linux ]] || { echo 'Need a Linux GPU host' >&2; exit 1; }
python -c 'from vox.assets import require_gpu; require_gpu()'
mkdir -p .build
b=$(mktemp -d "$PWD/.build/cubin.XXXXXXXX")
cuda_home=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
case ${VOX_VALUE_GROUPS:-32} in 8|32) ;; *) exit 2;; esac
case ${VOX_MIN_CTA:-0} in 0|3|4|5) ;; *) exit 2;; esac
case ${VOX_PREFETCH:-0} in 0|1|2|3|4|5|6) ;; *) exit 2;; esac
case ${VOX_VALUE_UNROLL:-0} in 0|2|4) ;; *) exit 2;; esac
case ${VOX_DOT_UNROLL:-3} in 2|3|4|6) ;; *) exit 2;; esac
case ${VOX_STRIPE:-0} in 0|1|2) ;; *) exit 2;; esac
case ${VOX_PHASES:-0} in 0|1) ;; *) exit 2;; esac
case ${VOX_HOIST:-0}:${VOX_SHARED:-0} in 0:0|0:1|1:0|1:1|0:2|1:2) ;; *) exit 2;; esac
case ${VOX_SPILL:-0}:${VOX_WEIGHT_POLICY:-0} in 0:0|0:1|1:0|1:1|0:2|1:2) ;; *) exit 2;; esac
case ${VOX_WARP_ROUND:-0}:${VOX_HEAD:-0} in 0:0|0:1|1:0|1:1|2:0|2:1|0:2|1:2|2:2) ;; *) exit 2;; esac
case ${VOX_DOT_TREE:-0} in 0|1|2|3|4|5|6|7|8|9) ;; *) exit 2;; esac
case ${VOX_MMA_QK:-0} in 0|1|2|3) ;; *) exit 2;; esac
case ${VOX_RMS:-0} in 0|1|2) ;; *) exit 2;; esac
case ${VOX_PROB_TREE:-0} in 0|1|2|3|4) ;; *) exit 2;; esac
case ${VOX_PACKET:-0} in 0|1|2) ;; *) exit 2;; esac
if [[ ${VOX_HEAD:-0} = 2 && ${VOX_PACKET:-0} = 0 ]];then exit 2;fi
case ${VOX_SHORT:-0} in 0|64|128) ;; *) exit 2;; esac
case ${VOX_GRAPH_SHORT:-0} in 0|128) ;; *) exit 2;; esac
case ${VOX_VCACHE:-0} in 0|1) ;; *) exit 2;; esac
case ${VOX_VPIPES:-0} in 0|2|4|8) ;; *) exit 2;; esac
case ${VOX_SOFT:-0} in 0|1|2) ;; *) exit 2;; esac
case ${VOX_QVEC:-0} in 0|1) ;; *) exit 2;; esac
case ${VOX_LOOK:-0} in 0|2|4) ;; *) exit 2;; esac
case ${VOX_QSHARE:-0} in 0|2|4) ;; *) exit 2;; esac
defs=(-DVOX_QSHARE="${VOX_QSHARE:-0}" -DVOX_QVEC="${VOX_QVEC:-0}" -DVOX_LOOK="${VOX_LOOK:-0}" -DVOX_SOFT="${VOX_SOFT:-0}" -DVOX_VCACHE="${VOX_VCACHE:-0}" -DVOX_VPIPES="${VOX_VPIPES:-0}" -DVOX_GRAPH_SHORT="${VOX_GRAPH_SHORT:-0}" -DVOX_SHORT="${VOX_SHORT:-0}" -DVOX_PACKET="${VOX_PACKET:-0}" -DVOX_PROB_TREE="${VOX_PROB_TREE:-0}" -DVOX_RMS="${VOX_RMS:-0}" -DVOX_MMA_QK="${VOX_MMA_QK:-0}" -DVOX_DOT_TREE="${VOX_DOT_TREE:-0}" -DVOX_WARP_ROUND="${VOX_WARP_ROUND:-0}" -DVOX_HEAD="${VOX_HEAD:-0}" -DVOX_SPILL="${VOX_SPILL:-0}" -DVOX_WEIGHT_POLICY="${VOX_WEIGHT_POLICY:-0}" -DVOX_HOIST="${VOX_HOIST:-0}" -DVOX_SHARED="${VOX_SHARED:-0}" -DVOX_PHASES="${VOX_PHASES:-0}" -DVOX_STRIPE="${VOX_STRIPE:-0}" -DVOX_DOT_UNROLL="${VOX_DOT_UNROLL:-3}" -DVOX_VALUE_UNROLL="${VOX_VALUE_UNROLL:-0}" -DVOX_MIN_CTA="${VOX_MIN_CTA:-0}" -DVOX_PREFETCH="${VOX_PREFETCH:-0}")
flags=("${defs[@]}" -DVOX_VALUE_GROUPS="${VOX_VALUE_GROUPS:-32}" -std=c++17 -O3 -lineinfo -arch=sm_120 -Xptxas=-v)
nvcc "${flags[@]}" cuda/check.cu -ldl -o "$b/check" 2>&1 |tee "$b/tiny.log"
python -m vox.oracle --fixture "$b/tiny.bin"
for mode in full layer; do timeout 90 "$b/check" "$b/tiny.bin" "$mode" |tee "$b/$mode.txt"; done
nvcc "${flags[@]}" -Xcompiler=-fPIC -c cuda/decoder.cu -o "$b/decoder.o" 2>&1 |tee "$b/ptxas.log"
read -ra inc <<< "$(python -m pybind11 --includes)"
so="$b/_vox$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
c++ -O3 "${defs[@]}" -DVOX_VALUE_GROUPS="${VOX_VALUE_GROUPS:-32}" -std=c++17 -shared -fPIC -fvisibility=hidden -I"$cuda_home/include" -I"$cuda_home/include/cccl" "${inc[@]}" cuda/bindings.cpp "$b/decoder.o" -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" -lcudart -ldl -o "$so"
cuobjdump --list-elf "$so" | tee "$b/cubins.txt"
cuobjdump --dump-sass "$so" >"$b/kernels.sass"
grep -q 'sm_120' "$b/cubins.txt" && grep -q 'vox_step' "$b/kernels.sass" || exit 1
PYTHONPATH="$b:$PYTHONPATH" python -c 'import torch, _vox; torch.cuda.init();print(_vox.Plan(1).info())'
sha256sum "$so" |tee "$b/digest"
if [[ -n ${VOX_TRIAL:-} ]]; then
  [[ $VOX_TRIAL =~ ^[a-z0-9-]+$ ]] || exit 2
  ln -sT "$b" ".build/trial-$VOX_TRIAL"
  exit
fi
if [[ -e .build/current && ! -L .build/current ]]; then exit 1; fi
ln -s "$b" "$b.new"; mv -Tf "$b.new" .build/current
