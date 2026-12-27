#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
[[ $(uname -s) == Linux ]] || { echo 'Need a Linux GPU host' >&2; exit 1; }
python -c 'from vox.assets import require_gpu; require_gpu()'
mkdir -p .build
b=$(mktemp -d "$PWD/.build/cubin.XXXXXXXX")
cuda_home=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
case ${VOX_PHASES:-0} in 0|1) ;; *) exit 2;; esac
case ${VOX_FILE_POLICY:--1} in -1|0|1|2|3) ;; *) exit 2;; esac
defs=(-DVOX_PHASES="${VOX_PHASES:-0}" -DVOX_FILE_POLICY="${VOX_FILE_POLICY:--1}")
flags=("${defs[@]}" -std=c++17 -O3 -lineinfo -arch=sm_120 -Xptxas=-v)
nvcc "${flags[@]}" cuda/check.cu -ldl -o "$b/check" 2>&1 |tee "$b/tiny.log"
python -m vox.oracle --fixture "$b/tiny.bin"
for mode in full layer; do timeout 90 "$b/check" "$b/tiny.bin" "$mode" |tee "$b/$mode.txt"; done
nvcc "${flags[@]}" -Xcompiler=-fPIC -c cuda/decoder.cu -o "$b/decoder.o" 2>&1 |tee "$b/ptxas.log"
read -ra inc <<< "$(python -m pybind11 --includes)"
so="$b/_vox$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
torch_inc=(); torch_lib=();host_std=c++17
if (( ${VOX_FILE_POLICY:--1} >= 0 )); then
    host_std=c++20
    read -r root abi < <(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent,int(torch._C._GLIBCXX_USE_CXX11_ABI))')
    torch_inc=("-I$root/include" "-I$root/include/torch/csrc/api/include" "-D_GLIBCXX_USE_CXX11_ABI=$abi")
    torch_lib=("-L$root/lib" "-Wl,-rpath,$root/lib" -ltorch_python -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10)
fi
c++ -O3 "${defs[@]}" -std="$host_std" -shared -fPIC -fvisibility=hidden \
   -I"$cuda_home/include" -I"$cuda_home/include/cccl" "${inc[@]}" "${torch_inc[@]}" \
   cuda/bindings.cpp "$b/decoder.o" "${torch_lib[@]}" -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" -lcudart -ldl -o "$so"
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
