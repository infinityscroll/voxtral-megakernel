#!/usr/bin/env bash
# Separate from the decoder build, selection and historical validation.
set -euo pipefail
usage() { echo 'usage: scripts/audio-ops.sh build | check [--trials N] | sanitize' >&2; exit 2; }
case ${1:-} in
    build|sanitize) [[ $# == 1 ]] || usage ;;
    check) ;;
    *) usage ;;
esac
[[ $(uname -s) == Linux ]] || { echo 'Need the pinned Linux SM120 host' >&2; exit 1; }
source "$(dirname "$0")/env.sh"
case $1 in
check)
    shift
    exec python -m bench.check_audio_ops "$@"
    ;;
sanitize)
    for tool in memcheck synccheck racecheck; do
        dir="$VOX_RUN/audio-ops-$tool"
        mkdir "$dir"
        VOX_RUN="$dir" timeout -k 10 240 compute-sanitizer --tool "$tool" --error-exitcode 99 \
            --kernel-name kns=vox_audio_ python -m bench.check_audio_ops --trials 8 2>&1 | tee "$dir/tool.log"
        if [[ $tool == racecheck ]]; then
            grep -q 'RACECHECK SUMMARY: 0 hazards displayed' "$dir/tool.log"
        else
            grep -q 'ERROR SUMMARY: 0 errors' "$dir/tool.log"
        fi
    done
    exit 0
    ;;
esac

python -c 'from vox.audio_ops import _runtime; print(_runtime())'
mkdir -p .build
b=$(mktemp -d "$PWD/.build/audioops.XXXXXXXX")
cuda_home=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
read -ra inc <<< "$(python -m pybind11 --includes)"
read -r root abi < <(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent,int(torch._C._GLIBCXX_USE_CXX11_ABI))')
so="$b/_vox_audio_ops$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
flags=(-std=c++17 -O3 -lineinfo -gencode=arch=compute_120,code=sm_120 -Xcompiler=-fPIC -Xptxas=-v)
nvcc "${flags[@]}" -c cuda/audio_ops.cu -o "$b/device.o" 2>&1 | tee "$b/ptxas.log"
c++ -O3 -std=c++20 -shared -fPIC -fvisibility=hidden -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$cuda_home/include" -I"$cuda_home/include/cccl" "${inc[@]}" \
    -I"$root/include" -I"$root/include/torch/csrc/api/include" \
    -x c++ cuda/audio_ops.cu -x none "$b/device.o" \
    -L"$root/lib" -Wl,-rpath,"$root/lib" -ltorch_python -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 \
    -L"$cuda_home/lib64" -Wl,-rpath,"$cuda_home/lib64" -lcudart -o "$so"
cuobjdump --list-elf "$so" | tee "$b/cubins.txt"
cuobjdump --dump-sass "$so" >"$b/kernels.sass"
grep -q 'sm_120' "$b/cubins.txt"
for name in rms rope gate; do grep -q "vox_audio_$name" "$b/kernels.sass"; done
python - "$so" "${flags[@]}" <<'PY'
from pathlib import Path
import subprocess
import sys
from vox.assets import digest, save
from vox.audio_ops import _load, _runtime

lib = Path(sys.argv[1])
_, runtime = _runtime()
build = dict(runtime, binary_sha256=digest(lib), nvcc_flags=sys.argv[2:],
             nvcc=subprocess.check_output(['nvcc', '--version'], text=True).strip(),
             compiler=subprocess.check_output(['c++', '--version'], text=True).splitlines()[0])
save(lib.with_name('build.json'), build)
print(_load(lib.parent, runtime)[1])
PY
if [[ -e .build/audio-ops && ! -L .build/audio-ops ]]; then exit 1; fi
ln -s "$b" "$b.new"
mv -Tf "$b.new" .build/audio-ops
