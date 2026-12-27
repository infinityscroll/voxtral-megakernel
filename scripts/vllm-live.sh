#!/usr/bin/env bash
# Standalone control: don't source scripts/env.sh (different PyTorch ABI).
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
venv=${VOX_VLLM_ENV:-${VOX_DATA:-$PWD/.data}/vllm-env}
case ${1:-} in
  install)
    [[ $# == 1 && $(uname -sm) == 'Linux x86_64' && ! -e "$venv" ]] || {
      echo 'Install requires Linux x86_64 and a fresh VOX_VLLM_ENV directory' >&2; exit 2; }
    wheel=$(python3 -B -c 'from bench.vllm_live import VLLM; w=VLLM["distribution"]; print(w["url"]+"#sha256="+w["sha256"])')
    uv venv --python 3.12 "$venv"
    uv pip install --python "$venv/bin/python" "vllm[audio] @ $wheel" \
      'mistral-common[audio]==1.13.1' transformers==5.27.1 websockets==16.0 soundfile==0.14.0
    uv pip check --python "$venv/bin/python"
    uv pip freeze --python "$venv/bin/python" > "$venv/installed.txt"
    ;;
  prepare-model) exec python3 -B -m bench.vllm_live "$@" ;;
  serve|replay)
    if [[ ${2:-} == --help || ${2:-} == -h ]]; then exec python3 -B -m bench.vllm_live "$@"; fi
    [[ -x "$venv/bin/python" ]] || { echo "Missing VOX_VLLM_ENV: $venv (run scripts/vllm-live.sh install)" >&2; exit 2; }
    export PATH="$venv/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_DISABLE_COMPILE_CACHE=1
    exec "$venv/bin/python" -B -m bench.vllm_live "$@"
    ;;
  -h|--help) exec python3 -B -m bench.vllm_live --help ;;
  *) echo 'usage: scripts/vllm-live.sh {install|prepare-model|serve|replay} [options]' >&2; exit 2 ;;
esac
