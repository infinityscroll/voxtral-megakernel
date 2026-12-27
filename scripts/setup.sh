#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname -s) == Linux ]] || { echo 'Need a Linux GPU host' >&2; exit 1; }
base=${VOX_BASE_PYTHON:-$(command -v python3)}
"$base" -c 'import torch,sys;print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name());assert sys.version_info[:2]==(3,12) and torch.__version__.split("+")[0]=="2.15.0" and torch.version.cuda=="13.2" and torch.cuda.get_device_capability()==(12,0)'
[[ -x .venv/bin/python ]] || uv venv --system-site-packages --python "$base" .venv
mkdir -p .build
"$base" -m pip list --format=freeze | grep -Ei '^(torch|triton|torchvision|torchaudio)==' >.build/base.txt
uv pip install --python .venv/bin/python --no-deps -c .build/base.txt -r manifests/linux.lock
source scripts/env.sh
python -c 'import torch,pybind11,soundfile,transformers; from transformers import AutoProcessor,VoxtralRealtimeForConditionalGeneration; from vox.assets import require_gpu;require_gpu();print(torch.__version__,transformers.__version__,pybind11.__version__); a=torch.ones(32,device="cuda",dtype=torch.bfloat16);assert (a@a).item()==32'
