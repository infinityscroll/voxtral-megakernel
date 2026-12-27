# Source from bash. Never activate or modify another project's Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export VOX_DATA=${VOX_DATA:-$PWD/.data}
export VOX_RUN=${VOX_RUN:-$PWD/.runs/current}
export PYTHONPATH="$PWD:$PWD/.build/current" PYTHONNOUSERSITE=1
export PATH="$PWD/.venv/bin:$PATH"
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$VOX_RUN"
