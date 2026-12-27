#!/usr/bin/env bash
# Does not rent hardware. Downloads ~9.3 GB on an existing Linux GPU machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export VOX_RUN=${VOX_RUN:-$PWD/.runs/reproduction}
scripts/setup.sh
source scripts/env.sh
python -m vox.assets model
python -m vox.assets audio
scripts/qualify.sh
scripts/evaluate.sh all
