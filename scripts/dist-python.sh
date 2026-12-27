#!/usr/bin/env bash
# Keep the caller's cwd, but never resolve modules from it or the user site.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ ${VOX_DATA:-} == /* ]] || { echo 'export VOX_DATA=/absolute/model-cache before launch' >&2; exit 2; }
[[ -x $root/.venv/bin/python ]] || { echo 'Missing local .venv; see docs/install.md' >&2; exit 2; }
unset PYTHONHOME PYTHONOPTIMIZE
caller=$PWD
source "$root/scripts/env.sh"
cd -- "$caller"
exec "$root/.venv/bin/python" -B -P -s "$@"
