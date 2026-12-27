#!/usr/bin/env bash
# Separate worktree, pinned stack and data cache. Does not rent or stop a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export VOX_RUN=${VOX_RUN:-$PWD/.runs/file-retest}
source scripts/env.sh
source scripts/selected.sh
export VOX_RETEST=1
stage=${1:-all}
case $stage in build|select|qualify|files|decoder|all) ;; *) exit 2;; esac

if [[ $stage == all || $stage == build ]]; then
    mkdir -p "$VOX_RUN/build-logs"
    names=(native share transpose vector)
    # Compilation and independent tiny smoke only. No timed jobs overlap.
    tasks=()
    for i in "${!names[@]}";do
        n=${names[i]}
        [[ ! -e .build/trial-$n ]] || { echo 'Use a fresh worktree';exit 2; }
        VOX_TRIAL=$n VOX_FILE_POLICY=$i scripts/build.sh > "$VOX_RUN/build-logs/$n.log" 2>&1 &
        tasks+=("$!")
    done
    failed=0
    for task in "${tasks[@]}";do wait "$task" || failed=1;done
    if (( failed ));then tail -25 "$VOX_RUN"/build-logs/*.log;exit 1;fi
fi
if [[ $stage == all || $stage == select ]];then
    PYTHONPATH="$PWD/.build/trial-native:$PYTHONPATH" python -u -m bench.retest select --factor "$VOX_FACTOR"
    # A selection can only refer to a local build with the recorded checksum.
    python - <<'PY'
import os
from pathlib import Path
from vox.assets import ROOT,RUN,digest
from bench.retest_metrics import selection
s=selection(RUN); label=s['selected']
lib,=(ROOT/'.build'/('trial-'+label)).glob('_vox*.so')
if digest(lib)!=s['binaries'][label]['sha256']:raise RuntimeError('stale winner')
slot=ROOT/'.build/current'
if slot.exists() and not slot.is_symlink():raise FileExistsError(slot)
next_path=slot.with_name('selected.tmp')
next_path.symlink_to(lib.resolve().parent);os.replace(next_path,slot)
PY
fi
if [[ $stage == all || $stage == qualify ]];then
    VOX_FILE_POLICY=$(python -c 'from vox.assets import RUN;from bench.retest_metrics import POLICIES,selection;print(POLICIES.index(selection(RUN)["selected"]))')
    export VOX_FILE_POLICY
    scripts/qualify.sh
fi
if [[ $stage == all || $stage == files ]];then
    : "${VOX_INCUMBENT_SO:?Path to the original, qualified native library}"
    : "${VOX_INCUMBENT_RUN:?Output directory from the first qualified study}"
    python -m bench.cohort
    python -u -m bench.retest files --factor "$VOX_FACTOR"
fi
if [[ $stage == decoder ]];then
    python -u -m bench.compare decoder --factor "$VOX_FACTOR"
fi
