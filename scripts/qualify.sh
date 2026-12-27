#!/usr/bin/env bash
# Run only on a provisioned machine with the pinned public inputs ready.
source "$(dirname "$0")/env.sh"
source scripts/selected.sh
[[ ! -e $VOX_RUN/logs ]] || { echo 'Use a fresh VOX_RUN' >&2; exit 2; }
mkdir -p "$VOX_RUN/logs"
run(){
    local label=$1; shift
    echo "$(date -u) begin $label"
    "$@" 2>&1 | tee "$VOX_RUN/logs/$label.log"
    echo "$(date -u) end $label"
}
if [[ ${VOX_LIVE:-0} == 1 ]]; then
    # A separate public candidate, never a substitute for the historical retest bytes.
    [[ ${VOX_RETEST:-0} == 0 && ${VOX_FILE_POLICY:-3} == 3 && $VOX_FACTOR == 3 ]] || exit 2
    export VOX_FILE_POLICY=3
    run build scripts/build.sh
    run plan python -c 'import torch, _vox; torch.cuda.init(); d=_vox.Plan(3).info(); print(d); assert d["file_policy"]==3 and d["grid"]==3*d["sm_count"] and not d["phases"]'
elif [[ ${VOX_RETEST:-0} == 1 ]]; then
    # Validate the exact calibrated bytes; do not silently rebuild a different module.
    run selected python -m bench.retest bind --factor "$VOX_FACTOR"
else
    export VOX_FILE_POLICY=-1
    run build scripts/build.sh
fi
run device python -m bench.device_smoke
run tiny scripts/check.sh
run production scripts/sanitize.sh
run ops scripts/ops.sh
run validation python -m bench.validate --factor "$VOX_FACTOR"
run demo python -m bench.demo --mode full --factor "$VOX_FACTOR"
modes=(full layerwise graph graph-layer)
if [[ ${VOX_RETEST:-0} == 1 || ${VOX_LIVE:-0} == 1 ]]; then modes+=(graph-compact); fi
for m in "${modes[@]}";do run "trace-$m" scripts/trace.sh "$m";done
python -m bench.control_inventory "$VOX_RUN/traces" --binary .build/current/_vox*.so > "$VOX_RUN/control-inventory.json"
run independent scripts/count.sh
run pilot python -m bench.compare pilot --factor "$VOX_FACTOR"
run online python -m bench.online_smoke --factor "$VOX_FACTOR"
run profile scripts/profile.sh
run activity scripts/active.sh
