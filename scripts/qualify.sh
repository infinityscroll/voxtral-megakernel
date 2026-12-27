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
run build scripts/build.sh
run device python -m bench.device_smoke
run tiny scripts/check.sh
run production scripts/sanitize.sh
run ops scripts/ops.sh
run validation python -m bench.validate --factor "$VOX_FACTOR"
run demo python -m bench.demo --mode full --factor "$VOX_FACTOR"
for m in full layerwise graph graph-layer;do run "trace-$m" scripts/trace.sh "$m";done
python -m bench.control_inventory "$VOX_RUN/traces" --binary .build/current/_vox*.so > "$VOX_RUN/control-inventory.json"
run independent scripts/count.sh
run pilot python -m bench.compare pilot --factor "$VOX_FACTOR"
run online python -m bench.online_smoke --factor "$VOX_FACTOR"
run profile scripts/profile.sh
run activity scripts/active.sh
