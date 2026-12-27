#!/usr/bin/env bash
# Each program opens the same evidence-bound gates before timing. An occupied
# result path is never an implicit request to discard or overwrite a trial.
source "$(dirname "$0")/env.sh"
source scripts/selected.sh
job=${1:-all}
case $job in
    all|decoder|files|stream) ;;
    *) echo 'expected all, decoder, files or stream' >&2;exit 2;;
esac
if [[ $job == all || $job == decoder ]]; then
    python -u -m bench.compare decoder --factor "$VOX_FACTOR"
fi
if [[ $job == all || $job == files ]]; then
    python -u -m bench.compare files --factor "$VOX_FACTOR"
fi
if [[ $job == all || $job == stream ]]; then
    selected=$(python -c 'from vox.assets import RUN,load; print(load(RUN/"decoder"/"manifest.json")["graph_control"])')
    [[ $selected == graph || $selected == graph-layer ]] || exit 2
    for m in full "$selected" stock layerwise; do
        python -u -m bench.streaming --mode "$m" --factor "$VOX_FACTOR" --ticks 11250 --pace
    done
fi
