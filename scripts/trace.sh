#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
mode=${1:?full, layerwise, graph or graph-layer}
case $mode in full|layerwise|graph|graph-layer|graph-compact) ;; *) exit 2;; esac
mkdir -p "$VOX_RUN/traces"
stem=$VOX_RUN/traces/$mode
[[ ! -e $stem.json && ! -e $stem.nsys-rep ]] || exit 2
timeout -k 15 300 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
    python -m bench.demo --trace --mode "$mode" --factor "${VOX_FACTOR:-1}"
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
python -m bench.trace_result "$stem"
