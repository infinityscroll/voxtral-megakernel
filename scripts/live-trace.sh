#!/usr/bin/env bash
# Capture one diagnostic, never the headline timing sample. Requires an idle Linux GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
encoder=${1:?eager, graph, exact or fused}
decoder=${2:?full or graph-layer}
frontend=${3:-processor}
case $encoder in eager|graph|exact|fused) ;; *) exit 2;; esac
case $decoder in full|graph-layer) ;; *) exit 2;; esac
case $frontend in processor|cached|cuda) ;; *) exit 2;; esac
stem="$VOX_RUN/live-$encoder-$decoder-$frontend"
if compgen -G "$stem.*" >/dev/null; then echo 'Use a new output folder' >&2; exit 2; fi
args=(--burst 200)
if [[ -n ${VOX_LIVE_FILE:-} ]];then args=("$VOX_LIVE_FILE");fi
timeout -k 20 420 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
  python -u -m bench.live_replay "${args[@]}" --profile trace --audio "$encoder" --decoder "$decoder" \
  --frontend "$frontend" --out "$stem.json"
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
python -B -m bench.live_profile "$stem.sqlite" --replay "$stem.json" --out "$stem.profile.json"
