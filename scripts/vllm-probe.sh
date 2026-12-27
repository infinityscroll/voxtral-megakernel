#!/usr/bin/env bash
# One fresh native server on loopback. No shared or preexisting service.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${VOX_RUN:?absolute fresh run directory}
[[ $D == /* && ! -e $D ]] || exit 2
mode=${1:?FULL_AND_PIECEWISE, FULL_DECODE_ONLY, or PIECEWISE}
kind=${2:-warm}
case $kind in trace|warm) ;; *) exit 2;; esac
mkdir -p "$D"
command -v curl >/dev/null
export VOX_ROLE=${VOX_ROLE:?choose development or release}
python3 -BS - "$VOX_CORPUS" "$D" <<'PY'
from pathlib import Path
import sys
from bench.live_speakers import inputs, SMOKE
folder, (clip,) = inputs(Path(sys.argv[1]), SMOKE, Path(sys.argv[2]))
# A registered filename is reserved for the complete recording, not a slice.
for key, ext in [('file','wav'),('reference','json')]:
    (folder/clip[key]).rename(folder/('slice.'+ext))
PY
port=${VOX_PORT:-8000}
base=http://127.0.0.1:$port
http(){ curl --noproxy '*' -fsS --max-time 60 "$@"; }
# Never direct profiling commands to somebody else's process.
python3 -BS - "$port" <<'PY'
import socket,sys
with socket.socket() as s:
    s.bind(('127.0.0.1',int(sys.argv[1])))
PY
cmd=(scripts/vllm-live.sh serve --graph-mode "$mode" --port "$port" --performance-mode interactivity)
prefix=()
if [[ $kind == trace ]];then
    prefix=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$D/worker")
    cmd+=(--trace --metrics)
fi
date -u +%FT%TZ > "$D/times.txt"
setsid "${prefix[@]}" bash -c 'echo $$ > "$VOX_RUN/api.pid"; exec "$@"' api "${cmd[@]}" >"$D/server.log" 2>&1 &
leader=$!
stop_own(){
    local api
    if [[ -s $D/api.pid ]];then
        read -r api <"$D/api.pid"
        # Nsight can create a separate process group for the target. Accept
        # only our own direct child or the child of our nsys-launcher.
        if [[ $api =~ ^[1-9][0-9]*$ ]]; then
            local parent
            parent=$(ps -p "$api" -o ppid= |tr -d ' ') || parent=''
            if [[ $api == "$leader" && $parent == "$$" ]] ||
               [[ $kind == trace && $parent =~ ^[1-9][0-9]*$ &&
                  $(ps -p "$parent" -o comm=) == nsys-launcher &&
                  $(ps -p "$parent" -o ppid= |tr -d ' ') == "$leader" ]]; then
                kill -TERM "$api" 2>/dev/null || :
            fi
        fi
    fi
    for ((i=0;i<60;i++));do
        if ! kill -0 "$leader" 2>/dev/null;then break;fi
        sleep 1
    done
    kill -TERM -- "-$leader" 2>/dev/null || :
    wait "$leader" || :
}
trap stop_own EXIT
for ((i=0;i<200;i++));do
    if ! kill -0 "$leader" 2>/dev/null; then tail -12 "$D/server.log"; exit 3;fi
    if curl --noproxy '*' -sf --max-time 3 "$base/health";then break;fi
    sleep 3
done
http "$base/health"
date -u +%FT%TZ >> "$D/times.txt"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
echo "$used" >"$D/used_mib.txt"
(( used < 30720 )) || { echo 'development memory budget exceeded' >&2;exit 4; }
replay(){ timeout -k 15 150 scripts/vllm-live.sh replay --timeout 60 --round-eof "$@"; }
replay --audio "$VOX_DATA/audio/174-84280-0009.flac" --out "$D/smoke.json"
if [[ $kind == trace ]];then
    http -X POST "$base/start_profile"
    replay --audio "$D/slice.wav" --reference "$D/slice.json" --out "$D/trace.json"
    http -X POST "$base/stop_profile"
else
    replay --audio "$VOX_DATA/audio/174-84280-0009.flac" --out "$D/warm.json"
    replay --audio "$D/slice.wav" --reference "$D/slice.json" --out "$D/slice.json.wire"
fi
date -u +%FT%TZ >> "$D/times.txt"
stop_own
trap - EXIT
if [[ $kind == trace ]];then
    nsys export --type=sqlite --output="$D/worker.sqlite" "$D/worker.nsys-rep"
    python3 -BS -m bench.vllm_nodes "$D"
fi
