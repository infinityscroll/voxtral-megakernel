#!/usr/bin/env bash
# Secondary, single-speaker, localhost-only measurement. Sequential processes,
# not a new production service. Use new directories; never reuse failed visits.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd -P)
app=${VOX_DEPLOY:-$here}
base=${VOX_WIRE_ROOT:?new absolute results directory}
client=${VOX_WIRE_CLIENT:?path to the isolated client python}
mode=${VOX_WIRE_GRAPH:-FULL_AND_PIECEWISE}
lock=${VOX_STUDY:?qualified resident study folder}/lock.json
worker=$here/bench/wire_pair.py
export VOX_DATA=${VOX_DATA:?absolute cache} VOX_CORPUS=${VOX_CORPUS:?verified corpus}
export VOX_ROLE=development VOX_FILE_POLICY=3 VOX_PHASES=0 VOX_FACTOR=3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
[[ $base = /* && $app = /* && $client = /* && $VOX_DATA = /* && -s $lock ]] || exit 2
cd "$app"
wire(){ PYTHONPATH="$app:${VOX_WIRE_DEPS:?isolated websockets target directory}" "$client" -BPu "$worker" "$@"; }
if [[ ${1:-} == audit ]];then wire audit --out "$base" --corpus "$VOX_CORPUS" --lock "$lock";exit;fi
read -ra order <<<"$(wire order)"
[[ ${#order[@]} == 8 ]] || exit 2
case ${1:-} in
 smoke) start=0;end=1;extra=(--short);port_base=17290;;
 run) start=0;end=7;extra=();port_base=17310;;
 *) echo 'usage: scripts/wire-pair.sh smoke|run|audit' >&2; exit 2;;
esac
mkdir "$base"
for ((i=start;i<=end;i++));do
 (
    arm=${order[$i]};port=$((port_base+i));export VOX_RUN="$base/$i";mkdir "$VOX_RUN"
    echo "$(date -u) $i $arm"
    record=$VOX_RUN/server.json
    date +%s%N >"$VOX_RUN/clock.txt"
    if [[ $arm == vllm ]];then
        setsid scripts/vllm-live.sh serve --port "$port" --graph-mode "$mode" --performance-mode interactivity \
            --server-record "$record" >"$VOX_RUN/server.log" 2>&1 &
    else
        [[ $arm == native ]] || exit 3
        # An ordinary client process; only the loopback framing is additional.
        setsid bash -c 'source scripts/env.sh; export PYTHONPATH="$PYTHONPATH:$VOX_WIRE_DEPS"; exec python -BuP "$1" serve --lock "$2" --record "$3" --port "$4"' \
            native "$worker" "$lock" "$record" "$port" >"$VOX_RUN/server.log" 2>&1 &
    fi
    pid=$!
    stop(){
        kill -TERM "$pid" 2>/dev/null || :
        for ((j=0;j<30;j++));do if ! kill -0 "$pid" 2>/dev/null;then break;fi;sleep 1;done
        kill -TERM -- "-$pid" 2>/dev/null||:
        wait "$pid" || :
        date +%s%N >>"$VOX_RUN/clock.txt"
    }
    trap stop EXIT
    for ((j=0;j<180;j++));do
        if ! kill -0 "$pid" 2>/dev/null; then tail -12 "$VOX_RUN/server.log";exit 4;fi
        if [[ -s $record ]];then
            if [[ $arm == native ]] || curl --noproxy '*' -sf --max-time 3 "http://127.0.0.1:$port/health";then break;fi
        fi
        sleep 2
    done
    (( j < 180 )) || exit 5
    date +%s%N >>"$VOX_RUN/clock.txt"
    wire client --record "$record" --arm "$arm" --visit "$i" --lock "$lock" --corpus "$VOX_CORPUS" \
        --clip "$VOX_DATA/audio/174-84280-0009.flac" --out "$VOX_RUN/wire" "${extra[@]}"
 )
done
if [[ $1 == run ]];then wire audit --out "$base" --corpus "$VOX_CORPUS" --lock "$lock" |tee "$base/report.json";fi
