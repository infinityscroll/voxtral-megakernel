#!/usr/bin/env bash
# One idle Linux device already authorized by the operator. No provisioning.
set -euo pipefail
root=${VOX_STUDY:?set VOX_STUDY to a fresh absolute evidence directory}
[[ $root = /* ]] || exit 2
export VOX_ROLE=${VOX_ROLE:?choose development or release}
export VOX_DATA=${VOX_DATA:?set an absolute verified cache path}
[[ $VOX_DATA = /* && ($VOX_ROLE == development || $VOX_ROLE == release) ]] || exit 2
export VOX_LIVE=1 VOX_FACTOR=3 VOX_FILE_POLICY=3 VOX_PHASES=0 VOX_RUN="$root/qualification"
source "$(dirname "$0")/env.sh"
cmd=${1:-help};shift || :
proof=(--proof "$root/qualification" --audio-proof "$root/graph")
speakers=(--doctor "$root/qualification/doctor.json" "${proof[@]}" --exact-proof "$root/exact" --fused-proof "$root/fused" --calibration "$root/${VOX_CALIBRATION:-cells}")
case $cmd in
    qualify)
        scripts/qualify.sh
        scripts/doctor.sh --role "$VOX_ROLE" > "$VOX_RUN/doctor.json"
        python -B -m bench.paired_layers --proof "$VOX_RUN" --out "$VOX_RUN/paired.json" ;;
    graph|exact|fused)
        scripts/doctor.sh --role "$VOX_ROLE" --build-only >/dev/null
        export VOX_RUN=$root/$cmd
        mkdir "$VOX_RUN"
        if [[ $cmd == fused ]]; then
            scripts/audio-ops.sh build
            mkdir "$VOX_RUN/pilot"
            VOX_RUN="$VOX_RUN/pilot" scripts/audio-ops.sh check --trials 32
            scripts/audio-ops.sh check --trials 4096
            scripts/audio-ops.sh sanitize
        fi
        python -B -u -m bench.check_audio_graph --variant "$cmd"
        stem=$VOX_RUN/audio-graph-profiled
        nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
            --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
            python -B -u -m bench.check_audio_graph --variant "$cmd" --trace
        nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
        python -B -m bench.check_audio_graph --variant "$cmd" --audit ;;
    cells|resident)
        args=("${proof[@]}")
        if [[ $cmd == resident ]]; then
            args+=(--cells "$root/cells" --exact-proof "$root/exact" --fused-proof "$root/fused")
            mod=bench.resident
        else
            mod=bench.live_matrix
        fi
        for blocks in 1 12; do
            dest=$root/$cmd
            if [[ $blocks == 1 ]];then dest+=-pilot;fi
            python -B -u -m "$mod" "${args[@]}" --out "$dest" --blocks "$blocks" "$@"
            python -B -m "$mod" --check --out "$dest"
        done ;;
    isolation) python -B -u -m bench.live_isolation --out "$root/isolation.json" "$@" ;;
    lock) python -B -m bench.live_speakers lock "${speakers[@]}" --out "$root/lock.json" "$@" ;;
    soak)
        args=("${speakers[@]}" --lock "$root/lock.json" --corpus "${VOX_CORPUS:?set to prepared public corpus}")
        target=${VOX_SOAK:-$root/soak}
        for i in 0 1 2 3;do
            python -B -u -m bench.live_soak "${args[@]}" --slot "$i" --out "$target/$i" "$@"
        done
        python -B -m bench.live_soak "${args[@]}" --audit --out "$target" "$@" |tee "$target/audit.jsonl" ;;
    smoke|run|check)
        python -B -u -m bench.live_speakers "$cmd" "${speakers[@]}" --lock "$root/lock.json" \
            --corpus "${VOX_CORPUS:?set to prepared public corpus}" "$@" ;;
    *) echo 'usage: scripts/live-study.sh qualify|graph|cells|exact|fused|resident|isolation|lock|smoke|soak|run|check' >&2;exit 2 ;;
esac
