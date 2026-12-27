#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
metrics=dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active
for reason in barrier membar long_scoreboard short_scoreboard;do metrics+=,smsp__warp_issue_stalled_${reason}_per_warp_active.pct; done
for op in ld st; do metrics+=,l1tex__t_sectors_pipe_lsu_mem_local_op_${op}.sum; done
mkdir -p "$VOX_RUN/profile"
timeout -k 15 360 ncu --clock-control none --profile-from-start off --launch-count 1 --kernel-name-base demangled \
 --kernel-name 'regex:vox_step' --metrics "$metrics" --export "$VOX_RUN/profile/step" \
 python -m bench.demo --trace --mode full --factor "${VOX_FACTOR:-1}" --steps 1 --profile
ncu --import "$VOX_RUN/profile/step.ncu-rep" --page raw --csv --print-units base > "$VOX_RUN/profile/counters.csv"
