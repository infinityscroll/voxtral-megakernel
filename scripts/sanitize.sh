#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
for tool in memcheck synccheck; do
 timeout -k 10 240 compute-sanitizer --tool "$tool" --error-exitcode 99 --kernel-name kns=vox_step python -m bench.sanitize 2>&1 |tee "$VOX_RUN/production-$tool.log"
 grep -q 'ERROR SUMMARY: 0 errors' "$VOX_RUN/production-$tool.log"
done
