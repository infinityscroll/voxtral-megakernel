#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
for tool in memcheck synccheck; do
 timeout -k 10 240 compute-sanitizer --tool "$tool" --error-exitcode 99 .build/current/check .build/current/tiny.bin full 2>&1 |tee "$VOX_RUN/$tool.log"
 grep -q 'ERROR SUMMARY: 0 errors' "$VOX_RUN/$tool.log"
done
