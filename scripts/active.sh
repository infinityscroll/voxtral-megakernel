#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
c++ -std=c++17 -O2 -shared -fPIC -I"$root/include" cuda/activity.cpp -L"$root/lib64" -Wl,-rpath,"$root/lib64" -lcupti -o "$VOX_RUN/activity.so"
python -m bench.active --factor "${VOX_FACTOR:-1}" "$@"
