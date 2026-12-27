#!/usr/bin/env bash
# No inherited PYTHONPATH or checkout-dependent working directory.
set -euo pipefail
exec python3 -IB "$(dirname "$0")/../bench/replica.py" "$@"
