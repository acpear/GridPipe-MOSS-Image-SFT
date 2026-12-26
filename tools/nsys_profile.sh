#!/usr/bin/env bash
# Profile a command with the Nsight file-utility shim.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$ROOT/tools/nsys_shims:$PATH"
exec nsys profile "$@"
