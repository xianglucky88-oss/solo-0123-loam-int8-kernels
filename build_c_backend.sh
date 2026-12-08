#!/usr/bin/env bash
# Convenience entry point: build the optional C backend for the loam library.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$DIR/loam_int8_kernels/c_backend/build.sh" "$@"
