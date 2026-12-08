#!/usr/bin/env bash
# Build the loam C backend shared library.
# Exits non-zero (with a clear message) when no C compiler is available so
# the Python side can fall back to the pure-Python backend.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

CC_BIN="${CC:-gcc}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
    if command -v cc >/dev/null 2>&1; then
        CC_BIN=cc
    else
        echo "loam C backend: no C compiler (gcc/cc) found; Python backend remains available." >&2
        exit 127
    fi
fi

make CC="$CC_BIN" all
echo "loam C backend built: $DIR/libloam_cbackend.so"
