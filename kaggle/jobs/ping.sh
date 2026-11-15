#!/usr/bin/env bash
# One-minute check that an automatically started run can clone, build and report back.
set -uo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
make -j"$(nproc)" > /dev/null || { echo "BUILD FAILED"; exit 1; }
{
    echo "# Ping $STAMP"
    echo
    echo "- cores: $(nproc), GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo none)"
    echo "- $(./bastion bench | tail -1)"
    echo "- inputs attached: $(ls /kaggle/input 2>/dev/null | tr '\n' ' ')"
    echo "- Lichess token available: $([ -n "${LICHESS_TOKEN:-}" ] && echo yes || echo no)"
} | tee "$OUT/summary.md"
