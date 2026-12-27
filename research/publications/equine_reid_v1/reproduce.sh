#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
OUT="${1:-$ROOT/reproduced}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
sha256sum -c SHA256SUMS > "$OUT/integrity.log"
python scripts/analyze_v6.py "$ROOT/data" "$OUT"
(cd "$ROOT/data" && python ../scripts/recompute_bootstrap.py "$OUT")
python scripts/check_mega.py "$ROOT/data" "$OUT"
python scripts/seed_summary.py "$ROOT/data" "$OUT"
python scripts/verify_results.py "$ROOT/reference" "$OUT"
