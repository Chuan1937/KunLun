#!/bin/bash
# Build and verify the two final submission packages (sequentially, 8GB GPU).
#   runs_v3_nested/final_r4      : R4-family baseline (alpha=0.3, rounds=2, no fusion)
#   runs_v3_nested/final_fusion  : protocol-selected (state fusion w=0.5, floor 0.03)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
NESTED=runs_v3_nested/full

echo "=== Package A: R4-family baseline (no fusion) ==="
$PY -m v3.scan_final train --data-dir ./data --work-dir runs_v3_nested/final_r4 \
  --decision-json $NESTED/decisions/r4_no_fusion.json \
  --seeds 42 52 62 --trees 400 --depth 5 --max-bin 128 --threads 8 \
  --device cuda --with-v2-features --selftrain-alpha 0.3 --selftrain-rounds 2
$PY -m v3.scan_final predict --data-dir ./data --work-dir runs_v3_nested/final_r4
$PY -m v3.scan_final pack --work-dir runs_v3_nested/final_r4 \
  --nested-results $NESTED/nested_results.json
$PY -m v3.verify_submission --submission-dir runs_v3_nested/final_r4/submission \
  --data-dir ./data
$PY -m v3.verify_submission --submission-dir runs_v3_nested/final_r4/submission \
  --data-dir ./data --force-cpu \
  --out runs_v3_nested/final_r4/submission/verification_cpu.json
$PY -m v3.scan_final pack --work-dir runs_v3_nested/final_r4 \
  --nested-results $NESTED/nested_results.json
$PY -m v3.verify_submission --submission-dir runs_v3_nested/final_r4/submission \
  --data-dir ./data

echo "=== Package B: protocol-selected with state fusion ==="
$PY -m v3.submit_from_nested --nested-work $NESTED \
  --work-dir runs_v3_nested/final_fusion --data-dir ./data
$PY -m v3.scan_final pack --work-dir runs_v3_nested/final_fusion \
  --nested-results $NESTED/nested_results.json
$PY -m v3.verify_submission \
  --submission-dir runs_v3_nested/final_fusion/submission \
  --data-dir ./data

echo "=== DONE ==="
