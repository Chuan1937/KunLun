#!/bin/bash
# Build and verify the experimental Time-MoE rank-blend package (8GB GPU).
#   runs_v3_nested/final_tmrank : GBDT(a0.3_r2, byte-identical to final_r4)
#       + Time-MoE frozen-feature head, rank-space 50/50 blend, rank threshold
#       selected on the nested inner windows (F1,F2 before F3). Experimental:
#       the design row improved both walk-forward windows vs the current
#       primary package but the design choice used post-hoc outer-window
#       evidence; see V3_REPORT.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WORK=runs_v3_nested/final_tmrank
MODEL=runs_v3_nested/models/TimeMoE-50M
NESTED=runs_v3_nested/full

echo "=== Stage 0: copy the verified GBDT stage (byte-identical to final_r4) ==="
mkdir -p "$WORK/models"
cp runs_v3_nested/final_r4/models/*.ubj "$WORK/models/"
cp runs_v3_nested/final_r4/model_meta.json "$WORK/model_meta.json"

echo "=== Stage 1: Time-MoE frozen projections (GPU, ~35 min) ==="
$PY -m v3.tm_final extract --data-dir ./data --work-dir "$WORK" \
  --model-dir "$MODEL"

echo "=== Stage 2: Time-MoE head (v2 tabular + projection, self-train a0.3/r2) ==="
$PY -m v3.tm_final head --data-dir ./data --work-dir "$WORK"

echo "=== Stage 3: augment model_meta.json (tm_blend + rank decision) ==="
$PY -m v3.tm_final augment --work-dir "$WORK"

echo "=== Stage 4: predict, pack, verify (default + CPU fallback) ==="
$PY -m v3.scan_final predict --data-dir ./data --work-dir "$WORK"
$PY -m v3.scan_final pack --work-dir "$WORK" \
  --nested-results "$NESTED/nested_results.json"
$PY -m v3.verify_submission --submission-dir "$WORK/submission" \
  --data-dir ./data
$PY -m v3.verify_submission --submission-dir "$WORK/submission" \
  --data-dir ./data --force-cpu \
  --out "$WORK/submission/verification_cpu.json"
$PY -m v3.scan_final pack --work-dir "$WORK" \
  --nested-results "$NESTED/nested_results.json"
$PY -m v3.verify_submission --submission-dir "$WORK/submission" \
  --data-dir ./data

echo "=== DONE ==="
