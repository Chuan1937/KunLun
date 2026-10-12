#!/bin/bash
# Build and verify the experimental MantisV2 rank-blend package (8GB GPU).
#   runs_v3_nested/final_mvrank : GBDT(a0.3_r2, byte-identical to final_r4)
#       + MantisV2 frozen-feature head, rank-space 50/50 blend, rank threshold
#       selected on the nested inner windows. Experimental; design row:
#       F2 66.00 / F3 60.01 vs baseline 64.14 / 59.56 (post-hoc evidence).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PYM=.venv-mantis/bin/python
WORK=runs_v3_nested/final_mvrank
MODEL=runs_v3_nested/models/MantisV2
NESTED=runs_v3_nested/full

echo "=== Stage 0: copy the verified GBDT stage (byte-identical to final_r4) ==="
mkdir -p "$WORK/models"
cp runs_v3_nested/final_r4/models/*.ubj "$WORK/models/"
cp runs_v3_nested/final_r4/model_meta.json "$WORK/model_meta.json"

echo "=== Stage 1: MantisV2 frozen projections (GPU, ~3 min) ==="
$PYM -m v3.tm_final extract --source mantis --data-dir ./data \
  --work-dir "$WORK" --model-dir "$MODEL"

echo "=== Stage 2: Mantis head (v2 tabular + projection, self-train a0.3/r2) ==="
$PY -m v3.tm_final head --data-dir ./data --work-dir "$WORK"

echo "=== Stage 3: augment model_meta.json (tm_blend + rank decision) ==="
$PY -m v3.tm_final augment --work-dir "$WORK" \
  --evidence runs_v3_nested/mantis/mantis_eval.json \
  --evidence-candidate "rank(gbdt-a0.3_r2_p0.4,mv2-v2-st)@0.5"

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
