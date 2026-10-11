#!/bin/bash
# Build and verify the experimental joint rank-blend package (8GB GPU).
#   runs_v3_nested/final_jointrank : GBDT(a0.3_r2, byte-identical to
#       final_r4) + Time-MoE head + MantisV2 head, rank-space blend
#       0.5/0.25/0.25, rank threshold 0.40 (nested inner selection).
#   Design row: F2 65.91 / F3 60.00 - positive on both walk-forward windows
#   vs the production baseline (64.14 / 59.56); post-hoc design evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WORK=runs_v3_nested/final_jointrank
NESTED=runs_v3_nested/full

echo "=== Stage 0: copy the verified GBDT stage (byte-identical to final_r4) ==="
mkdir -p "$WORK/models"
cp runs_v3_nested/final_r4/models/*.ubj "$WORK/models/"
cp runs_v3_nested/final_r4/model_meta.json "$WORK/model_meta.json"

echo "=== Stage 1: frozen-FM artifacts (Time-MoE + MantisV2), renamed ==="
for seed in 42 52 62; do
  for tag in clf short long; do
    cp "runs_v3_nested/final_tmrank/models/tm_${tag}_${seed}.ubj" \
       "$WORK/models/tmh_${tag}_${seed}.ubj"
    cp "runs_v3_nested/final_mvrank/models/tm_${tag}_${seed}.ubj" \
       "$WORK/models/mvh_${tag}_${seed}.ubj"
  done
done
cp runs_v3_nested/final_tmrank/models/tm_projection_train.npz \
   "$WORK/models/tm_proj_train.npz"
cp runs_v3_nested/final_tmrank/models/tm_projection_test.npz \
   "$WORK/models/tm_proj_test.npz"
cp runs_v3_nested/final_mvrank/models/tm_projection_train.npz \
   "$WORK/models/mv_proj_train.npz"
cp runs_v3_nested/final_mvrank/models/tm_projection_test.npz \
   "$WORK/models/mv_proj_test.npz"

echo "=== Stage 1b: stamp projections (row keys + dataset fingerprints) ==="
$PY -m v3.projection_audit --work-dir "$WORK" --data-dir ./data

echo "=== Stage 2: assemble model_meta.json (components + evidence) ==="
$PY - <<'EOF'
import json
from pathlib import Path
work = Path("runs_v3_nested/final_jointrank")
meta = json.loads((work / "model_meta.json").read_text(encoding="utf8"))
ev = json.loads(Path("runs_v3_nested/joint2/joint2_eval.json").read_text(
    encoding="utf8"))
want = "rank(gbdt-a0.3_r2_p0.4,tm-v2-st,mv2-v2-st)@0.5/0.25/0.25"
evidence = {}
for r in ev["rows"]:
    if r["candidate"] == want:
        evidence[r["fold"]] = dict(
            candidate=want, score=r["score"],
            segment_accuracy=r["segment_accuracy"],
            threshold=r["threshold"], inner=r.get("inner", ""))
meta["gbdt_decision"] = meta.get("decision")
meta["tm_blend"] = dict(
    weight=0.5, threshold=0.40, long_value=4, seeds=[42, 52, 62],
    components=[
        dict(name="timemoe", weight=0.25,
             projection_file="models/tm_proj_test.npz",
             booster_prefix="tmh"),
        dict(name="mantisv2", weight=0.25,
             projection_file="models/mv_proj_test.npz",
             booster_prefix="mvh"),
    ],
    protocol=("rank-space blend of GBDT p_short and two frozen-FM heads "
              "(Time-MoE-50M and MantisV2); component weights fixed by "
              "design 0.5/0.25/0.25; rank threshold 0.40 selected on the "
              "nested inner windows (F1,F2); test-window FM projections are "
              "precomputed build artifacts (deterministic from data/, "
              "hashed) because CPU-only hosts cannot run the FMs"),
    nested_evidence=evidence)
meta["decision"] = dict(threshold=0.40, long_value=4, use_long_head=False)
(work / "model_meta.json").write_text(
    json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf8")
print("[jointrank] meta assembled; evidence:",
      {k: round(v["score"], 2) for k, v in evidence.items()})
EOF

echo "=== Stage 3: predict, pack, verify (default + CPU fallback) ==="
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
