#!/usr/bin/env bash
# Build the competition submission archives.
#
#   dist/result.zip           -> out/result.csv           (graded prediction file)
#   dist/submission_code.zip  -> README.md, predict.py, requirements.txt, config.yaml,
#                                src/, models/, examples/ (reproduction package)
#
# Optional: pass one or more flag fractions to also emit operating-point variants
#   bash scripts/build_submission.sh 0.06 0.13 0.30
# Each variant is a separate result_<q>.zip so several can be submitted on
# different days to map the score/flag-fraction curve on the public board.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DATA_DIR="${DATA_DIR:-data/data}"
SUB_DIR="dist"
CODE_ZIP="$SUB_DIR/submission_code.zip"
RESULT_ZIP="$SUB_DIR/result.zip"

test -f out/result.csv || { echo "missing out/result.csv - run predict.py first" >&2; exit 1; }
test -f models/scaling_risk_model.joblib || { echo "missing trained model" >&2; exit 1; }

rm -rf "$SUB_DIR" && mkdir -p "$SUB_DIR"

# --- graded prediction file (+ operating-point variants) -------------------
for q in "$@"; do
  if [ "$q" != "main" ]; then
    python predict.py --data_dir "$DATA_DIR" --output "out/result_q$q.csv" \
                      --flag_fraction "$q" --scores_out "out/scores_q$q.csv" >/dev/null
  fi
done

cp out/result.csv "$SUB_DIR/result.csv"
( cd "$SUB_DIR" && zip -q -X result.zip result.csv )
echo "built $RESULT_ZIP  ($(du -h "$RESULT_ZIP" | cut -f1))"

for q in "$@"; do
  [ "$q" = "main" ] && continue
  cp "out/result_q$q.csv" "$SUB_DIR/result_q$q.csv"
  ( cd "$SUB_DIR" && zip -q -X "result_q$q.zip" "result_q$q.csv" )
  echo "built $SUB_DIR/result_q$q.zip ($(du -h "$SUB_DIR/result_q$q.zip" | cut -f1))"
done

# --- reproduction code package --------------------------------------------
STAGE="$SUB_DIR/stage"
mkdir -p "$STAGE/src" "$STAGE/models" "$STAGE/examples" "$STAGE/scripts"

cp README.md requirements.txt config.yaml predict.py train.py "$STAGE/"
cp -r src/awrpsi "$STAGE/src/awrpsi"
cp models/scaling_risk_model.joblib models/training_report.json "$STAGE/models/"
cp examples/result_example.json "$STAGE/examples/"
cp scripts/verify_reproducibility.sh "$STAGE/scripts/"
cp scripts/build_dataset.py scripts/run_experiments.py scripts/compare_detectors.py \
   scripts/lead_time_study.py "$STAGE/scripts/"

cat > "$STAGE/run.sh" <<'RUNSH'
#!/usr/bin/env bash
# One-shot reproduction: python predict.py --data_dir ./data --output ./result.csv
set -euo pipefail
DATA_DIR="${1:-./data}"
OUTPUT="${2:-./result.csv}"
python predict.py --data_dir "$DATA_DIR" --output "$OUTPUT"
RUNSH
chmod +x "$STAGE/run.sh" "$STAGE/predict.py" "$STAGE/train.py" "$STAGE/scripts/"*.sh
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

( cd "$STAGE" && zip -q -X -r "$ROOT/$CODE_ZIP" . )
echo "built $CODE_ZIP  ($(du -h "$CODE_ZIP" | cut -f1))"
