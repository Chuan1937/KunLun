#!/usr/bin/env bash
# Build the two competition submission archives.
#
#   result.zip          -> out/result.csv        (graded prediction file)
#   submission_code.zip -> README.md, predict.py, requirements.txt, config.yaml,
#                          src/, models/, examples/   (reproduction package)
#
# Usage: bash scripts/build_submission.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SUB_DIR="dist"
CODE_ZIP="$SUB_DIR/submission_code.zip"
RESULT_ZIP="$SUB_DIR/result.zip"

test -f out/result.csv || { echo "missing out/result.csv - run predict.py first" >&2; exit 1; }
test -f models/scaling_risk_model.joblib || { echo "missing trained model" >&2; exit 1; }

rm -rf "$SUB_DIR" && mkdir -p "$SUB_DIR"

# --- graded prediction file ------------------------------------------------
cp out/result.csv "$SUB_DIR/result.csv"
( cd "$SUB_DIR" && zip -q -X result.zip result.csv )
echo "built $RESULT_ZIP  ($(du -h "$RESULT_ZIP" | cut -f1))"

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

# the code package must reproduce the prediction with a single command
cat > "$STAGE/run.sh" <<'SH'
#!/usr/bin/env bash
# One-shot reproduction: python predict.py --data_dir ./data --output ./result.csv
set -euo pipefail
DATA_DIR="${1:-./data}"
OUTPUT="${2:-./result.csv}"
python predict.py --data_dir "$DATA_DIR" --output "$OUTPUT"
SH
chmod +x "$STAGE/run.sh" "$STAGE/predict.py" "$STAGE/train.py" "$STAGE/scripts/"*.sh

find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

( cd "$STAGE" && zip -q -X -r "$ROOT/$CODE_ZIP" . )
echo "built $CODE_ZIP  ($(du -h "$CODE_ZIP" | cut -f1))"

echo
echo "submission_code.zip contents:"
unzip -l "$CODE_ZIP" | sed -n '4,40p'
