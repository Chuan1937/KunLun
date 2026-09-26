#!/usr/bin/env bash
# Reproducibility check required by the competition's re-run protocol.
#
# Runs predict.py twice into separate files and compares them byte for byte,
# then validates the shape and column contract of the result CSV.
set -euo pipefail

DATA_DIR="${1:-./data}"
MODEL="${2:-models/scaling_risk_model.joblib}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== run 1 =="
python predict.py --data_dir "$DATA_DIR" --model "$MODEL" --output "$TMP/run1.csv"
echo "== run 2 =="
python predict.py --data_dir "$DATA_DIR" --model "$MODEL" --output "$TMP/run2.csv"

echo "== byte-for-byte comparison =="
if cmp -s "$TMP/run1.csv" "$TMP/run2.csv"; then
  echo "PASS: the two runs are byte identical"
else
  echo "FAIL: the two runs differ"; diff "$TMP/run1.csv" "$TMP/run2.csv" | head -20; exit 1
fi

echo "== contract validation =="
python - "$TMP/run1.csv" <<'PY'
import sys
import pandas as pd

frame = pd.read_csv(sys.argv[1])
expected = ["序号", "切片ID", "故障判断"]
assert list(frame.columns) == expected, f"columns {list(frame.columns)} != {expected}"
assert len(frame) == 510, f"expected 510 rows, got {len(frame)}"
assert frame["切片ID"].is_unique, "slice ids must be unique"
assert set(frame["故障判断"].unique()) <= {0, 1}, "flag column must be 0/1"
assert frame["序号"].tolist() == list(range(1, len(frame) + 1)), "序号 must be 1..n"
flagged = int(frame["故障判断"].sum())
print(f"PASS: {len(frame)} rows, {flagged} flagged ({100 * flagged / len(frame):.1f}%)")
PY

echo "ALL CHECKS PASSED"
