#!/usr/bin/env bash
# Measure the run-to-run / seed noise band of the incumbent NN config on the dev
# fold. 3 exact repeats of seed 2026 (run noise) + 3 other seeds (seed noise).
set -u
cd "$(dirname "$0")/.."
ROOT=experiments/NN_Generalization
mkdir -p "$ROOT/logs"
run () {  # $1=tag $2=seed
  local name="$1"; local seed="$2"
  local log="$ROOT/logs/$name.log"
  echo "run $name seed=$seed -> $log"
  python scripts/train_sw.py --task sw_only --aug off --feature-subset rich \
    --fold 2 --seed "$seed" --exp "NN_Generalization/runs/$name" >"$log" 2>&1
  echo "  done $name rc=$?"
}
run N1rep_f2_s2026_r1 2026
run N1rep_f2_s2026_r2 2026
run N1rep_f2_s2026_r3 2026
run N1rep_f2_s2024 2024
run N1rep_f2_s123 123
run N1rep_f2_s42 42
echo "noise-floor runs complete"
