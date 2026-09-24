#!/usr/bin/env bash
# Budget probe on the best (rich) input, deterministic, dev fold 2.
# Does longer training help the incumbent NN? (Stage 2 hinted budget > init.)
set -u
cd "$(dirname "$0")/.."
ROOT=experiments/NN_Generalization
mkdir -p "$ROOT/logs"
run () {  # tag seed epochs
  local name="$1" seed="$2" ep="$3"
  if [ -f "$ROOT/runs/$name/metrics.json" ]; then echo "skip $name"; return; fi
  echo "run $name (seed=$seed epochs=$ep)"
  python scripts/train_sw.py --task sw_only --aug off --feature-subset rich \
    --fold 2 --seed "$seed" --epochs "$ep" --deterministic \
    --exp "NN_Generalization/runs/$name" >"$ROOT/logs/$name.log" 2>&1
  echo "  rc=$? $name"
}
for s in 2026 42 123; do run "B_rich_off_f2_s${s}_e60" "$s" 60; done
for s in 2026 42; do run "B_rich_off_f2_s${s}_e120" "$s" 120; done
for s in 2026 42; do run "B_rich_off_f2_s${s}_e180" "$s" 180; done
echo "budget batch complete"
