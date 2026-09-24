#!/usr/bin/env bash
# Deterministic screen of the 'mid' input (86 ch, consistent derived+wz+context)
# with no aug / consistent missing / weak noise, on dev fold 2.
set -u
cd "$(dirname "$0")/.."
ROOT=experiments/NN_Generalization
mkdir -p "$ROOT/logs"
for seed in 2026 42 123; do
  for mode in off missing noise; do
    name="M_${mode}_f2_s${seed}"
    if [ -f "$ROOT/runs/$name/metrics.json" ]; then echo "skip $name"; continue; fi
    echo "run $name"
    python scripts/train_sw.py --task sw_only --aug "$mode" --feature-subset mid \
      --fold 2 --seed "$seed" --deterministic \
      --exp "NN_Generalization/runs/$name" >"$ROOT/logs/$name.log" 2>&1
    echo "  rc=$? $name"
  done
done
echo "mid batch complete"
