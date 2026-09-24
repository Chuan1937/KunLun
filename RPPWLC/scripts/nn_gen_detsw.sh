#!/usr/bin/env bash
# Deterministic SW component (rich, sw_only, aug off, 60 ep, seed 2026), all 5
# folds, then dump OOF + test predictions in raw SW units.
set -u
cd "$(dirname "$0")/.."
D=experiments/NN_Generalization/detsw_s2026
mkdir -p "$D" experiments/NN_Generalization/logs
# reuse the already-trained deterministic fold-2 checkpoint
if [ ! -f "$D/fold2_best.pt" ] && [ -f experiments/NN_Generalization/runs/B_rich_off_f2_s2026_e60/fold2_best.pt ]; then
  cp experiments/NN_Generalization/runs/B_rich_off_f2_s2026_e60/fold2_best.pt "$D/fold2_best.pt"
  echo "reused fold2 ckpt"
fi
for f in 0 1 3 4; do
  if [ -f "$D/fold${f}_best.pt" ]; then echo "skip fold$f"; continue; fi
  echo "train fold$f"
  python scripts/train_sw.py --task sw_only --aug off --feature-subset rich \
    --fold "$f" --seed 2026 --epochs 60 --deterministic \
    --exp NN_Generalization/detsw_s2026 \
    >"experiments/NN_Generalization/logs/detsw_s2026_f${f}.log" 2>&1
  echo "  rc=$? fold$f"
done
echo "dump OOF + test"
python scripts/sw_dump.py --exp NN_Generalization/detsw_s2026 \
  --out experiments/NN_Generalization/detsw_s2026 \
  >experiments/NN_Generalization/logs/detsw_s2026_dump.log 2>&1
echo "  rc=$? dump"
echo "detsw complete"
