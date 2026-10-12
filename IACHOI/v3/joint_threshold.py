"""Joint threshold/long selection across several calibration windows.

Motivation (V3 R2): a threshold selected on a single calibration window does
not transfer reliably across label-base-rate shifts (0.30 vs 0.50 chosen on
two windows). Selecting the (threshold, long constant) that maximizes the
*mean* official score over multiple disjoint, sequential calibration windows
is more stable and uses no audit data.

python -m v3.joint_threshold --cal-npz A/scan_preds_calibration.npz \
    B/scan_preds_calibration.npz --out runs/joint_decision.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from scoring import official_score, threshold_decision


def load_cal(path, max_rows=4000, seed=0):
    z = np.load(path, allow_pickle=True)
    y = np.asarray(z["y"], int)
    p = np.asarray(z["p_short"], float)
    s = np.asarray(z["pred_short"], float)
    if len(y) > max_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(y), size=max_rows, replace=False))
        y, p, s = y[idx], p[idx], s[idx]
    return y, p, s


def joint_select(sources, thr_grid=None, long_grid=None):
    if thr_grid is None:
        thr_grid = np.arange(0.15, 0.71, 0.025)
    if long_grid is None:
        long_grid = list(range(4, 46, 2))
    best = None
    for thr in thr_grid:
        for lv in long_grid:
            scores = []
            for y, p, s in sources:
                act = threshold_decision(p, s, float(thr), int(lv))
                scores.append(official_score(y, act)["score"])
            mean = float(np.mean(scores))
            worst = float(np.min(scores))
            key = (mean, worst)
            if best is None or key > best[0]:
                best = (key, float(thr), int(lv), scores)
    (mean, worst), thr, lv, scores = best
    return dict(threshold=thr, long_value=lv, calibration_score=mean,
                worst_window_score=worst,
                per_window_scores=[round(x, 4) for x in scores],
                protocol="joint_multi_window")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-npz", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=4000)
    args = ap.parse_args()
    sources = [load_cal(p, args.max_rows) for p in args.cal_npz]
    result = joint_select(sources)
    payload = {"scan3": result, "protocol": "joint_multi_window",
               "inputs": [str(p) for p in args.cal_npz]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                   encoding="utf8")
    print(json.dumps(result, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
