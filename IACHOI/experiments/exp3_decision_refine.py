"""E3: decision refinement on saved heads (threshold + values + causal smoothing).

Inputs: experiments/cache/{tag}_{window}_heads.npz produced by exp1_decision.py
Outputs: ranked strategy table for each window; selection uses calibration only.

Key ideas under test:
- constant vs predicted short values (short MAE is a 30-point term);
- constant long values (long MAE is only a 10-point term, 2x weight);
- causal temporal smoothing of p_short and of the chosen values per (group,
  indicator) to exploit label persistence without seeing future labels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from scoring import official_score  # noqa: E402


def smooth_by_series(values, groups, inds, dates, window):
    """Causal rolling mean over the last `window` rows per (group, indicator)."""
    df = pd.DataFrame({"v": values, "g": groups, "i": inds, "d": dates})
    df = df.sort_values(["g", "i", "d"])
    s = df.groupby(["g", "i"]).v.rolling(window, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    out = np.empty(len(df))
    out[df.index] = s.values  # df index after sort
    # df.index is a permutation of original; assign back
    res = pd.Series(out, index=df.index)
    return res.sort_index().values


def make_pred(y, p, s4, s, l, *, thr=0.5, short_val="reg", short_const=1,
              long_val="reg", long_const=6, smooth_p=1, smooth_v=1,
              groups=None, inds=None, dates=None):
    if smooth_p > 1:
        p = smooth_by_series(p, groups, inds, dates, smooth_p)
    if short_val == "reg":
        sv = np.rint(s).clip(0, 3)
    elif short_val == "mode":
        sv = np.argmax(s4, axis=1)
    elif short_val == "const":
        sv = np.full(len(p), short_const)
    elif short_val == "exp":  # rounded conditional expectation from c4
        sv = np.rint((s4 * np.arange(4)[None, :]).sum(1)).clip(0, 3)
    else:
        raise ValueError(short_val)
    if long_val == "reg":
        lv = np.rint(l).clip(4, 45)
    elif long_val == "const":
        lv = np.full(len(p), long_const)
    else:
        raise ValueError(long_val)
    pred = np.where(p >= thr, sv, lv).astype(int)
    if smooth_v > 1:
        # smooth the final value per series (causal)
        pred = np.rint(smooth_by_series(pred.astype(float), groups, inds, dates,
                                        smooth_v)).clip(0, 45).astype(int)
        pred = np.where(pred <= 3, np.clip(pred, 0, 3), np.clip(pred, 4, 45))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e1full")
    ap.add_argument("--grid", action="store_true", default=True)
    args = ap.parse_args()

    data = {}
    for w in ("calibration", "audit"):
        path = lib.CACHE_DIR / f"{args.tag}_{w}_heads.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        data[w] = np.load(path, allow_pickle=True)
    rows = []
    for w, d in data.items():
        y, p, s4, s, l = d["y"], d["p"], d["s4"], d["s"], d["l"]
        groups, inds, dates = d["groups"], d["inds"], d["dates"]
        combos = []
        for thr in (0.35, 0.4, 0.45, 0.5, 0.55):
            for short_val in ("reg", "mode", "exp", "const"):
                for long_val in ("reg", "const"):
                    for sp in (1, 3, 5, 7):
                        for sv in (1, 3, 5):
                            if short_val != "const" and sv != 1:
                                continue  # smoothing of predicted values tested separately
                            combos.append(dict(thr=thr, short_val=short_val, long_val=long_val,
                                               smooth_p=sp, smooth_v=sv, short_const=1,
                                               long_const=6))
        seen = set()
        for c in combos:
            key = tuple(sorted(c.items()))
            if key in seen:
                continue
            seen.add(key)
            pred = make_pred(y, p, s4, s, l, groups=groups, inds=inds, dates=dates, **c)
            m = official_score(y, pred)
            rows.append(dict(window=w, n=len(y),
                             **{k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
                                for k, v in c.items()},
                             score=round(m["score"], 3), acc=round(m["segment_accuracy"], 4),
                             shMAE=round(m["short_mae"], 3), loMAE=round(m["long_mae"], 3),
                             shortPts=round(m["short_points"], 2), longPts=round(m["long_points"], 2)))
    df = pd.DataFrame(rows)
    df.to_csv(lib.CACHE_DIR / f"exp3_{args.tag}.csv", index=False)
    # rank by calibration score, show top and their audit performance
    cal = df[df.window == "calibration"].sort_values("score", ascending=False).head(12)
    print("== top by calibration ==")
    print(cal.to_string(index=False))
    print("\n== same configs on audit ==")
    pick = df[df.window == "audit"].merge(
        cal[["thr", "short_val", "long_val", "smooth_p", "smooth_v", "short_const", "long_const"]],
        on=["thr", "short_val", "long_val", "smooth_p", "smooth_v", "short_const", "long_const"])
    print(pick.sort_values("score", ascending=False).to_string(index=False))
    print("\n== best per window ==")
    for w in ("calibration", "audit"):
        best = df[df.window == w].sort_values("score", ascending=False).head(5)
        print(f"-- {w}")
        print(best.to_string(index=False))


if __name__ == "__main__":
    main()
