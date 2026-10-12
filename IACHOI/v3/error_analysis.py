"""Error-structure analysis for saved scan/transformer predictions.

Usage:
  python -m v3.error_analysis --npz runs/scanv2_causal/scan_preds_audit.npz \
      --cal runs/scanv2_causal/scan_preds_calibration.npz --out report.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import official_score, threshold_decision


def load(path):
    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    if "pred_short" not in out and "short" in out:
        out["pred_short"] = out["short"]
    if "p_short" not in out:
        out["p_short"] = out["posterior"][:, :4].sum(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cal, aud = load(args.cal), load(args.npz)
    y_cal = cal["y"].astype(int)
    y = aud["y"].astype(int)
    p_cal = cal["p_short"]
    s_cal = cal["pred_short"]
    l_cal = cal.get("pred_long")
    dec = None
    from scoring import select_threshold_decision
    dec = select_threshold_decision(y_cal, p_cal, s_cal,
                                    pred_long=l_cal if l_cal is not None and
                                    len(l_cal) else None)
    p, s = aud["p_short"], aud["pred_short"]
    pred = threshold_decision(p, s, dec["threshold"], dec["long_value"])
    pred_seg = pred <= 3
    true_seg = y <= 3

    rows = []
    yp = pred_seg
    rows.append(dict(slice="all", n=len(y), acc=float((yp == true_seg).mean()),
                     false_short=int(((yp) & (~true_seg)).sum()),
                     false_long=int(((~yp) & (true_seg)).sum())))
    if "group" in aud:
        df = pd.DataFrame(dict(y=y, pred_seg=yp, group=aud["group"],
                               ind=aud["indicator"], date=aud["date"]))
        df["date"] = pd.to_datetime(df["date"])
        origin = df.date.min() - pd.Timedelta(days=1)
        df["h"] = (df.date - df.date.min()).dt.days // 14
        for h, grp in df.groupby("h"):
            rows.append(dict(slice=f"horizon_{h*14}_{h*14+13}", n=len(grp),
                             acc=float((grp.pred_seg == (grp.y <= 3)).mean()),
                             false_short=int((grp.pred_seg &
                                              ~(grp.y <= 3)).sum()),
                             false_long=int((~grp.pred_seg &
                                             (grp.y <= 3)).sum())))
        for ind, grp in df.groupby("ind"):
            rows.append(dict(slice=f"indicator_{ind}", n=len(grp),
                             acc=float((grp.pred_seg == (grp.y <= 3)).mean()),
                             false_short=int((grp.pred_seg &
                                              ~(grp.y <= 3)).sum()),
                             false_long=int((~grp.pred_seg &
                                             (grp.y <= 3)).sum())))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print("saved", args.out)


if __name__ == "__main__":
    main()
