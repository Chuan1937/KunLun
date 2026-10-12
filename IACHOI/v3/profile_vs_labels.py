"""How predictive are the bidirectional lag profiles of the true labels?

Computes the same profile statistics used by v3.scan for a stratified sample
of *training* labels and reports argmax/±1 match rates and segment separation.
This calibrates how much trust the test-period prior probe deserves.
Only training labels are used; test labels do not exist.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import read_dataset
from v3.data import SignalStore, Window, INDICATORS, lag_profile_over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./runs_v3_agent/reports/profile_vs_labels.csv")
    ap.add_argument("--per-month", type=int, default=250)
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["month"] = labels.PROD_DATE.dt.to_period("M").astype(str)
    sample = labels.groupby("month", group_keys=False).apply(
        lambda d: d.sample(min(args.per_month, len(d)), random_state=11))
    store = SignalStore({"inj": ds["inj"], "prod": ds["prod"]})
    norm = store.normalizer(labels.PROD_DATE.max())

    rows = []
    for r in sample.itertuples(index=False):
        ind = INDICATORS.index(str(r.PROD_INDICATOR))
        origin = pd.Timestamp(r.PROD_DATE) - pd.Timedelta(days=1)
        snap = Window(origin=origin, horizon_days=92, lookahead=45,
                      allow_future_raw=True)
        seq = store.window(r.WELL_GROUP_NAME, r.PROD_DATE, snap, norm)
        sym = lag_profile_over(seq, ind, 50, 140)
        past = lag_profile_over(seq, ind, 64, 95)
        fwd = lag_profile_over(seq, ind, 96, 140)
        y = int(r.OPTIMAL_LAG_DAYS)
        rows.append(dict(
            month=r.month, y=y, indicator=r.PROD_INDICATOR,
            sym_argmax=int(np.argmax(sym)), past_argmax=int(np.argmax(past)),
            fwd_argmax=int(np.argmax(fwd)),
            sym_max=float(np.abs(sym).max()),
            sym_short_mass=float(sym[:4].mean() - sym[4:].mean()),
            past_short_mass=float(past[:4].mean() - past[4:].mean()),
            fwd_short_mass=float(fwd[:4].mean() - fwd[4:].mean())))
    df = pd.DataFrame(rows)
    valid = df[df.sym_max > 0].copy()

    def auc(score, label):
        from scipy.stats import rankdata
        r = rankdata(np.asarray(score, float))
        lab = np.asarray(label, bool)
        n_pos, n_neg = int(lab.sum()), int((~lab).sum())
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        return float((r[lab].sum() - n_pos * (n_pos + 1) / 2)
                     / (n_pos * n_neg))

    summary = dict(
        rows=int(len(df)), valid=int(len(valid)),
        sym_match=float((valid.sym_argmax == valid.y).mean()),
        sym_match_pm1=float((valid.sym_argmax - valid.y).abs().le(1).mean()),
        past_match=float((valid.past_argmax == valid.y).mean()),
        past_match_pm1=float((valid.past_argmax - valid.y).abs().le(1).mean()),
        fwd_match=float((valid.fwd_argmax == valid.y).mean()),
        fwd_match_pm1=float((valid.fwd_argmax - valid.y).abs().le(1).mean()),
        sym_segment_auc=auc(valid.sym_short_mass, valid.y <= 3),
        past_segment_auc=auc(valid.past_short_mass, valid.y <= 3),
        fwd_segment_auc=auc(valid.fwd_short_mass, valid.y <= 3),
        short_mass_by_segment={
            "short": float(valid[valid.y <= 3].sym_short_mass.mean()),
            "long": float(valid[valid.y > 3].sym_short_mass.mean())},
        sym_argmax_short_fraction=float((valid.sym_argmax <= 3).mean()),
    )
    print(json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    Path(str(out).replace(".csv", ".json")).write_text(
        json.dumps(summary, indent=2), encoding="utf8")
    print("saved", out)


if __name__ == "__main__":
    main()
