"""Probe the test-period lag distribution from raw observations only.

For every official test row we compute the bidirectional lag profile from the
provided raw series (no labels exist for the test period) and report:
- distribution of profile argmax lags,
- mean short-lag mass of the profile,
- correlation strength.

This is a legitimate prior-shift probe: it uses only the supplied raw
observations, never hidden labels. It informs the decision threshold for the
final submission and is recorded in the report.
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
    ap.add_argument("--out", default="./runs_v3_agent/reports/test_prior_probe.csv")
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=True)
    labels = ds["labels"]
    origin = labels.PROD_DATE.max()
    t = ds["target_raw"].copy()
    t["PROD_DATE"] = pd.to_datetime(t.PROD_DATE).dt.normalize()
    store = SignalStore({"inj": ds["inj"], "prod": ds["prod"]})
    norm = store.normalizer(origin)

    rows = []
    for r in t.itertuples(index=False):
        ind = INDICATORS.index(str(r.PROD_INDICATOR))
        snap = Window(origin=origin, horizon_days=92, lookahead=45,
                      allow_future_raw=True)
        seq = store.window(r.WELL_GROUP_NAME, r.PROD_DATE, snap, norm)
        sym = lag_profile_over(seq, ind, 50, 140)
        past = lag_profile_over(seq, ind, 64, 95)
        fwd = lag_profile_over(seq, ind, 96, 140)
        rows.append(dict(
            WELL_GROUP_NAME=r.WELL_GROUP_NAME, PROD_DATE=str(r.PROD_DATE.date()),
            PROD_INDICATOR=r.PROD_INDICATOR,
            sym_argmax=int(np.argmax(sym)), sym_max=float(sym.max()),
            past_argmax=int(np.argmax(past)), fwd_argmax=int(np.argmax(fwd)),
            sym_short_mass=float(sym[:4].mean() - sym[4:].mean()),
            past_short_mass=float(past[:4].mean() - past[4:].mean()),
            fwd_short_mass=float(fwd[:4].mean() - fwd[4:].mean())))
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summary = dict(
        rows=int(len(df)),
        sym_argmax_short_fraction=float((df.sym_argmax <= 3).mean()),
        past_argmax_short_fraction=float((df.past_argmax <= 3).mean()),
        fwd_argmax_short_fraction=float((df.fwd_argmax <= 3).mean()),
        sym_short_mass_mean=float(df.sym_short_mass.mean()),
        past_short_mass_mean=float(df.past_short_mass.mean()),
        fwd_short_mass_mean=float(df.fwd_short_mass.mean()),
        sym_argmax_hist={str(k): int(v) for k, v in
                         df.sym_argmax.value_counts().sort_index().items()},
        per_indicator_short={
            str(k): float(v) for k, v in
            (df.assign(short=df.sym_argmax <= 3)
               .groupby("PROD_INDICATOR").short.mean()).items()},
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    Path(str(out).replace(".csv", ".json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print("saved", out)


if __name__ == "__main__":
    main()
