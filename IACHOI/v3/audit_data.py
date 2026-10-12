"""P0 data audit: leakage, distribution drift, mask semantics, key integrity.

Usage:
  python -m v3.audit_data --data-dir ./data --out ./runs_v3_agent/data_audit.json
Reads official CSVs only; writes a JSON fingerprint (no raw rows).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import read_dataset


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_shift_table(labels):
    rows = []
    df = labels.copy()
    df["month"] = df.PROD_DATE.dt.to_period("M").astype(str)
    for month, grp in df.groupby("month"):
        y = grp.OPTIMAL_LAG_DAYS.to_numpy()
        rows.append(dict(month=month, n=int(len(grp)),
                         short_fraction=float(np.mean(y <= 3)),
                         mean_lag=float(np.mean(y)), median_lag=float(np.median(y)),
                         p44=float(np.mean(y == 44)),
                         max_gap_days=int(grp.PROD_DATE.diff().dt.days.max()
                                          if len(grp) > 1 else -1),
                         distinct_days=int(grp.PROD_DATE.nunique())))
    return rows


def persistence(labels, lag_days):
    """P(segment_t == segment_{t-lag_days}) for consecutive same-group/indicator."""
    df = labels.sort_values(["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE"])
    same = []
    for _, grp in df.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        y = grp.OPTIMAL_LAG_DAYS.to_numpy()
        dates = grp.PROD_DATE.to_numpy(dtype="datetime64[D]")
        for i in range(1, len(y)):
            if (dates[i] - dates[i - 1]) == np.timedelta64(lag_days, "D"):
                same.append((y[i] <= 3) == (y[i - 1] <= 3))
    return float(np.mean(same)) if same else None


def well_group_overlap(info):
    """Wells appearing in several groups and groups sharing wells (graph structure)."""
    if info is None or "WELL_NAME" not in info:
        return {}
    pairs = info[["WELL_GROUP_NAME", "WELL_NAME"]].drop_duplicates()
    per_well = pairs.groupby("WELL_NAME").WELL_GROUP_NAME.nunique()
    per_group = pairs.groupby("WELL_GROUP_NAME").WELL_NAME.nunique()
    well_groups = pairs.groupby("WELL_NAME").WELL_GROUP_NAME.apply(
        lambda s: sorted(s)[:6])
    shared = well_groups[per_well >= 2]
    return dict(wells=int(pairs.WELL_NAME.nunique()),
                groups=int(pairs.WELL_GROUP_NAME.nunique()),
                wells_in_multiple_groups=int((per_well >= 2).sum()),
                groups_with_shared_wells=int(
                    pairs[pairs.WELL_NAME.isin(shared.index)]
                    .WELL_GROUP_NAME.nunique()),
                examples={k: v for k, v in list(shared.items())[:5]},
                purpose_counts=(info.groupby(["WELL_GROUP_NAME", "WELL_PURPOSE"])
                                .WELL_NAME.nunique().unstack(fill_value=0)
                                .sum().to_dict()
                                if "WELL_PURPOSE" in info else {}))


def missingness(frames, name, columns):
    out = {}
    for col in columns:
        if col in frames.columns:
            s = pd.to_numeric(frames[col], errors="coerce")
            out[col] = dict(observed=float(s.notna().mean()),
                            zeros=float((s == 0).mean()),
                            n=int(len(s)))
    return out


def template_structure(t):
    keys = ["WELL_GROUP_NAME", "PROD_DATE", "INJ_INDICATOR", "PROD_INDICATOR"]
    per_group = t.groupby("WELL_GROUP_NAME").size()
    per_date = t.groupby("PROD_DATE").size()
    per_ind = t.groupby("PROD_INDICATOR").size()
    per_inj = t.groupby("INJ_INDICATOR").size()
    return dict(rows=int(len(t)), groups=int(t.WELL_GROUP_NAME.nunique()),
                dates=int(t.PROD_DATE.nunique()),
                date_min=str(t.PROD_DATE.min().date()),
                date_max=str(t.PROD_DATE.max().date()),
                products_per_group={str(k): int(v) for k, v in
                                    per_group.value_counts().items()},
                rows_per_date={str(k): int(v) for k, v in
                               per_date.value_counts().items()},
                prod_indicator_counts={str(k): int(v) for k, v in per_ind.items()},
                inj_indicator_counts={str(k): int(v) for k, v in per_inj.items()},
                duplicate_keys=int(t.duplicated(keys).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./runs_v3_agent/data_audit.json")
    args = ap.parse_args()
    ds = read_dataset(args.data_dir, need_test=True)
    labels, inj, prod, info = ds["labels"], ds["inj"], ds["prod"], ds["info"]
    t = ds["target_raw"].copy()
    t["PROD_DATE"] = pd.to_datetime(t.PROD_DATE).dt.normalize()

    y = labels.OPTIMAL_LAG_DAYS.to_numpy()
    report = {
        "files": {p: sha256(Path(args.data_dir)/p) for p in sorted(
            [str(x.relative_to(args.data_dir)) for x in
             (Path(args.data_dir)).rglob("*.csv")])},
        "labels": dict(
            rows=int(len(labels)), groups=int(labels.WELL_GROUP_NAME.nunique()),
            start=str(labels.PROD_DATE.min().date()),
            end=str(labels.PROD_DATE.max().date()),
            missing=int(labels.OPTIMAL_LAG_DAYS.isna().sum()),
            short_fraction=float(np.mean(y <= 3)),
            classes={str(k): int(v) for k, v in
                     pd.Series(y).value_counts().sort_index().items()},
            duplicated_keys=int(labels.duplicated(
                ["WELL_GROUP_NAME", "PROD_INDICATOR", "PROD_DATE"]).sum()),
        ),
        "label_shift_by_month": label_shift_table(labels),
        "persistence": {str(k): persistence(labels, k) for k in (1, 7, 14, 30, 92)},
        "raw": dict(
            inj_rows=int(len(inj)), prod_rows=int(len(prod)),
            inj_groups=int(inj.WELL_GROUP_NAME.nunique()),
            prod_groups=int(prod.WELL_GROUP_NAME.nunique()),
            date_min=str(min(inj.PROD_DATE.min(), prod.PROD_DATE.min()).date()),
            date_max=str(max(inj.PROD_DATE.max(), prod.PROD_DATE.max()).date()),
            inj_missing=missingness(inj, "inj",
                ["INJ_VOL_DAILY", "INJ_LIQ_DAILY", "WH_TEMP", "STEAM_INJ_PRES"]),
            prod_missing=missingness(prod, "prod",
                ["LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
                 "MAX_TUBING_PRES"]),
        ),
        "template": template_structure(t),
        "graph": well_group_overlap(info),
        "groups_in_test_not_in_train": sorted(
            set(t.WELL_GROUP_NAME) - set(labels.WELL_GROUP_NAME)),
        "groups_in_train_not_in_test": sorted(
            set(labels.WELL_GROUP_NAME) - set(t.WELL_GROUP_NAME)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    print(json.dumps({k: report[k] for k in
                      ("labels", "template", "groups_in_test_not_in_train",
                       "persistence")}, indent=2, ensure_ascii=False,
                     default=float))
    print("saved", out)


if __name__ == "__main__":
    main()
