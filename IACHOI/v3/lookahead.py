"""E1: matched V2 LightGBM vs fold-aware lookahead features.

This is the cheap ablation to run BEFORE expensive Time-MoE experiments.
It does not use test labels. Future raw measurements are optional and limited
to forecast origin + horizon; raw values beyond this limit never enter.
Requires official CSV and the existing V2 run.py and features.py.

python -m v3.lookahead --data-dir data --work-dir runs_v3_lookahead
python -m v3.lookahead --data-dir data --work-dir runs_v3_lookahead_bi --bidirectional
"""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from features import read_dataset, build_all_signals
from run import (training_queries, feature_matrix, fit_models, predict_heads)
from scoring import official_score, select_threshold_decision, threshold_decision
from v3.data import SignalStore, Window


LEADS = (7, 14, 30, 45)
NAMES = tuple(f"lead_{h}_{part}_{ch}" for h in LEADS
              for part in ("mean", "std", "observed_fraction")
              for ch in range(9))


def future_features(queries, store, normalizer, *, horizon=92,
                    allow_future_raw=False):
    """Same feature shapes in train and test; masks distinguish missing vs 0."""
    q = queries.reset_index(drop=True)
    arr = np.zeros((len(q), len(NAMES)), dtype=np.float32)
    for i, row in enumerate(q.itertuples(index=False)):
        snap = Window(origin=getattr(row, "origin"),
                      horizon_days=horizon, lookahead=max(LEADS),
                      allow_future_raw=allow_future_raw)
        seq = store.window(row.WELL_GROUP_NAME, row.PROD_DATE, snap, normalizer)
        # center=95 is query day. Next h days strictly t+1..t+h.
        cols = []
        for h in LEADS:
            observed = seq[96:96+h, 9:18]
            values = seq[96:96+h, :9]
            n = observed.sum(axis=0)
            means = (values * observed).sum(axis=0) / np.maximum(1, n)
            centered = (values - means) * observed
            std = np.sqrt((centered * centered).sum(axis=0) / np.maximum(n, 1))
            cols.extend((means, std, n / h))
        arr[i] = np.concatenate(cols)
    return pd.DataFrame(arr, columns=NAMES).reset_index(drop=True)


def ablate(args):
    ds = read_dataset(args.data_dir, need_test=True)
    labels = ds["labels"]
    signals = build_all_signals(ds)
    end = labels.PROD_DATE.max()
    results = []
    decisions = {}
    for name, origin in (("calibration", end - pd.Timedelta(days=2*args.horizon)),
                         ("audit", end - pd.Timedelta(days=args.horizon))):
        historical = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
        if len(hold) < 30:
            raise ValueError(f"Missing validation labels for {name}")
        qtrain = training_queries(historical, origin, args.horizon, args.max_rows)
        qval = hold.copy()
        qval["origin"] = origin
        raw_train = SignalStore({
            "inj": ds["inj"][ds["inj"].PROD_DATE <= origin],
            "prod": ds["prod"][ds["prod"].PROD_DATE <= origin]})
        raw_val = SignalStore({
            "inj": ds["inj"][ds["inj"].PROD_DATE <= origin +
                            pd.Timedelta(days=args.horizon)],
            "prod": ds["prod"][ds["prod"].PROD_DATE <= origin +
                             pd.Timedelta(days=args.horizon)]})
        norm = raw_train.normalizer(origin)
        basetr = feature_matrix(qtrain, signals, historical)
        baseval = feature_matrix(qval, signals, historical,
                                 feature_names=list(basetr.columns))
        augmented_train = future_features(qtrain, raw_train, norm, horizon=args.horizon,
                                          allow_future_raw=args.bidirectional)
        augmented_val = future_features(qval, raw_val, norm, horizon=args.horizon,
                                        allow_future_raw=args.bidirectional)
        for strategy in ("v2_features", "v2_plus_raw_future"):
            if strategy == "v2_features":
                x, xv = basetr, baseval
            else:
                x = pd.concat([basetr, augmented_train], axis=1)
                xv = pd.concat([baseval, augmented_val], axis=1)
            bundle = fit_models(x, qtrain.OPTIMAL_LAG_DAYS.to_numpy(int),
                                n_estimators=args.trees, threads=args.threads,
                                seeds=(args.seed,))
            p, s, _ = predict_heads(bundle, xv)
            y = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
            if name == "calibration":
                decisions[strategy] = select_threshold_decision(y, p, s)
            threshold = decisions[strategy]["threshold"]
            long_value = decisions[strategy]["long_value"]
            score = official_score(y, threshold_decision(p, s, threshold,
                                                        long_value))
            results.append(dict(window=name, strategy=strategy,
                                future_raw=args.bidirectional, n=len(y),
                                origin=str(origin.date()), **score))
            print(f"{name:12s} {strategy:22s}: {score['score']:.3f}", flush=True)
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(wd/"lookahead_ablation.csv", index=False)
    (wd/"lookahead_decisions.json").write_text(
        json.dumps(decisions, indent=2, default=float), encoding="utf8")
    print("NOTE audit not used to choose postprocessor", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_v3_lookahead")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--trees", type=int, default=450)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ablate(ap.parse_args())


if __name__ == "__main__":
    main()
