"""Probe: transductive self-training on the unlabeled forecast window.

Round 1: fit on labeled scenes up to the origin (features only).
Round 2: add the target window rows with round-1 pseudo-labels at weight alpha
and refit; evaluate on the true labels of that window (probe only - in the real
submission the window labels do not exist, which is the point of the method).

Uses only raw features from the window; no labels leak into training.
"""
from __future__ import annotations
import argparse

import numpy as np

from features import read_dataset, attach_history, build_all_signals
from run import training_queries
from scoring import official_score, threshold_decision
from v3.data import SignalStore
from v3.scan import build_features, feature_matrix, fit_xgb_heads, predict_xgb_heads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alphas", nargs="+", type=float,
                    default=[0.0, 0.3, 1.0])
    ap.add_argument("--rounds", type=int, default=1,
                    help="additional self-training rounds after round 1")
    ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--long", type=int, default=4)
    args = ap.parse_args()

    ds = read_dataset(args.data_dir, need_test=False)
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    signals = build_all_signals(ds)
    origin = end - np.timedelta64(0, "D")  # audit origin
    origin = end - __import__("pandas").Timedelta(days=args.horizon)
    historical = labels[labels.PROD_DATE <= origin].copy()
    hold = labels[(labels.PROD_DATE > origin) &
                  (labels.PROD_DATE <= origin + __import__("pandas").Timedelta(days=args.horizon))].copy()
    qtrain = training_queries(historical, origin, args.horizon, args.max_rows)
    qval = hold.copy()
    qval["origin"] = origin
    raw_train = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin],
                             "prod": ds["prod"][ds["prod"].PROD_DATE <= origin]})
    raw_val = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin + __import__("pandas").Timedelta(days=args.horizon)],
                           "prod": ds["prod"][ds["prod"].PROD_DATE <= origin + __import__("pandas").Timedelta(days=args.horizon)]})
    norm = raw_train.normalizer(origin)
    xt = build_features(qtrain, raw_train, norm, horizon=args.horizon,
                        allow_future=False)
    btr = feature_matrix(qtrain, signals, historical)
    xt = __import__("pandas").concat([btr.reset_index(drop=True),
                                      xt.reset_index(drop=True)], axis=1)
    ht = attach_history(qtrain, historical)
    for c in ("hist_last", "hist_mean", "hist_recent_mean",
              "hist_short_fraction", "hist_recent_short_fraction",
              "forecast_day"):
        xt[c] = ht[c].to_numpy()
    xv = build_features(qval, raw_val, norm, horizon=args.horizon,
                        allow_future=False)
    bva = feature_matrix(qval, signals, historical,
                         feature_names=list(btr.columns))
    xv = __import__("pandas").concat([bva.reset_index(drop=True),
                                      xv.reset_index(drop=True)], axis=1)
    hv = attach_history(qval, historical)
    for c in ("hist_last", "hist_mean", "hist_recent_mean",
              "hist_short_fraction", "hist_recent_short_fraction",
              "forecast_day"):
        xv[c] = hv[c].to_numpy()
    y_train = qtrain.OPTIMAL_LAG_DAYS.to_numpy(int)
    y_val = hold.OPTIMAL_LAG_DAYS.to_numpy(int)

    import xgboost as xgb
    from v3.scan import fit_xgb_heads as fh

    def fit_predict(x_tr, y_tr, w_tr, x_va):
        import xgboost as xgb
        common = dict(n_estimators=args.trees, learning_rate=0.05, max_depth=5,
                      min_child_weight=10, subsample=0.85, colsample_bytree=0.8,
                      reg_lambda=8.0, tree_method="hist", device="cuda",
                      n_jobs=args.threads, random_state=args.seed)
        cls = (y_tr <= 3).astype(int)
        clf = xgb.XGBClassifier(objective="binary:logistic", **common)
        sh = xgb.XGBRegressor(objective="reg:absoluteerror", **common)
        lo = xgb.XGBRegressor(objective="reg:absoluteerror", **common)
        clf.fit(np.asarray(x_tr, np.float32), cls, sample_weight=w_tr)
        m = cls == 1
        sh.fit(np.asarray(x_tr, np.float32)[m], y_tr[m], sample_weight=w_tr[m])
        mlo = cls == 0
        lo.fit(np.asarray(x_tr, np.float32)[mlo], y_tr[mlo],
               sample_weight=w_tr[mlo])
        p = clf.predict_proba(np.asarray(x_va, np.float32))[:, 1]
        s = sh.predict(np.asarray(x_va, np.float32))
        l = lo.predict(np.asarray(x_va, np.float32))
        return np.clip(p, 0.001, 0.999), np.clip(s, 0, 3), np.clip(l, 4, 45)

    # round 1
    w1 = np.ones(len(xt))
    p, s, l = fit_predict(xt, y_train, w1, xv)
    m1 = official_score(y_val, threshold_decision(p, s, args.thr, args.long))
    print(f"round1: audit={m1['score']:.2f} acc={m1['segment_accuracy']:.4f}")

    # pseudo-labels = current decisions (segment + values from heads)
    pseudo = np.where(p >= args.thr, np.rint(s).clip(0, 3), 4).astype(int)
    x_all = __import__("pandas").concat([xt, xv], ignore_index=True)
    y_train_base = y_train
    for rnd in range(1, max(1, args.rounds) + 1):
        y_all = np.concatenate([y_train_base, pseudo])
        best_alpha = None
        for alpha in args.alphas:
            w = np.concatenate([np.ones(len(xt)), np.full(len(xv), alpha)])
            p2, s2, l2 = fit_predict(x_all, y_all, w, xv)
            m2 = official_score(y_val, threshold_decision(p2, s2, args.thr,
                                                          args.long))
            print(f"round{rnd+1} alpha={alpha}: audit={m2['score']:.2f} "
                  f"acc={m2['segment_accuracy']:.4f} "
                  f"mae=({m2['short_mae']:.2f},{m2['long_mae']:.2f})",
                  flush=True)
            if best_alpha is None or m2["score"] > best_alpha[0]:
                best_alpha = (m2["score"], alpha, p2, s2)
        # next round's pseudo labels come from the chosen alpha's decisions
        alpha = best_alpha[1]
        p, s = best_alpha[2], best_alpha[3]
        pseudo = np.where(p >= args.thr, np.rint(s).clip(0, 3), 4).astype(int)


if __name__ == "__main__":
    main()
