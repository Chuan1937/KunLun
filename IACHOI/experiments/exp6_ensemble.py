"""E6: multi-source ensemble (LightGBM + CatBoost) on the three windows.

Ensemble members:
  A. LGBM 3-head + 4-class on extra_v2 + group_code, seeds 42/52/62
  B. LGBM 3-head + 4-class on extra + group_code, seeds 42/52
  C. CatBoost binary + multiclass on extra_v2 + group_code (regressors stay LGBM)

Decision: threshold sweep with rounded short regression value and constant long
value 6; selection only from the calibration window.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from exp1_decision import fit_full, predict_full  # noqa: E402
from exp4_policies import load_signals, matrix_for  # noqa: E402
from scoring import official_score  # noqa: E402


def fit_cat(x, y, threads, seeds=(42,), iterations=400):
    from catboost import CatBoostClassifier
    y = np.asarray(y, int)
    cls = (y <= 3).astype(int)
    members = []
    for seed in seeds:
        clf = CatBoostClassifier(iterations=iterations, learning_rate=0.05, depth=6,
                                 loss_function="Logloss", random_seed=int(seed),
                                 verbose=False, thread_count=threads, allow_writing_files=False)
        clf.fit(x, cls)
        c4 = CatBoostClassifier(iterations=iterations, learning_rate=0.05, depth=6,
                                loss_function="MultiClass", classes_count=4,
                                random_seed=int(seed), verbose=False, thread_count=threads,
                                allow_writing_files=False)
        m = cls == 1
        c4.fit(x[m], y[m])
        members.append(dict(clf=clf, c4=c4))
    return members


def cat_probs(members, x):
    P = np.mean([m["clf"].predict_proba(x)[:, 1] for m in members], axis=0)
    S4 = np.mean([m["c4"].predict_proba(x) for m in members], axis=0)
    return np.clip(P, 1e-4, 1 - 1e-4), S4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--trees", type=int, default=350)
    ap.add_argument("--tag", default="e6")
    ap.add_argument("--no-cat", action="store_true")
    args = ap.parse_args()

    ds = lib.load_dataset()
    labels = ds["labels"]
    sig_v2 = load_signals(ds, "extra_v2")
    sig_v1 = load_signals(ds, "extra")
    end = labels.PROD_DATE.max()
    windows = [("cal", end - pd.Timedelta(days=2 * 92), 92),
               ("audit", end - pd.Timedelta(days=92), 92),
               ("recent46", end - pd.Timedelta(days=46), 46)]
    rows = []
    for name, origin, horizon in windows:
        t0 = time.time()
        historic = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=horizon))].copy()
        qtrain = lib.training_queries(historic, origin, 92, 150000, stride=21)
        qv = hold.copy()
        qv["origin"] = origin
        P, S4, S, L = [], [], [], []
        # A: lgbm v2 + group
        xt = matrix_for(qtrain, historic, sig_v2, group_code=True)
        bundle = fit_full(xt, qtrain.OPTIMAL_LAG_DAYS.values, args.trees, args.threads, (42, 52, 62))
        xv = matrix_for(qv, historic, sig_v2, group_code=True, names=bundle["features"])
        p, s4, s, l = predict_full(bundle, xv)
        P.append(p); S4.append(s4); S.append(s); L.append(l)
        lib.log(f"{name}: A done {time.time()-t0:.0f}s")
        # B: lgbm v1 + group
        xt1 = matrix_for(qtrain, historic, sig_v1, group_code=True)
        b1 = fit_full(xt1, qtrain.OPTIMAL_LAG_DAYS.values, args.trees, args.threads, (42, 52))
        xv1 = matrix_for(qv, historic, sig_v1, group_code=True, names=b1["features"])
        p1, s41, s1, l1 = predict_full(b1, xv1)
        P.append(p1); S4.append(s41); S.append(s1); L.append(l1)
        lib.log(f"{name}: B done {time.time()-t0:.0f}s")
        # C: catboost on v2 + group
        if not args.no_cat:
            xc = xt.drop(columns=["group_code"], errors="ignore")
            xcv = xv.drop(columns=["group_code"], errors="ignore")
            mem = fit_cat(xc, qtrain.OPTIMAL_LAG_DAYS.values, args.threads, iterations=350)
            pc, s4c = cat_probs(mem, xcv)
            P.append(pc); S4.append(s4c)
            lib.log(f"{name}: C done {time.time()-t0:.0f}s")
        p_ens = np.mean(P, axis=0)
        s4_ens = np.mean(S4, axis=0)
        s_ens = np.mean(S, axis=0)
        l_ens = np.mean(L, axis=0)
        y = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        np.savez(lib.CACHE_DIR / f"{args.tag}_{name}_heads.npz", y=y, p=p_ens, s4=s4_ens,
                 s=s_ens, l=l_ens, dates=hold.PROD_DATE.values.astype("datetime64[D]"),
                 groups=hold.WELL_GROUP_NAME.values, inds=hold.PROD_INDICATOR.values)
        for thr in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
            pred = np.where(p_ens >= thr, np.rint(s_ens).clip(0, 3), 6).astype(int)
            m = official_score(y, pred)
            rows.append(dict(tag=args.tag, window=name, thr=thr, score=round(m["score"], 3),
                             acc=round(m["segment_accuracy"], 4),
                             short_mae=round(float(m["short_mae"]), 3),
                             long_mae=round(float(m["long_mae"]), 3), n=len(y)))
        lib.log(f"{name}: total {time.time()-t0:.0f}s")
    df = pd.DataFrame(rows)
    df.to_csv(lib.CACHE_DIR / f"exp_{args.tag}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
