"""CLI for chronological backtests, final training, inference and packaging.

Examples:
  python run.py check --data-dir ./data
  python run.py backtest --data-dir ./data --work-dir ./runs
  python run.py train --data-dir ./data --work-dir ./runs
  python run.py predict --data-dir ./data --work-dir ./runs
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from features import (read_dataset, build_signals, assemble, make_scenes, KEYS)
from scoring import official_score, decision, select_decision

TARGET_FILE = "test_optimal_lag_days.csv"
DEFAULT_PARAMS = {
    "bias": 0.0, "assumed_short_fraction": 0.35,
    "long_sigma": 12.0, "short_prior": [0.45, 0.15, 0.12, 0.28]
}


def log(message):
    print("[steam-lag]", message, flush=True)


def feature_matrix(queries, signals, labels, feature_names=None):
    x = assemble(queries, signals, labels)
    # Stable group hashing: adding previously unseen test groups cannot change
    # encodings of train groups (unlike sorting a combined group list).
    if "group_code" in x.columns:
        x["group_code"] = [
            int.from_bytes(hashlib.blake2s(str(g).encode("utf8"),
                           digest_size=4).digest(), "little") % 100000
            for g in queries.WELL_GROUP_NAME
        ]
    if feature_names is not None:
        x = x.reindex(columns=feature_names)
    return x.replace([np.inf, -np.inf], np.nan).fillna(-999.0)


def forecast_origins(labels, last_training_date, stride=21, horizon=92):
    """Generate as-of origins, each followed by labels within the allowed period."""
    first = labels.PROD_DATE.min() + pd.Timedelta(days=45)
    last = pd.Timestamp(last_training_date) - pd.Timedelta(days=21)
    if first > last:
        raise ValueError("Insufficient labeled history for a blocked forecast")
    return pd.date_range(first, last, freq=f"{stride}D")


def training_queries(labels, until, horizon=92, max_rows=170000):
    past = labels.loc[labels.PROD_DATE <= pd.Timestamp(until)].copy()
    origins = forecast_origins(past, until, horizon=horizon)
    return make_scenes(past, origins, horizon=horizon, max_rows=max_rows)


def fit_models(x, y, n_estimators=450, threads=8, seeds=(42,)):
    names = list(x.columns)
    y = np.asarray(y, dtype=int)
    cls = (y <= 3).astype(int)
    if cls.min() == cls.max() or (cls == 1).sum() < 30 or (cls == 0).sum() < 30:
        raise ValueError("Insufficient examples in both short and long classes")
    members = []
    common = dict(n_estimators=n_estimators, learning_rate=0.035,
                  num_leaves=23, min_child_samples=30, colsample_bytree=0.85,
                  subsample=0.85, subsample_freq=1, reg_lambda=8.0,
                  verbosity=-1, n_jobs=threads)
    for seed in seeds:
        options = dict(common, random_state=int(seed))
        clf = LGBMClassifier(objective="binary", **options)
        sh = LGBMRegressor(objective="regression_l1", **options)
        lo = LGBMRegressor(objective="regression_l1", **options)
        clf.fit(x, cls)
        sh.fit(x.iloc[np.flatnonzero(cls == 1)], y[cls == 1])
        lo.fit(x.iloc[np.flatnonzero(cls == 0)], y[cls == 0])
        members.append(dict(clf=clf, short=sh, long=lo))
    short_dist = np.bincount(y[y <= 3], minlength=4).astype(float) + 1
    short_dist /= short_dist.sum()
    return dict(members=members, features=names,
                short_prior=short_dist.tolist())


def predict_heads(bundle, x):
    x = x.reindex(columns=bundle["features"], fill_value=-999)
    out = []
    for models in bundle["members"]:
        p = models["clf"].predict_proba(x)[:, 1]
        s = models["short"].predict(x)
        l = models["long"].predict(x)
        out.append((p, s, l))
    avg = [np.mean([t[k] for t in out], axis=0) for k in range(3)]
    return np.clip(avg[0], 0.001, 0.999), np.clip(avg[1], 0, 3), np.clip(avg[2], 4, 45)


def model_decision(p, s, l, params):
    return decision(p, s, l, params["short_prior"],
                    bias=params["bias"],
                    assumed_short_fraction=params["assumed_short_fraction"],
                    long_sigma=params["long_sigma"])


def output_score(name, actual, pred):
    result = official_score(actual, pred)
    return dict(strategy=name, **result)


def backtest(args, ds, signals):
    labels = ds["labels"]
    end = labels.PROD_DATE.max()
    # Two disjoint 92-day test windows. The first tunes the postprocessor;
    # the second audits it without changing parameters on the audit labels.
    tune_origin = end - pd.Timedelta(days=2 * args.horizon)
    audit_origin = end - pd.Timedelta(days=args.horizon)
    windows = [("calibration", tune_origin), ("audit", audit_origin)]
    rows = []
    selected = None
    for label, origin in windows:
        historic = labels[labels.PROD_DATE <= origin].copy()
        hold = labels[(labels.PROD_DATE > origin) &
                      (labels.PROD_DATE <= origin + pd.Timedelta(days=args.horizon))].copy()
        if len(hold) < 30:
            raise ValueError(f"Window {label} has only {len(hold)} labels")
        qtrain = training_queries(historic, origin, args.horizon, args.max_rows)
        log(f"{label}: origin={origin.date()}, fitting {len(qtrain)} pseudo-forecast examples; testing {len(hold)}")
        xt = feature_matrix(qtrain, signals, historic)
        bundle = fit_models(xt, qtrain.OPTIMAL_LAG_DAYS.values, args.trees,
                            args.threads, tuple(args.seeds))
        qv = hold.copy()
        qv["origin"] = origin
        xv = feature_matrix(qv, signals, historic, bundle["features"])
        p, s, l = predict_heads(bundle, xv)
        truth = hold.OPTIMAL_LAG_DAYS.to_numpy(int)
        base = np.clip(np.rint(xv["hist_last"].where(xv["hist_last"] >= 0, 1)), 0, 45).astype(int)
        direct = np.where(p >= 0.5, np.rint(s).clip(0, 3),
                          np.rint(l).clip(4, 45)).astype(int)
        results = [
            output_score("all_1", truth, np.ones(len(truth), dtype=int)),
            output_score("last_known", truth, base),
            output_score("direct_heads", truth, direct),
        ]
        if label == "calibration":
            selected = select_decision(truth, p, s, l)
            # Replace short distribution derived from val labels with the
            # distribution learned only from prior training labels.
            selected["short_prior"] = bundle["short_prior"]
        pred = model_decision(p, s, l, selected)
        results.append(output_score("decision_fixed_on_calibration", truth, pred))
        for result in results:
            rows.append(dict(window=label, origin=str(origin.date()),
                             n=len(truth), **result))
        log(f"{label}: " + ", ".join(f"{r['strategy']}={r['score']:.3f}" for r in results))
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(work / "backtest.csv", index=False)
    with (work / "decision.json").open("w", encoding="utf8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
    log("Saved " + str(work / "backtest.csv"))
    log("AUDIT SCORES must determine whether the strategy is worth submitting; "
        "calibration window performance is optimistic.")


def train(args, ds, signals):
    labels = ds["labels"]
    q = training_queries(labels, labels.PROD_DATE.max(), args.horizon, args.max_rows)
    log(f"Training final model with {len(q)} pseudo-forecast examples.")
    x = feature_matrix(q, signals, labels)
    bundle = fit_models(x, q.OPTIMAL_LAG_DAYS.values, args.trees,
                        args.threads, tuple(args.seeds))
    params_path = Path(args.work_dir) / "decision.json"
    params = DEFAULT_PARAMS.copy()
    if params_path.exists():
        with params_path.open(encoding="utf8") as f:
            selected = json.load(f)
        for key in ("bias", "assumed_short_fraction", "long_sigma"):
            params[key] = selected[key]
        log("Loaded decision parameters from chronological backtest")
    else:
        log("No backtest decision.json: using fixed defaults. Run backtest first.")
    params["short_prior"] = bundle["short_prior"]
    bundle["decision"] = params
    bundle["train_max_date"] = str(labels.PROD_DATE.max().date())
    bundle["metadata"] = dict(rows=len(q), seeds=args.seeds,
                              n_features=len(bundle["features"]),
                              horizon=args.horizon)
    mdir = Path(args.work_dir) / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, mdir / "forecast.joblib", compress=3)
    log("Saved " + str(mdir / "forecast.joblib"))


def check(args, ds):
    labels = ds["labels"]
    log(f"labels={len(labels)}, groups={labels.WELL_GROUP_NAME.nunique()}, "
        f"start={labels.PROD_DATE.min().date()}, end={labels.PROD_DATE.max().date()}")
    for name in ("inj", "prod"):
        f = ds[name]
        log(f"{name}: rows={len(f)}, date-range="
            f"{f.PROD_DATE.min().date()}..{f.PROD_DATE.max().date()}")
    if ds["target_raw"] is not None:
        t = ds["target_raw"]
        log(f"test template rows={len(t)}; columns={list(t.columns)}")
        if t[["WELL_GROUP_NAME", "PROD_DATE", "INJ_INDICATOR",
              "PROD_INDICATOR"]].duplicated().any():
            raise ValueError("Duplicate test sample key")


def predict(args, ds, signals):
    template = ds["target_raw"]
    if template is None:
        raise ValueError("Prediction requires test/test_optimal_lag_days.csv")
    mpath = Path(args.work_dir) / "models" / "forecast.joblib"
    if not mpath.exists():
        raise FileNotFoundError(f"Trained model not found: {mpath}; run train first")
    bundle = joblib.load(mpath)
    origin = ds["labels"].PROD_DATE.max()
    if str(origin.date()) != bundle["train_max_date"]:
        raise ValueError("Trained model's label cutoff differs from the input data")
    q = template.copy()
    q["PROD_DATE"] = pd.to_datetime(q["PROD_DATE"]).dt.normalize()
    q["origin"] = origin
    if (q.PROD_DATE <= origin).any():
        raise ValueError("Test timestamps must be strictly after train-label cutoff")
    x = feature_matrix(q, signals, ds["labels"], bundle["features"])
    p, s, l = predict_heads(bundle, x)
    predictions = model_decision(p, s, l, bundle["decision"])
    result = template.copy()
    if "OPTIMAL_LAG_DAYS" not in result:
        result["OPTIMAL_LAG_DAYS"] = predictions.astype(int)
    else:
        result.loc[:, "OPTIMAL_LAG_DAYS"] = predictions.astype(int)
    if len(result) != len(template):
        raise RuntimeError("Output row count changed")
    if result["OPTIMAL_LAG_DAYS"].isna().any():
        raise RuntimeError("Missing predictions")
    dest = Path(args.work_dir) / "submission"
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / TARGET_FILE
    result.to_csv(output, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    with zipfile.ZipFile(dest / "result.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(output, arcname=TARGET_FILE)
    log(f"Saved {output} ({len(result)} rows) and {dest / 'result.zip'}")


def pack(args):
    root = Path(__file__).resolve().parent
    work = Path(args.work_dir)
    model = work / "models" / "forecast.joblib"
    if not model.exists():
        raise FileNotFoundError("Train a model before packing submission_code.zip")
    dest = work / "submission"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "submission_code.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["README.md", "requirements.txt", "features.py",
                     "scoring.py", "run.py", "predict.py"]:
            z.write(root / name, arcname=name)
        z.write(model, arcname="models/forecast.joblib")
    log(f"Saved {archive} ({archive.stat().st_size / 1048576:.1f} MiB)")


def main():
    parser = argparse.ArgumentParser(description="Steam injection-production lag forecasting")
    parser.add_argument("action", choices=["check", "backtest", "train", "predict", "pack"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--work-dir", default="./runs")
    parser.add_argument("--horizon", type=int, default=92)
    parser.add_argument("--max-rows", type=int, default=170000)
    parser.add_argument("--trees", type=int, default=450)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 8, 12))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52])
    args = parser.parse_args()
    if args.action == "pack":
        return pack(args)
    ds = read_dataset(args.data_dir, need_test=args.action in ("predict", "check"))
    if args.action == "check":
        return check(args, ds)
    log("Aggregating causal observational features...")
    signals = build_signals(ds)
    if args.action == "backtest":
        backtest(args, ds, signals)
    elif args.action == "train":
        train(args, ds, signals)
    elif args.action == "predict":
        predict(args, ds, signals)


if __name__ == "__main__":
    main()
