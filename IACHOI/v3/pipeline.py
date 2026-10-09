"""Shared fold pipeline for lag-scan experiments (nested backtests, final fit).

One place defines how a forecast fold is materialized:
- raw stores truncated at the fold origin / origin+horizon,
- the causal feature design (V2 features + scan profiles when requested),
- multi-seed three-head XGBoost fitting with optional transductive
  self-training on the *unlabeled* forecast window.

Everything here is fold-relative: no labels after the fold origin are read
except the window labels returned for scoring by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_all_signals, read_dataset
from v3.data import SignalStore
from v3.scan import (build_features, feature_matrix, fit_xgb_heads,
                     predict_xgb_heads)

DATASET_CACHE = {}
SIGNALS_CACHE = {}


def load_dataset(data_dir, need_test=False):
    """Read the official CSVs once per process."""
    key = (str(Path(data_dir).resolve()), bool(need_test))
    if key not in DATASET_CACHE:
        DATASET_CACHE[key] = read_dataset(data_dir, need_test=need_test)
    return DATASET_CACHE[key]


def load_signals(data_dir):
    key = str(Path(data_dir).resolve())
    if key not in SIGNALS_CACHE:
        ds = load_dataset(data_dir, need_test=True)
        SIGNALS_CACHE[key] = build_all_signals(ds)
    return SIGNALS_CACHE[key]


def raw_store(ds, cutoff):
    """SignalStore over observations that end at ``cutoff`` (inclusive day)."""
    data = {**ds}
    for k in ("inj", "prod"):
        data[k] = ds[k][ds[k].PROD_DATE <= pd.Timestamp(cutoff)].copy()
    return SignalStore(data)


def design(store, signals, norm, q, *, horizon, allow_future, labels, with_v2):
    """Same feature design used by training and inference."""
    from features import attach_history
    x = build_features(q, store, norm, horizon=horizon,
                       allow_future=allow_future)
    if with_v2:
        b = feature_matrix(q, signals, labels)
        x = pd.concat([b.reset_index(drop=True), x.reset_index(drop=True)],
                      axis=1)
    h = attach_history(q, labels)
    for col in ("hist_last", "hist_mean", "hist_recent_mean",
                "hist_short_fraction", "hist_recent_short_fraction",
                "forecast_day"):
        x[col] = h[col].to_numpy()
    return x


@dataclass
class FoldData:
    """Everything needed to fit/score one forecast fold."""

    name: str
    origin: pd.Timestamp
    xt: pd.DataFrame
    yt: np.ndarray
    xw: pd.DataFrame
    yw: np.ndarray
    qtrain: pd.DataFrame
    qwindow: pd.DataFrame
    norm: tuple
    store_train: SignalStore
    store_window: SignalStore = field(default=None, repr=False)
    signals: pd.DataFrame = field(default=None, repr=False)
    labels: pd.DataFrame = field(default=None, repr=False)
    ds: dict = field(default=None, repr=False)

    def window_meta(self):
        q = self.qwindow
        return dict(group=q.WELL_GROUP_NAME.to_numpy(),
                    indicator=q.PROD_INDICATOR.to_numpy(),
                    date=pd.to_datetime(q.PROD_DATE).dt.strftime("%Y-%m-%d")
                    .to_numpy(dtype=str))


def verify_scene_consistency(fold: "FoldData", horizon: int):
    """Review check: pseudo-scene origins/targets must be internally consistent.

    - every target is strictly after its own scene origin,
    - every target is inside (origin, origin+horizon] of the scene,
    - no scene target lies after the fold origin (no future-label feature),
    - origins follow the fixed stride grid (deduplicated by construction).
    """
    q = fold.qtrain
    if len(q) == 0:
        raise ValueError("Empty scene table")
    origin = pd.Timestamp(fold.origin)
    gap = (pd.to_datetime(q.PROD_DATE) - pd.to_datetime(q["origin"])).dt.days
    if not (gap > 0).all():
        raise ValueError("Pseudo-scene target at/before its origin")
    if not (gap <= horizon).all():
        raise ValueError("Pseudo-scene target beyond origin+horizon")
    if not (pd.to_datetime(q.PROD_DATE) <= origin).all():
        raise ValueError("Pseudo-scene target after the fold origin")
    return dict(scenes=int(q["origin"].nunique()), rows=int(len(q)),
                min_gap=int(gap.min()), max_gap=int(gap.max()),
                max_target=str(pd.to_datetime(q.PROD_DATE).max().date()),
                fold_origin=str(origin.date()))


def build_fold(data_dir, name, origin, *, horizon=92, with_v2=True,
               allow_future=False, max_rows=70000):
    """Materialize training scenes (labels <= origin) and the window rows."""
    from run import training_queries
    ds = load_dataset(data_dir, need_test=False)
    signals = load_signals(data_dir) if with_v2 else None
    labels = ds["labels"]
    origin = pd.Timestamp(origin).normalize()
    historical = labels[labels.PROD_DATE <= origin].copy()
    window = labels[(labels.PROD_DATE > origin) &
                    (labels.PROD_DATE <=
                     origin + pd.Timedelta(days=horizon))].copy()
    if window.empty:
        raise ValueError(f"Fold {name}: no labels after origin {origin.date()}")
    qtrain = training_queries(historical, origin, horizon, max_rows)
    qwindow = window.copy()
    qwindow["origin"] = origin
    store_train = raw_store(ds, origin)
    store_window = raw_store(ds, origin + pd.Timedelta(days=horizon))
    norm = store_train.normalizer(origin)
    xt = design(store_train, signals, norm, qtrain, horizon=horizon,
                allow_future=allow_future, labels=historical,
                with_v2=with_v2)
    xw = design(store_window, signals, norm, qwindow, horizon=horizon,
                allow_future=allow_future, labels=historical,
                with_v2=with_v2)
    xw = xw.reindex(columns=list(xt.columns))
    fold = FoldData(name=name, origin=origin, xt=xt,
                    yt=qtrain.OPTIMAL_LAG_DAYS.to_numpy(int),
                    xw=xw, yw=window.OPTIMAL_LAG_DAYS.to_numpy(int),
                    qtrain=qtrain, qwindow=qwindow, norm=norm,
                    store_train=store_train, store_window=store_window,
                    signals=signals, labels=historical, ds=ds)
    fold.scene_check = verify_scene_consistency(fold, horizon)
    return fold


def fit_predict_window(xt, yt, xw, config, *, seeds=(42, 52, 62), trees=400,
                       depth=5, device="cuda", max_bin=256, threads=8):
    """Fit three heads per seed; optionally self-train on the unlabeled window.

    ``config`` keys: alpha (pseudo-row weight), rounds (refit rounds), pseudo_thr
    (probability cut used for the pseudo short segment). alpha<=0 or rounds<=0
    disables self-training. Pseudo labels are produced only from window
    *features* and the current ensemble decisions; no window labels are read.
    """
    alpha = float(config.get("alpha", 0.0) or 0.0)
    rounds = int(config.get("rounds", 0) or 0)
    pseudo_thr = float(config.get("pseudo_thr", 0.4))
    if alpha > 0 and rounds > 0:
        x_all = pd.concat([xt, xw], ignore_index=True)
        weights = np.concatenate([np.ones(len(xt)),
                                  np.full(len(xw), alpha)])
    else:
        x_all, weights, rounds = None, None, 0
    bundles = [fit_xgb_heads(xt, yt, trees=trees, threads=threads, seed=s,
                             device=device, depth=depth, max_bin=max_bin)
               for s in seeds]
    for _ in range(rounds):
        ps, ss = [], []
        for bundle in bundles:
            p, s, _ = predict_xgb_heads(bundle, xw)
            ps.append(p)
            ss.append(s)
        p_mean = np.mean(ps, axis=0)
        s_mean = np.mean(ss, axis=0)
        pseudo = np.where(p_mean >= pseudo_thr,
                          np.rint(s_mean).clip(0, 3), 4).astype(int)
        y_all = np.concatenate([yt, pseudo])
        bundles = [fit_xgb_heads(x_all, y_all, trees=trees, threads=threads,
                                 seed=s, device=device, depth=depth,
                                 max_bin=max_bin, sample_weight=weights)
                   for s in seeds]
    ps, ss, ls = [], [], []
    for bundle in bundles:
        p, s, long_pred = predict_xgb_heads(bundle, xw)
        ps.append(p)
        ss.append(s)
        ls.append(long_pred)
    return dict(p=np.mean(ps, axis=0), s=np.mean(ss, axis=0),
                l=np.mean(ls, axis=0), bundles=bundles,
                alpha=alpha, rounds=rounds, pseudo_thr=pseudo_thr)


def fuse_short_probability(p_xgb, p_state, weight):
    """Convex blend of model and state-transition short probabilities."""
    w = float(weight)
    if w <= 0 or p_state is None:
        return np.asarray(p_xgb, dtype=float)
    p = (1.0 - w) * np.asarray(p_xgb, dtype=float) + w * np.asarray(
        p_state, dtype=float)
    return np.clip(p, 0.001, 0.999)
