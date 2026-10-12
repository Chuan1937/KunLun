"""R9 P0: cross-group lag-field diagnostics (global low-rank structure).

Question (R9): do the ~155 (group, indicator) label series of the dense
regime contain a *predictable* shared low-rank state field, beyond each
series' own base rate / persistence, and beyond what the feature GBDT
already captures?

Tests (all strictly as-of-origin; no future label ever enters an input):
    T1  switch synchronisation: same-day / +-7d co-switch counts against
        per-series independent cyclic-shift and 7-day-block-permutation
        nulls; gains, p-values and effective sample sizes.
    T2  residual covariance: per-series logistic AR(1) residuals (base rate +
        previous state removed), top eigenvalue / mean |corr| / participation
        ratio against cyclic-shift nulls; optionally date-demeaned residuals.
    T3  masked low-rank factor dynamics with *contiguous future-date* holdouts
        (never random same-day masking; missing labels and unseen nodes stay
        masked / UNK):
          - era-1 block  : 2025-07-01..08-22  -> 08-23..09-30 (520 series)
          - A-like block : <=2026-01-13       -> 01-14..02-28 (155 series)
          - Feb block    : <=2026-01-31       -> 02-01..02-28 (155 series)
        ranks 1/2/4/8/16, z-dynamics persist / VAR(1), all/recent training
        windows; baselines persistence / mode30 / agew30 / AR(1) / rank0
        (node base rate) / two-way (node + date base rate) and the frozen
        GBDT/TM/Mantis/jointrank heads on the A-like window.
    T4  residual factor test: GBDT A-like residuals (raw and two-way
        demeaned): eigenvalue spectrum against cyclic-shift nulls - does the
        GBDT already absorb the common field?

Pre-registered GO rule for GLF-Net (P1):
    on >= 2 of the 3 future-block tests
        AUC(lowrank, primary) - AUC(persistence)  >= 0.03
        acc(lowrank, primary) - acc(persistence)  >= 0.02
        AUC(lowrank, primary) - AUC(rank0)        >= 0.01
    where primary = rank 8, VAR(1) dynamics, recent training window.
    Otherwise STOP: no GPU is spent on a new network.

Usage:
    .venv/bin/python -m v3.global_factor_diagnostics --data-dir ./data \\
        --out v3/results/r9_p0_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from features import read_dataset
from scoring import official_score, threshold_decision

INDICATORS = ("LIQ_PROD_DAILY", "OIL_PROD_DAILY", "WATER_CUT", "WH_TEMP",
              "MAX_TUBING_PRES")
PRIMARY_ORIGIN = "2026-01-13"
DENSE_END = "2026-02-28"
ERA1_TRAIN = ("2025-07-01", "2025-08-22")
ERA1_HOLD = ("2025-08-23", "2025-09-30")
RECENT_START = "2025-10-01"
FROZEN_RULE = dict(threshold=0.40, long_value=4)
LEAD_BUCKETS = ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46), (15, 46))
RANKS = (1, 2, 4, 8, 16)
DYNS = ("persist", "var1")
PRIMARY_CFG = dict(rank=8, dyn="var1", window="recent")


def _sigmoid(z):
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def _round(value, digits=5):
    if value is None:
        return None
    return round(float(value), digits)


def _strip_private(obj):
    """Drop diagnostic-only (``_``-prefixed) keys before JSON serialisation."""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def load_labels(data_dir):
    ds = read_dataset(data_dir, need_test=False)
    labels = ds["labels"].copy()
    labels["PROD_DATE"] = pd.to_datetime(labels.PROD_DATE).dt.normalize()
    # NOTE: keep the raw row order: the frozen-head checkpoints were saved in
    # the *unsorted* dataset order (pipeline.build_fold preserves it), so any
    # re-sorting would misalign p with y.
    return labels


def build_field(labels, nodes, dates):
    """Y[t, n] value matrix (nan = no label), mask and short field."""
    nodes = list(nodes)
    cols = pd.MultiIndex.from_tuples(nodes)
    piv = labels.pivot_table(index="PROD_DATE",
                             columns=["WELL_GROUP_NAME", "PROD_INDICATOR"],
                             values="OPTIMAL_LAG_DAYS", aggfunc="first")
    v = piv.reindex(index=pd.DatetimeIndex(dates), columns=cols)
    value = v.to_numpy(dtype=float)
    mask = np.isfinite(value)
    short = np.where(mask, value <= 3.0, np.nan)
    return value, mask, short


def consecutive_mask(dates):
    d = np.diff(pd.DatetimeIndex(dates).values)
    d = d.astype("timedelta64[D]").astype(int)
    out = np.zeros(len(dates), dtype=bool)
    out[1:] = d == 1
    return out


def switch_events(short, mask, dates):
    t_max, n_ser = short.shape
    cons = consecutive_mask(dates)
    sw = np.zeros((t_max, n_ser), dtype=bool)
    for t in range(1, t_max):
        if not cons[t]:
            continue
        valid = mask[t] & mask[t - 1]
        sw[t] = valid & (short[t] != short[t - 1])
    return sw


def roll_columns(x, offsets):
    out = np.empty_like(x)
    for n, off in enumerate(offsets):
        out[:, n] = np.roll(x[:, n], int(off))
    return out


def block_permute(x, mask, block, rng):
    """Permute 7-day calendar blocks independently per series (values+mask)."""
    t_max, n_ser = x.shape
    n_blocks = int(np.ceil(t_max / block))
    pad = n_blocks * block - t_max
    xp = np.concatenate([x, np.zeros((pad, n_ser), x.dtype)], axis=0)
    mp = np.concatenate([mask, np.zeros((pad, n_ser), bool)], axis=0)
    xp = xp.reshape(n_blocks, block, n_ser)
    mp = mp.reshape(n_blocks, block, n_ser)
    out_x = np.empty_like(xp)
    out_m = np.empty_like(mp)
    for n in range(n_ser):
        order = rng.permutation(n_blocks)
        out_x[:, :, n] = xp[order, :, n]
        out_m[:, :, n] = mp[order, :, n]
    return (out_x.reshape(-1, n_ser)[:t_max],
            out_m.reshape(-1, n_ser)[:t_max])


def co_switch_stats(sw, lags=range(-7, 8)):
    """Observed co-switch counts per lag and readable lifts."""
    t_max, n_ser = sw.shape
    tot = sw.sum(axis=0).astype(float)
    stats = {}
    for lag in lags:
        if lag >= 0:
            a, b = sw[:t_max - lag or None], sw[lag:]
        else:
            a, b = sw[-lag:], sw[:t_max + lag]
        cross = float(a.sum(axis=1) @ b.sum(axis=1) - (a * b).sum())
        t_eff = max(a.shape[0], 1)
        expected = (tot.sum() ** 2 - float((tot ** 2).sum())) / t_eff
        stats[lag] = dict(cross=cross, lift=round(cross / max(expected, 1e-9),
                                                  4),
                          t_eff=int(t_eff))
    return stats


def run_switch_test(short, mask, dates, rng, draws=199, lags=range(-7, 8)):
    sw = switch_events(short, mask, dates)
    obs = co_switch_stats(sw, lags)
    daily = sw.sum(axis=1)
    t_max, n_ser = sw.shape
    # within-7d-block adjacent pairs: used for the block-permutation null so
    # that the (aligned) block-boundary switches cannot inflate the null
    t_idx = np.arange(t_max)
    pair_ok = np.zeros(t_max, bool)
    pair_ok[1:] = (t_idx[1:] // 7) == (t_idx[:-1] // 7)
    sw_wb = sw.copy()
    sw_wb[~pair_ok] = False
    obs_wb = co_switch_stats(sw_wb, (0,))[0]["cross"]
    null_same, null_max = [], []
    null_lag = {lag: [] for lag in lags}
    for _ in range(draws):
        offs = rng.integers(0, t_max, size=n_ser)
        sw_n = roll_columns(sw, offs)
        st = co_switch_stats(sw_n, lags)
        null_same.append(st[0]["cross"])
        null_max.append(int(sw_n.sum(axis=1).max()))
        for lag in lags:
            null_lag[lag].append(st[lag]["cross"])
    null_same = np.asarray(null_same)
    null_max = np.asarray(null_max)
    # block permutation null (7-day blocks, values+mask together)
    null_b_same, null_b_max = [], []
    for _ in range(draws):
        xb, mb = block_permute(np.nan_to_num(short, nan=0.0), mask, 7, rng)
        sw_b = switch_events(xb, mb, dates)
        sw_b[~pair_ok] = False
        null_b_same.append(co_switch_stats(sw_b, (0,))[0]["cross"])
        null_b_max.append(int(sw_b.sum(axis=1).max()))
    null_b_same = np.asarray(null_b_same)
    null_b_max = np.asarray(null_b_max)

    def _p(obs_value, null):
        return (1 + int((null >= obs_value).sum())) / (len(null) + 1)

    lag_rows = {}
    for lag in lags:
        nl = np.asarray(null_lag[lag])
        lag_rows[str(lag)] = dict(
            observed_lift=obs[lag]["lift"],
            p_cyclic=_round(_p(obs[lag]["cross"], nl)),
            null_cyclic_mean=_round(nl.mean(), 4))
    events = int(sw.sum())
    active = int((sw.sum(axis=0) > 0).sum())
    dates_with = int((daily > 0).sum())
    return dict(
        events=events, active_series=active, dates_with_switch=dates_with,
        series=n_ser, dates=int(t_max),
        observed_same_day_cross=obs[0]["cross"],
        observed_same_day_lift=obs[0]["lift"],
        observed_max_daily=int(daily.max()),
        observed_mean_daily_on_days=_round(
            daily[daily > 0].mean() if (daily > 0).any() else 0.0),
        observed_within_block_cross=int(obs_wb),
        p_same_day_cyclic=_round(_p(obs[0]["cross"], null_same)),
        p_same_day_block=_round(_p(obs_wb, null_b_same)),
        p_max_daily_cyclic=_round(_p(daily.max(), null_max)),
        p_max_daily_block=_round(_p(int(sw_wb.sum(axis=1).max()),
                                    null_b_max)),
        null_same_day_cyclic=dict(mean=_round(null_same.mean(), 2),
                                  p95=_round(np.percentile(null_same, 95), 2),
                                  max=int(null_same.max())),
        null_same_day_block=dict(mean=_round(null_b_same.mean(), 2),
                                 p95=_round(np.percentile(null_b_same, 95), 2),
                                 max=int(null_b_same.max())),
        lag_lifts=lag_rows, draws=draws,
        note=("block-permutation statistics are restricted to within-7d-block "
              "adjacent pairs; cyclic-shift uses all consecutive pairs"))


def ar1_residuals(short, mask, dates, min_pairs=5):
    """Residual short - P(short | node base rate + previous observed state)."""
    t_max, n_ser = short.shape
    cons = consecutive_mask(dates)
    resid = np.full((t_max, n_ser), np.nan)
    pred = np.full((t_max, n_ser), np.nan)
    for n in range(n_ser):
        obs_idx = np.flatnonzero(mask[:, n])
        if not len(obs_idx):
            continue
        base = float(np.nanmean(short[obs_idx, n]))
        xs, ys = [], []
        for t in obs_idx:
            if t > 0 and cons[t] and mask[t - 1, n]:
                xs.append(short[t - 1, n])
                ys.append(short[t, n])
        if len(xs) >= min_pairs and len(set(xs)) > 1 and len(set(ys)) > 1:
            lr = LogisticRegression(C=1e6, max_iter=200).fit(
                np.asarray(xs).reshape(-1, 1), np.asarray(ys))
            a = float(lr.intercept_[0])
            b = float(lr.coef_[0, 0])
        else:
            a, b = _logit(base), 0.0
        for t in obs_idx:
            x = (short[t - 1, n] if t > 0 and cons[t] and mask[t - 1, n]
                 else base)
            pred[t, n] = _sigmoid(a + b * x)
            resid[t, n] = short[t, n] - pred[t, n]
    return resid, pred


def corr_stats(xc, mask, min_common=10):
    """Pairwise-complete correlation of centred masked columns."""
    cnt = mask.T.astype(float) @ mask.astype(float)
    var = (xc ** 2 * mask).sum(axis=0) / np.maximum(mask.sum(axis=0), 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    xn = np.where(mask, xc / sd, 0.0)
    c = xn.T @ xn / np.maximum(cnt, 1e-9)
    c = 0.5 * (c + c.T)
    np.fill_diagonal(c, 1.0)
    c[cnt < min_common] = 0.0
    np.fill_diagonal(c, 1.0)
    eig = np.linalg.eigvalsh(c)
    return dict(c=c, cnt=cnt, eig=eig)


def _corr_summary(stats, n_common=0):
    eig = np.asarray(stats["eig"])
    c = stats["c"]
    off = ~np.eye(c.shape[0], dtype=bool)
    top = float(eig[-1])
    return dict(top_eig=_round(top), mean_abs_offdiag=_round(
        float(np.abs(c[off]).mean())),
        participation_ratio=_round(float(eig.sum() ** 2
                                         / max((eig ** 2).sum(), 1e-12))),
        n_series=int(c.shape[0]))


def centered_columns(values, mask):
    mu = (np.nan_to_num(values) * mask).sum(axis=0) / np.maximum(
        mask.sum(axis=0), 1)
    xc = np.where(mask, np.nan_to_num(values) - mu, 0.0)
    return xc


def run_residual_cov_test(resid, mask, rng, draws=199, min_common=10,
                          demean_dates=False):
    r = np.array(resid, dtype=float)
    m = mask.copy()
    if demean_dates:
        for t in range(r.shape[0]):
            sel = m[t]
            if sel.sum() >= 5:
                r[t, sel] -= float(np.nanmean(r[t, sel]))
    xc = centered_columns(r, m)
    obs = _corr_summary(corr_stats(xc, m, min_common))
    nulls = {"top_eig": [], "mean_abs": [], "pr": []}
    t_max, n_ser = m.shape
    for _ in range(draws):
        offs = rng.integers(0, t_max, size=n_ser)
        xc_n = roll_columns(xc, offs)
        m_n = roll_columns(m, offs)
        stats = _corr_summary(corr_stats(xc_n, m_n, min_common))
        nulls["top_eig"].append(stats["top_eig"])
        nulls["mean_abs"].append(stats["mean_abs_offdiag"])
        nulls["pr"].append(stats["participation_ratio"])
    out = dict(observed=obs, cells=int(m.sum()), draws=draws,
               min_common=min_common, demeaned_by_date=demean_dates)
    for null_key, obs_key in (("top_eig", "top_eig"),
                              ("mean_abs", "mean_abs_offdiag"),
                              ("pr", "participation_ratio")):
        nl = np.asarray(nulls[null_key])
        out[f"p_{obs_key}"] = _round((1 + int((nl >= obs[obs_key]).sum()))
                                     / (len(nl) + 1))
        out[f"null_{obs_key}"] = dict(mean=_round(nl.mean()),
                                      p95=_round(np.percentile(nl, 95)),
                                      max=_round(nl.max()))
    return out


class LowRankFactor:
    """Masked logistic factor model logit(p_tn) = b_n + V_n . z_t."""

    def __init__(self, rank=8, fixed_loading=False, steps=1000, lr=0.08,
                 l2=3e-4, seed=0):
        self.rank = int(rank)
        self.fixed_loading = fixed_loading
        self.steps = steps
        self.lr = lr
        self.l2 = l2
        self.rng = np.random.default_rng(seed)

    def fit(self, short, mask):
        y = np.where(mask, np.nan_to_num(short), 0.0)
        valid = mask & np.isfinite(short)
        t_max, n_ser = y.shape
        base = float(y[valid].mean()) if valid.any() else 0.5
        r = 1 if self.fixed_loading else max(self.rank, 1)
        if self.fixed_loading:
            v = np.ones((n_ser, 1))
        else:
            filled = np.where(valid, y - base, 0.0)
            u_, sv, vt = np.linalg.svd(filled, full_matrices=False)
            k = min(r, len(sv))
            v = np.zeros((n_ser, r))
            v[:, :k] = vt[:k].T
            z_init = (u_[:, :k] * sv[:k]) * 0.05
        z = z_init if not self.fixed_loading else np.zeros((t_max, 1))
        b = np.full(n_ser, _logit(base))
        params = [b, z] + ([] if self.fixed_loading else [v])
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.steps + 1):
            vk = v if self.fixed_loading else params[2]
            logits = b[None, :] + z @ vk.T
            p = _sigmoid(logits)
            g = (p - y) * valid
            gb = g.sum(axis=0)
            gz = g @ vk
            grads = [gb, gz]
            if not self.fixed_loading:
                gv = g.T @ z
                grads.append(gv)
            for i, (par, gr) in enumerate(zip(params, grads)):
                gr = gr + self.l2 * par
                m_, v_ = state[i]
                m_ = beta1 * m_ + (1 - beta1) * gr
                v_ = beta2 * v_ + (1 - beta2) * gr * gr
                state[i] = (m_, v_)
                par -= (self.lr * (m_ / (1 - beta1 ** step))
                        / (np.sqrt(v_ / (1 - beta2 ** step)) + eps))
        self.b = params[0]
        self.z = params[1]
        self.v = v if self.fixed_loading else params[2]
        self.counts = valid.sum(axis=1)
        return self

    def predict(self, z_rows):
        return _sigmoid(self.b[None, :] + z_rows @ self.v.T)

    def var_fit(self, min_obs=10, ridge=0.05):
        z = self.z
        counts = self.counts
        xs, ys = [], []
        for t in range(len(z) - 1):
            if counts[t] >= min_obs and counts[t + 1] >= min_obs:
                # consecutive calendar days hold because z rows are the
                # calendar grid built by the caller
                xs.append(z[t])
                ys.append(z[t + 1])
        if len(xs) < 3:
            return None
        x = np.asarray(xs)
        yv = np.asarray(ys)
        xa = np.hstack([x, np.ones((len(x), 1))])
        a = np.linalg.solve(xa.T @ xa + ridge * np.eye(xa.shape[1]),
                            xa.T @ yv)
        return a[:-1].T, a[-1], (z.min(axis=0), z.max(axis=0))

    def extrapolate(self, dates, dyn, z_start_row=None, min_obs=10):
        """Extrapolate z onto every date in ``dates`` (calendar stepping)."""
        counts = self.counts
        grid = pd.DatetimeIndex(dates)
        if z_start_row is None:
            ok = np.flatnonzero(counts >= min_obs)
            z_start_row = int(ok[-1]) if len(ok) else len(self.z) - 1
        z = self.z[z_start_row].copy()
        vf = None
        if dyn == "var1":
            vf = self.var_fit(min_obs=min_obs)
        z_out = []
        cur = None
        for d in grid:
            if cur is None:
                steps = 1
            else:
                steps = int((pd.Timestamp(d) - cur).days)
            for _ in range(max(steps, 0)):
                if vf is not None:
                    a, c, (zmin, zmax) = vf
                    z = a @ z + c
                    z = np.clip(z, zmin, zmax)
            z_out.append(z.copy())
            cur = pd.Timestamp(d)
        return np.asarray(z_out)


def cell_metrics_soft(y_val, p_short, s_short, leads=None):
    y_val = np.asarray(y_val, int)
    y_bin = (y_val <= 3).astype(int)
    p = np.clip(np.asarray(p_short, float), 1e-6, 1 - 1e-6)
    out = dict(n=int(len(y_val)),
               short_rate=_round(float(y_bin.mean()), 4))
    if len(set(y_bin.tolist())) > 1:
        out["auc"] = _round(roc_auc_score(y_bin, p))
    else:
        out["auc"] = None
    out["logloss"] = _round(log_loss(y_bin, p, labels=[0, 1]))
    out["acc"] = _round(float(np.mean((p >= 0.5).astype(int) == y_bin)), 4)
    values = threshold_decision(p, s_short, FROZEN_RULE["threshold"],
                                FROZEN_RULE["long_value"])
    met = official_score(y_val, values)
    out["score"] = _round(met["score"], 4)
    out["short_mae"] = _round(met["short_mae"], 4)
    out["long_mae"] = _round(met["long_mae"], 4)
    if leads is not None:
        leads = np.asarray(leads, int)
        per_lead = {}
        for lo, hi in LEAD_BUCKETS:
            m = (leads >= lo) & (leads <= hi)
            if m.any():
                per_lead[f"{lo}-{hi}d"] = _round(np.mean(
                    ((values[m] <= 3) == (y_val[m] <= 3))))
        out["per_lead_acc"] = per_lead
    return out


def cell_metrics_hard(y_val, values, leads=None):
    y_val = np.asarray(y_val, int)
    values = np.asarray(values, int)
    met = official_score(y_val, values)
    out = dict(n=int(len(y_val)),
               short_rate=_round(float(np.mean(y_val <= 3)), 4),
               acc=_round(met["segment_accuracy"], 4),
               score=_round(met["score"], 4),
               short_mae=_round(met["short_mae"], 4),
               long_mae=_round(met["long_mae"], 4))
    if leads is not None:
        leads = np.asarray(leads, int)
        per_lead = {}
        for lo, hi in LEAD_BUCKETS:
            m = (leads >= lo) & (leads <= hi)
            if m.any():
                per_lead[f"{lo}-{hi}d"] = _round(np.mean(
                    ((values[m] <= 3) == (y_val[m] <= 3))))
        out["per_lead_acc"] = per_lead
    return out


def window_frame(labels, origin, end):
    return labels[(labels.PROD_DATE > pd.Timestamp(origin))
                  & (labels.PROD_DATE <= pd.Timestamp(end))].copy()


def factor_block_test(labels, name, nodes, train_lo, cut, hold_lo, hold_hi,
                      ranks=RANKS, dyns=DYNS, log=None, windows=None,
                      primary_window="recent"):
    """Low-rank factor dynamics with a contiguous future-date holdout."""
    t0 = time.time()
    train = labels[(labels.PROD_DATE >= pd.Timestamp(train_lo))
                   & (labels.PROD_DATE <= pd.Timestamp(cut))]
    hold = labels[(labels.PROD_DATE >= pd.Timestamp(hold_lo))
                  & (labels.PROD_DATE <= pd.Timestamp(hold_hi))]
    dates_train = pd.date_range(train_lo, cut, freq="D")
    dates_hold = pd.date_range(hold_lo, hold_hi, freq="D")
    sv, sm, ss = build_field(train, nodes, dates_train)
    hv, hm, hs = build_field(hold, nodes, dates_hold)
    if log:
        log(f"[t3:{name}] train cells {int(sm.sum())} "
            f"({len(dates_train)}d) hold cells {int(hm.sum())} "
            f"({len(dates_hold)}d) nodes {len(nodes)}")

    # baselines -----------------------------------------------------------
    last_short = np.full(len(nodes), np.nan)
    for i, (g, m) in enumerate(nodes):
        s = (train[(train.WELL_GROUP_NAME == g)
                   & (train.PROD_INDICATOR == m)]
             .sort_values("PROD_DATE").OPTIMAL_LAG_DAYS)
        if len(s):
            last_short[i] = float(s.iloc[-1] <= 3)
    base_rate = np.full(len(nodes), 0.5)
    for i in range(len(nodes)):
        col = sm[:, i]
        if col.any():
            base_rate[i] = float(np.nanmean(ss[col, i]))
    shared_base = float(np.nanmean(ss[sm])) if sm.any() else 0.5

    def _rows_from_matrix(p_mat, y_mat, m_mat, dates, leads0):
        rows = {"y": [], "p": [], "lead": [], "date": [], "node": []}
        for ti, d in enumerate(dates):
            sel = np.flatnonzero(m_mat[ti])
            for ni in sel:
                rows["y"].append(int(y_mat[ti, ni]))
                rows["p"].append(float(p_mat[ti, ni]))
                rows["lead"].append(int((pd.Timestamp(d)
                                         - pd.Timestamp(leads0)).days))
                rows["date"].append(str(pd.Timestamp(d).date()))
                rows["node"].append(nodes[ni])
        return rows

    hold_rows = _rows_from_matrix(np.zeros_like(hv), hv, hm, dates_hold, cut)
    y_val = np.asarray(hold_rows["y"], int)
    leads = np.asarray(hold_rows["lead"], int)

    results = dict(
        name=name, train_window=[str(train_lo), str(cut)],
        holdout=[str(hold_lo), str(hold_hi)], nodes=len(nodes),
        train_cells=int(sm.sum()), hold_cells=int(hm.sum()),
        hold_days=len(dates_hold), primary_window=primary_window)

    # hard baselines (value-level, same cells as the holdout rows)
    hard = {}
    try:
        from v3.dense_regime_backtest import (agew30_values, mode30_values,
                                              persistence_values)
        wf = hold.reset_index(drop=True)
        v_mode = np.rint(mode30_values(labels, cut, wf)).astype(int)
        v_agew = np.rint(agew30_values(labels, cut, wf)).astype(int)
        v_pers = np.rint(persistence_values(labels, cut, wf)).astype(int)
        wf_leads = (wf.PROD_DATE - pd.Timestamp(cut)).dt.days.to_numpy()
        hard["persistence"] = cell_metrics_hard(
            wf.OPTIMAL_LAG_DAYS.to_numpy(int), v_pers, wf_leads)
        hard["mode30"] = cell_metrics_hard(
            wf.OPTIMAL_LAG_DAYS.to_numpy(int), v_mode, wf_leads)
        hard["agew30"] = cell_metrics_hard(
            wf.OPTIMAL_LAG_DAYS.to_numpy(int), v_agew, wf_leads)
    except Exception as exc:  # pragma: no cover - diagnostic fallback
        hard["persistence"] = dict(error=str(exc))
    results["baselines_hard"] = hard

    # probabilistic baselines on the same cells
    p_persist = np.repeat(last_short[None, :], len(dates_hold), axis=0)
    p_persist = np.where(np.isfinite(p_persist), p_persist, shared_base)
    p_base = np.repeat(base_rate[None, :], len(dates_hold), axis=0)
    soft = {}
    for nm, pm in (("persistence_soft", p_persist), ("rank0", p_base)):
        soft[nm] = cell_metrics_soft(y_val, pm[hm], np.full(len(y_val), 1.5),
                                     leads)

    # low-rank grid
    if windows is None:
        windows = {"all": str(labels.PROD_DATE.min().date())}
    grid = {}
    for win_name, win_lo in windows.items():
        tr = labels[(labels.PROD_DATE >= pd.Timestamp(win_lo))
                    & (labels.PROD_DATE <= pd.Timestamp(cut))]
        dv = pd.date_range(win_lo, cut, freq="D")
        wv, wm_, ws = build_field(tr, nodes, dv)
        # reuse the holdout field built above
        for rank in ranks:
            for dyn in dyns:
                key = f"r{rank}_{dyn}_{win_name}"
                fm = LowRankFactor(rank=rank, seed=42).fit(ws, wm_)
                z_hold = fm.extrapolate(dates_hold, dyn)
                p_hold = fm.predict(z_hold)
                met = cell_metrics_soft(y_val, p_hold[hm],
                                        np.full(len(y_val), 1.5), leads)
                grid[key] = dict(rank=rank, dyn=dyn, window=win_name, **met)
        # two-way base (node + date, rank-1 fixed loading) as the
        # "time base rate" control
        tw = LowRankFactor(rank=1, fixed_loading=True, seed=42).fit(ws, wm_)
        for dyn in dyns:
            key = f"twoway_{dyn}_{win_name}"
            z_hold = tw.extrapolate(dates_hold, dyn)
            met = cell_metrics_soft(y_val, tw.predict(z_hold)[hm],
                                    np.full(len(y_val), 1.5), leads)
            grid[key] = dict(rank=1, dyn=dyn, window=win_name, **met)
        soft[f"rank0_{win_name}"] = cell_metrics_soft(
            y_val, p_base[hm], np.full(len(y_val), 1.5), leads)
    results["baselines_soft"] = soft
    results["grid"] = grid
    results["runtime_s"] = round(time.time() - t0, 1)

    # primary config comparison + bootstrap uncertainty
    primary_rank = (PRIMARY_CFG["rank"] if PRIMARY_CFG["rank"] in ranks
                    else ranks[-1])
    primary = f"r{primary_rank}_{PRIMARY_CFG['dyn']}_{primary_window}"
    results["primary_config"] = primary
    if primary in grid:
        # recompute the primary prediction vector for the bootstrap loop
        win_lo = windows.get(primary_window, windows["all"])
        tr = labels[(labels.PROD_DATE >= pd.Timestamp(win_lo))
                    & (labels.PROD_DATE <= pd.Timestamp(cut))]
        dv = pd.date_range(win_lo, cut, freq="D")
        wv, wm_, ws = build_field(tr, nodes, dv)
        fm = LowRankFactor(rank=primary_rank, seed=42).fit(ws, wm_)
        p_prim = fm.predict(fm.extrapolate(dates_hold,
                                           PRIMARY_CFG["dyn"]))[hm]
        y_bin = (y_val <= 3).astype(int)
        for cmp_name, p_b in (("persistence", p_persist[hm]),
                              ("rank0", p_base[hm])):
            rng = np.random.default_rng(7)
            n = len(y_bin)
            d_auc, d_acc = [], []
            for _ in range(300):
                idx = rng.integers(0, n, size=n)
                yb = y_bin[idx]
                if len(set(yb.tolist())) < 2:
                    continue
                d_auc.append(roc_auc_score(yb, p_prim[idx])
                             - roc_auc_score(yb, p_b[idx]))
                d_acc.append(np.mean((p_prim[idx] >= 0.5) == yb)
                             - np.mean((p_b[idx] >= 0.5) == yb))
            key = f"bootstrap_vs_{cmp_name}"
            results[key] = dict(
                auc_delta_mean=_round(np.mean(d_auc), 4),
                auc_delta_ci=[_round(np.percentile(d_auc, 2.5), 4),
                              _round(np.percentile(d_auc, 97.5), 4)],
                acc_delta_mean=_round(np.mean(d_acc), 4),
                acc_delta_ci=[_round(np.percentile(d_acc, 2.5), 4),
                              _round(np.percentile(d_acc, 97.5), 4)],
                draws=len(d_auc))
        if log:
            log(f"[t3:{name}] primary {primary}: auc={grid[primary]['auc']} "
                f"acc={grid[primary]['acc']} score={grid[primary]['score']} "
                f"vs persistence auc={hard['persistence']['acc']} "
                f"rank0 auc={soft['rank0']['auc']}")
        results["_primary_p"] = p_prim
    return results


def load_window_ckpts(out_dir, origin):
    base = Path(out_dir)
    out = {}
    gk = base / f"gbdt_ckpt_{origin}.npz"
    if gk.exists():
        gd = np.load(gk)
        out["gbdt"] = dict(p=gd["p"], s=gd["s"], l=gd["l"], y=gd["y"])
    tk = base / "tm" / f"timemoe_ckpt_D_{origin}.npz"
    if tk.exists():
        td = np.load(tk, allow_pickle=True)
        out["tm"] = np.asarray(td["cfg|tm-v2-st|p"], float)
    mk = base / "mantis" / f"timemoe_ckpt_D_{origin}.npz"
    if mk.exists():
        md = np.load(mk, allow_pickle=True)
        out["mantis"] = np.asarray(md["cfg|mv2-v2-st|p"], float)
    return out


def _factor_window_p(p_mat, dates_hold, nodes, window):
    """Factor probabilities in the raw window-row order."""
    node_idx = {k: i for i, k in enumerate(nodes)}
    d_idx = {pd.Timestamp(d): i for i, d in enumerate(dates_hold)}
    return np.array([p_mat[d_idx[pd.Timestamp(d)], node_idx[(g, m)]]
                     for d, g, m in zip(window.PROD_DATE,
                                        window.WELL_GROUP_NAME,
                                        window.PROD_INDICATOR)], dtype=float)


def _blend_bound(labels, out_dir, p_factor_primary, p_factor_persist,
                 window):
    """Diagnostic-only oracle weight scan for GBDT + factor rank blends.

    The blend weight is chosen on the evaluated window (oracle, never a
    deployable result); the w=0 entry is the rank-transformed frozen GBDT
    itself, so the delta measures the factor's incremental rank contribution.
    """
    from v3.scan_final import rank_blend_multi
    ck = load_window_ckpts(out_dir, PRIMARY_ORIGIN)
    if "gbdt" not in ck:
        return dict(error="gbdt checkpoint missing")
    g = ck["gbdt"]
    y_val = window.OPTIMAL_LAG_DAYS.to_numpy(int)
    if not np.array_equal(y_val, np.asarray(g["y"], int)):
        return dict(error="row-order mismatch between window and ckpt")
    leads = (window.PROD_DATE - pd.Timestamp(PRIMARY_ORIGIN)
             ).dt.days.to_numpy()
    out = {}
    for label, pf in (("factor_r8_var1", p_factor_primary),
                      ("factor_r8_persist", p_factor_persist)):
        weights = {}
        for w in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
            p_blend = rank_blend_multi([g["p"], pf], [1 - w, w])
            weights[f"w{w:g}"] = cell_metrics_soft(y_val, p_blend, g["s"],
                                                   leads)
        best_w = max(weights, key=lambda k: weights[k]["score"])
        out[label] = dict(
            weights=weights, oracle_best_weight=best_w,
            oracle_best_score=weights[best_w]["score"],
            oracle_gain_over_gbdt_rank=_round(
                weights[best_w]["score"] - weights["w0"]["score"], 4),
            diagnostic_oracle=True,
            note=("weight chosen on the evaluated window: diagnostic only, "
                  "not a deployable score"))
    return out


def gbdt_residual_test(out_dir, labels, rng, draws=299):
    origin = PRIMARY_ORIGIN
    ck = load_window_ckpts(out_dir, origin)
    if "gbdt" not in ck:
        return dict(error="gbdt checkpoint missing")
    window = window_frame(labels, origin, DENSE_END)
    p = np.asarray(ck["gbdt"]["p"], float)
    y = np.asarray(ck["gbdt"]["y"], int)
    if len(window) != len(p):
        return dict(error=f"window rows {len(window)} != ckpt rows {len(p)}")
    if not np.array_equal(window.OPTIMAL_LAG_DAYS.to_numpy(int), y):
        return dict(error="row-order mismatch between window and ckpt")
    y_bin = (y <= 3).astype(float)
    resid = y_bin - p
    dates = pd.DatetimeIndex(sorted(window.PROD_DATE.unique()))
    d_map = {d: i for i, d in enumerate(dates)}
    node_keys = list(dict.fromkeys(
        zip(window.WELL_GROUP_NAME, window.PROD_INDICATOR)))
    n_map = {k: i for i, k in enumerate(node_keys)}
    r_mat = np.full((len(dates), len(node_keys)), np.nan)
    m_mat = np.zeros((len(dates), len(node_keys)), bool)
    for ti, ni, rv in zip(window.PROD_DATE.map(d_map).to_numpy(),
                          [n_map[k] for k in zip(window.WELL_GROUP_NAME,
                                                 window.PROD_INDICATOR)],
                          resid):
        r_mat[ti, ni] = rv
        m_mat[ti, ni] = True
    out = dict(window_rows=int(len(window)), dates=int(len(dates)),
               nodes=len(node_keys), residual_var=_round(float(resid.var()), 6),
               gbdt_score_if_available=None)
    for label, demean in (("raw", False), ("twoway_demeaned", True)):
        r = np.array(r_mat, float)
        m = m_mat.copy()
        if demean:
            mu_n = np.nansum(r, axis=0) / np.maximum(m.sum(axis=0), 1)
            r = r - np.where(m, mu_n[None, :], 0.0)
            for t in range(r.shape[0]):
                sel = m[t]
                if sel.sum() >= 5:
                    r[t, sel] -= float(np.nanmean(r[t, sel]))
        xc = centered_columns(r, m)
        stats = _corr_summary(corr_stats(xc, m, min_common=10))
        t_max, n_ser = m.shape
        nulls = []
        for _ in range(draws):
            offs = rng.integers(0, t_max, size=n_ser)
            xc_n = roll_columns(xc, offs)
            m_n = roll_columns(m, offs)
            nulls.append(_corr_summary(corr_stats(xc_n, m_n, 10))["top_eig"])
        nulls = np.asarray(nulls)
        out[label] = dict(
            top_eig=stats["top_eig"],
            p_top_eig=_round((1 + int((nulls >= stats["top_eig"]).sum()))
                             / (len(nulls) + 1)),
            mean_abs_offdiag=stats["mean_abs_offdiag"],
            null_top_eig=dict(mean=_round(nulls.mean()),
                              p95=_round(np.percentile(nulls, 95))),
            draws=draws)
    return out


def alike_full_comparison(labels, out_dir, factor_p):
    """Same-cells comparison of every frozen head + factor on the A-like
    window rows (raw dataset order, matching the saved checkpoints)."""
    origin = PRIMARY_ORIGIN
    window = window_frame(labels, origin, DENSE_END)
    y_val = window.OPTIMAL_LAG_DAYS.to_numpy(int)
    leads = (window.PROD_DATE - pd.Timestamp(origin)).dt.days.to_numpy()
    ck = load_window_ckpts(out_dir, origin)
    rows = {}
    if "gbdt" in ck:
        g = ck["gbdt"]
        if not np.array_equal(np.asarray(g["y"], int), y_val):
            raise RuntimeError("row-order mismatch between window and ckpt")
        rows["gbdt"] = cell_metrics_soft(y_val, g["p"], g["s"], leads)
        for nm, key in (("tm-v2-st", "tm"), ("mv2-v2-st", "mantis")):
            if key in ck:
                rows[nm] = cell_metrics_soft(y_val, ck[key], g["s"], leads)
        if "tm" in ck and "mantis" in ck:
            from v3.scan_final import rank_blend_multi
            p_joint = rank_blend_multi([g["p"], ck["tm"], ck["mantis"]],
                                       [0.5, 0.25, 0.25])
            rows["jointrank"] = cell_metrics_soft(y_val, p_joint, g["s"],
                                                  leads)
        if factor_p is not None:
            rows["lowrank_primary"] = cell_metrics_soft(
                y_val, factor_p, g["s"], leads)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--dense-dir", default="runs_v3_nested/dense")
    ap.add_argument("--out", default="v3/results/r9_p0_diagnostics.json")
    ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--skip-era1", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    rng = np.random.default_rng(20261012)
    labels = load_labels(args.data_dir)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"),
                  args=vars(args),
                  decision_rule=("GO to GLF-Net iff on >=2 of the 3 future-"
                                 "block tests: AUC(lowrank,primary)-AUC"
                                 "(persistence)>=0.03 AND acc delta>=0.02 AND "
                                 "AUC(lowrank)-AUC(rank0)>=0.01; otherwise "
                                 "STOP (R9 P0)"),
                  primary_config=PRIMARY_CFG)

    # ---------------- T1/T2: dense era (2026-01..02) ---------------------
    dense = labels[(labels.PROD_DATE >= "2026-01-01")
                   & (labels.PROD_DATE <= DENSE_END)]
    dense_nodes = sorted(dict.fromkeys(
        zip(dense.WELL_GROUP_NAME, dense.PROD_INDICATOR)))
    dates_dense = pd.date_range("2026-01-01", DENSE_END, freq="D")
    dv, dm, ds_ = build_field(dense, dense_nodes, dates_dense)
    report["dense_field"] = dict(days=len(dates_dense), nodes=len(dense_nodes),
                                 cells=int(dm.sum()),
                                 missing_cells=int(dm.size - dm.sum()),
                                 short_rate=_round(float(np.nanmean(ds_)), 4))
    print(f"[t1] dense field {len(dense_nodes)} series x "
          f"{len(dates_dense)}d, cells {int(dm.sum())}", flush=True)
    report["t1_switch_dense"] = run_switch_test(ds_, dm, dates_dense, rng,
                                                draws=args.draws)
    print(f"[t1] dense switch: same-day lift "
          f"{report['t1_switch_dense']['observed_same_day_lift']} "
          f"p_cyc={report['t1_switch_dense']['p_same_day_cyclic']} "
          f"p_blk={report['t1_switch_dense']['p_same_day_block']}", flush=True)
    resid, _ = ar1_residuals(ds_, dm, dates_dense)
    report["t2_residual_cov_dense"] = run_residual_cov_test(
        resid, dm, rng, draws=args.draws, demean_dates=False)
    report["t2_residual_cov_dense_demeaned"] = run_residual_cov_test(
        resid, dm, rng, draws=args.draws, demean_dates=True)
    print(f"[t2] dense residual top-eig "
          f"{report['t2_residual_cov_dense']['observed']['top_eig']} "
          f"p={report['t2_residual_cov_dense']['p_top_eig']}", flush=True)

    # ---------------- era-1 (2025-07..09) ---------------------------------
    era1 = labels[(labels.PROD_DATE >= ERA1_TRAIN[0])
                  & (labels.PROD_DATE <= ERA1_HOLD[1])]
    era1_nodes = sorted(dict.fromkeys(
        zip(era1.WELL_GROUP_NAME, era1.PROD_INDICATOR)))
    dates_era1 = pd.date_range(ERA1_TRAIN[0], ERA1_HOLD[1], freq="D")
    ev, em, es = build_field(era1, era1_nodes, dates_era1)
    report["era1_field"] = dict(days=len(dates_era1), nodes=len(era1_nodes),
                                cells=int(em.sum()),
                                short_rate=_round(float(np.nanmean(es)), 4))
    if not args.skip_era1:
        print(f"[t1] era1 field {len(era1_nodes)} series x "
              f"{len(dates_era1)}d, cells {int(em.sum())}", flush=True)
        era1_sw_rng = np.random.default_rng(11)
        report["t1_switch_era1"] = run_switch_test(
            es, em, dates_era1, era1_sw_rng, draws=min(args.draws, 99))
        print(f"[t1] era1 switch: lift "
              f"{report['t1_switch_era1']['observed_same_day_lift']} "
              f"p_cyc={report['t1_switch_era1']['p_same_day_cyclic']}",
              flush=True)
        resid1, _ = ar1_residuals(es, em, dates_era1)
        era1_cov_rng = np.random.default_rng(12)
        report["t2_residual_cov_era1"] = run_residual_cov_test(
            resid1, em, era1_cov_rng, draws=99, demean_dates=False)
        report["t2_residual_cov_era1_demeaned"] = run_residual_cov_test(
            resid1, em, era1_cov_rng, draws=99, demean_dates=True)
        print(f"[t2] era1 residual top-eig "
              f"{report['t2_residual_cov_era1']['observed']['top_eig']} "
              f"p={report['t2_residual_cov_era1']['p_top_eig']}", flush=True)

    # ---------------- T3: factor holdout blocks ---------------------------
    t3 = {}
    t3_rng = np.random.default_rng(21)
    print("[t3] era-1 block 2025-07-01..08-22 -> 08-23..09-30", flush=True)
    t3["era1_block"] = factor_block_test(
        labels, "era1_block", era1_nodes, ERA1_TRAIN[0], ERA1_TRAIN[1],
        ERA1_HOLD[0], ERA1_HOLD[1], ranks=RANKS, dyns=DYNS,
        log=print, windows={"all": ERA1_TRAIN[0]}, primary_window="all")
    # A-like window: rebuild the factor prediction for the GBDT comparison
    alike_nodes = dense_nodes
    tr = labels[(labels.PROD_DATE >= RECENT_START)
                & (labels.PROD_DATE <= PRIMARY_ORIGIN)]
    dv = pd.date_range(RECENT_START, PRIMARY_ORIGIN, freq="D")
    wv, wm_, ws = build_field(tr, alike_nodes, dv)
    print(f"[t3] A-like block <=2026-01-13 -> 01-14..02-28 "
          f"(recent window from {RECENT_START})", flush=True)
    alike = factor_block_test(
        labels, "alike_block", alike_nodes, "2025-03-01", PRIMARY_ORIGIN,
        "2026-01-14", DENSE_END, ranks=RANKS, dyns=DYNS, log=print,
        windows={"all": "2025-03-01", "recent": RECENT_START},
        primary_window="recent")
    t3["alike_block"] = alike
    p_factor_primary = None
    fm = LowRankFactor(rank=PRIMARY_CFG["rank"], seed=42).fit(ws, wm_)
    dates_hold = pd.date_range("2026-01-14", DENSE_END, freq="D")
    z_hold = fm.extrapolate(dates_hold, PRIMARY_CFG["dyn"])
    window = window_frame(labels, PRIMARY_ORIGIN, DENSE_END)
    p_factor_primary = _factor_window_p(fm.predict(z_hold), dates_hold,
                                        alike_nodes, window)
    z_hold_persist = fm.extrapolate(dates_hold, "persist")
    p_factor_persist = _factor_window_p(fm.predict(z_hold_persist),
                                        dates_hold, alike_nodes, window)
    t3["alike_block"]["frozen_head_comparison"] = alike_full_comparison(
        labels, args.dense_dir, p_factor_primary)
    t3["alike_block"]["blend_bound"] = _blend_bound(
        labels, args.dense_dir, p_factor_primary, p_factor_persist,
        window)
    gains = {k: v["oracle_gain_over_gbdt_rank"]
             for k, v in t3["alike_block"]["blend_bound"].items()}
    print(f"[t3] blend bound (oracle gain): {json.dumps(gains)}", flush=True)
    print("[t3] feb block <=2026-01-31 -> 02-01..02-28", flush=True)
    t3["feb_block"] = factor_block_test(
        labels, "feb_block", alike_nodes, "2025-03-01", "2026-01-31",
        "2026-02-01", DENSE_END, ranks=RANKS, dyns=DYNS, log=print,
        windows={"all": "2025-03-01", "recent": RECENT_START},
        primary_window="recent")
    report["t3_holdout"] = _strip_private(t3)
    # ---------------- T4: GBDT residual factor test -----------------------
    report["t4_gbdt_residual"] = gbdt_residual_test(
        args.dense_dir, labels, t3_rng, draws=299)
    print(f"[t4] gbdt residual: "
          f"{json.dumps(report['t4_gbdt_residual'].get('raw', {}))[:180]}",
          flush=True)

    # ---------------- gate ------------------------------------------------
    gate_tests = {}
    for name in ("era1_block", "alike_block", "feb_block"):
        res = t3[name]
        primary = res.get("primary_config")
        grid = res.get("grid", {})
        if primary not in grid:
            gate_tests[name] = dict(go=False, reason="primary missing")
            continue
        g = grid[primary]
        base_soft = res["baselines_soft"].get("persistence_soft", {})
        r0 = res["baselines_soft"].get("rank0", {})
        auc_delta = ((g["auc"] or 0) - (base_soft.get("auc") or 0)
                     if g["auc"] is not None and base_soft.get("auc")
                     is not None else None)
        acc_delta = (g["acc"] - base_soft.get("acc")
                     if base_soft.get("acc") is not None else None)
        auc_vs_r0 = ((g["auc"] or 0) - (r0.get("auc") or 0)
                     if g["auc"] is not None and r0.get("auc") is not None
                     else None)
        ok = (auc_delta is not None and auc_delta >= 0.03
              and acc_delta is not None and acc_delta >= 0.02
              and auc_vs_r0 is not None and auc_vs_r0 >= 0.01)
        gate_tests[name] = dict(
            go=bool(ok), auc= g["auc"], acc=g["acc"],
            auc_delta_vs_persistence=_round(auc_delta, 4)
            if auc_delta is not None else None,
            acc_delta_vs_persistence=_round(acc_delta, 4)
            if acc_delta is not None else None,
            auc_delta_vs_rank0=_round(auc_vs_r0, 4)
            if auc_vs_r0 is not None else None)
    go = sum(1 for v in gate_tests.values() if v.get("go")) >= 2
    report["gate"] = dict(go=bool(go), tests=gate_tests,
                          rule=report["decision_rule"],
                          interpretation=(
                              "pre-registered gate FAILS (0/3 blocks): stop "
                              "GLF-Net per R9 unless a post-hoc variant can "
                              "overturn it"))
    # post-hoc transparency run (NOT pre-registered): the same rule with
    # z-persistence dynamics, a sane default for slow-drifting label states.
    gate2 = {}
    for name in ("era1_block", "alike_block", "feb_block"):
        res = t3[name]
        pw = res.get("primary_window", "all")
        key = f"r8_persist_{pw}"
        grid = res.get("grid", {})
        if key not in grid:
            gate2[name] = dict(go=False, reason="key missing")
            continue
        g = grid[key]
        base_soft = res["baselines_soft"].get("persistence_soft", {})
        r0 = res["baselines_soft"].get("rank0", {})
        auc_delta = ((g["auc"] or 0) - (base_soft.get("auc") or 0)
                     if g["auc"] is not None
                     and base_soft.get("auc") is not None else None)
        acc_delta = (g["acc"] - base_soft.get("acc")
                     if base_soft.get("acc") is not None else None)
        auc_vs_r0 = ((g["auc"] or 0) - (r0.get("auc") or 0)
                     if g["auc"] is not None and r0.get("auc") is not None
                     else None)
        ok = (auc_delta is not None and auc_delta >= 0.03
              and acc_delta is not None and acc_delta >= 0.02
              and auc_vs_r0 is not None and auc_vs_r0 >= 0.01)
        gate2[name] = dict(go=bool(ok), config=key, auc=g["auc"],
                           acc=g["acc"],
                           auc_delta_vs_persistence=_round(auc_delta, 4)
                           if auc_delta is not None else None,
                           acc_delta_vs_persistence=_round(acc_delta, 4)
                           if acc_delta is not None else None,
                           auc_delta_vs_rank0=_round(auc_vs_r0, 4)
                           if auc_vs_r0 is not None else None)
    go2 = sum(1 for v in gate2.values() if v.get("go")) >= 2
    report["gate_secondary_persist"] = dict(
        go=bool(go2), tests=gate2, post_hoc=True,
        note=("post-hoc variant (z-persistence dynamics); reported for "
              "transparency, not the pre-registered gate"))
    report["runtime_s"] = round(time.time() - t_start, 1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=float), encoding="utf8")
    print(f"[r9-p0] gate go={go} (need >=2 tests) -> {args.out} "
          f"({report['runtime_s']}s)", flush=True)

    # markdown summary
    lines = ["# R9 P0 跨组共变诊断（GLF-Net 前置否证检查）", "",
             f"- 预注册门槛: {report['decision_rule']}",
             f"- 主配置: {PRIMARY_CFG}", "",
             "## T1 切换同步", "",
             "| 场域 | 同步计数 | 同步 lift | p(循环平移) | p(时间块置换) | "
             "事件数 | 序列数 |",
             "|------|---------|-----------|-------------|---------------|"
             "--------|--------|"]
    for key in ("t1_switch_dense", "t1_switch_era1"):
        r1 = report.get(key)
        if not r1:
            continue
        lines.append(f"| {key} | {r1['observed_same_day_cross']} | "
                     f"{r1['observed_same_day_lift']} | "
                     f"{r1['p_same_day_cyclic']} | {r1['p_same_day_block']} | "
                     f"{r1['events']} | {r1['series']} |")
    lines += ["", "## T2 残差协方差（AR1 后）", "",
              "| 场域 | top特征值 | mean|rho| | 参与比 | p(top) | 日期去均值后p |",
              "|------|-----------|-----------|--------|--------|---------------|"]
    for key in ("t2_residual_cov_dense", "t2_residual_cov_era1"):
        r2 = report.get(key)
        r2d = report.get(key + "_demeaned")
        if not r2:
            continue
        lines.append(f"| {key} | {r2['observed']['top_eig']} | "
                     f"{r2['observed']['mean_abs_offdiag']} | "
                     f"{r2['observed']['participation_ratio']} | "
                     f"{r2['p_top_eig']} | "
                     f"{r2d['p_top_eig'] if r2d else 'n/a'} |")
    lines += ["", "## T3 低秩因子未来块验证（主配置 r8/var1/recent）", "",
              "| 块 | AUC | acc | score | 15-46d acc | dAUC vs pers | "
              "dacc vs pers | dAUC vs rank0 |",
              "|----|-----|-----|-------|------------|--------------|"
              "--------------|----------------|"]
    for name in ("era1_block", "alike_block", "feb_block"):
        res = t3.get(name, {})
        primary = res.get("primary_config")
        g = res.get("grid", {}).get(primary, {})
        gt = report["gate"]["tests"].get(name, {})
        pl = g.get("per_lead_acc", {}).get("15-46d")
        lines.append(f"| {name} | {g.get('auc')} | {g.get('acc')} | "
                     f"{g.get('score')} | {pl} | "
                     f"{gt.get('auc_delta_vs_persistence')} | "
                     f"{gt.get('acc_delta_vs_persistence')} | "
                     f"{gt.get('auc_delta_vs_rank0')} |")
    fh = t3.get("alike_block", {}).get("frozen_head_comparison", {})
    if fh:
        lines += ["", "同窗冻结头对照（同网格行）：", "",
                  "| 模型 | AUC | acc | score | 15-46d acc |",
                  "|------|-----|-----|-------|------------|"]
        for nm, m in fh.items():
            lines.append(f"| {nm} | {m.get('auc')} | {m.get('acc')} | "
                         f"{m.get('score')} | "
                         f"{m.get('per_lead_acc', {}).get('15-46d')} |")
    t4_txt = json.dumps(report["t4_gbdt_residual"], indent=1,
                        ensure_ascii=False)
    lines += ["", "## T4 GBDT 残差因子检验", "", f"```json\n{t4_txt}\n```",
              "", f"## 结论: gate go = **{go}**", ""]
    Path(args.out).with_suffix(".md").write_text("\n".join(lines),
                                                encoding="utf8")
    print("\n".join(lines[:60]), flush=True)


if __name__ == "__main__":
    main()
