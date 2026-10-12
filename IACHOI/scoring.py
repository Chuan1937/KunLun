"""Exact competition score and validation-only decision optimization."""
import numpy as np


def official_score(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("Non-empty, equal-length 1-D arrays are required")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Score inputs contain NaN/inf")
    if ((p < 0) | (p > 45) | (p != np.rint(p))).any():
        raise ValueError("Predicted lag must be an integer within [0,45]")
    sh = y <= 3
    lo = y >= 4
    acc = float(np.mean(sh == (p <= 3)))
    mae_sh = float(np.abs(y[sh] - p[sh]).mean()) if sh.any() else np.nan
    mae_lo = float(np.abs(y[lo] - p[lo]).mean()) if lo.any() else np.nan
    s_sh = float(0.3 * max(0, 100 - 30 * mae_sh)) if sh.any() else 0.0
    s_lo = float(0.1 * max(0, 100 - 2 * mae_lo)) if lo.any() else 0.0
    return dict(score=60 * acc + s_sh + s_lo,
                segment_accuracy=acc, short_points=s_sh, long_points=s_lo,
                short_mae=mae_sh, long_mae=mae_lo,
                short_n=int(sh.sum()), long_n=int(lo.sum()))


def decision(p_short, pred_short, pred_long, short_prior, *, bias=0.0,
             assumed_short_fraction=0.35, long_sigma=12.0):
    """Maximize a differentiable approximation to expected contest utility.

    Short/long regressions contribute conditional estimates. The score is NOT
    trained against hidden leaderboard feedback; parameters can be chosen only
    on chronological validation labels.
    """
    p = np.clip(np.asarray(p_short, float), 1e-5, 1 - 1e-5)
    p = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + float(bias))))
    mu_s = np.clip(np.asarray(pred_short, float), 0, 3)
    mu_l = np.clip(np.asarray(pred_long, float), 4, 45)
    prior = np.asarray(short_prior, float)
    prior = prior / max(prior.sum(), 1)
    candidates = np.array([0, 1, 2, 3, 4, 5, 8, 12, 17, 23, 30, 38, 45])
    best_u = np.full(len(p), -np.inf)
    best_v = np.zeros(len(p), dtype=np.int16)
    prior_mass = np.clip(float(assumed_short_fraction), 0.05, 0.95)
    # Mix marginal class frequencies and regressed conditional short value.
    weights = np.exp(-0.5 * ((np.arange(4)[None, :] - mu_s[:, None]) / 0.95) ** 2)
    weights = weights / weights.sum(axis=1, keepdims=True)
    weights = 0.65 * prior[None, :] + 0.35 * weights
    for v in candidates:
        segment_reward = 60 * (p if v <= 3 else (1 - p))
        error_short = np.sum(weights * np.abs(v - np.arange(4))[None, :], axis=1)
        # Approximate the conditional long absolute error. Larger sigma makes
        # long estimates conservative; exact contest score selects parameters.
        error_long = np.sqrt((v - mu_l) ** 2 + float(long_sigma) ** 2)
        utility = (segment_reward
                   - (9.0 / prior_mass) * p * error_short
                   - (0.2 / (1 - prior_mass)) * (1 - p) * error_long)
        better = utility > best_u
        best_u[better] = utility[better]
        best_v[better] = v
    return best_v


def select_decision(y, p_short, pred_short, pred_long):
    y = np.asarray(y, int)
    distribution = np.bincount(y[y <= 3], minlength=4).astype(float) + 1.0
    distribution /= distribution.sum()
    rows = []
    for bias in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        for frac in [0.15, 0.25, 0.35, 0.45, 0.55]:
            for sigma in [8.0, 16.0]:
                pred = decision(p_short, pred_short, pred_long, distribution,
                                bias=bias, assumed_short_fraction=frac,
                                long_sigma=sigma)
                met = official_score(y, pred)
                rows.append((met["score"], bias, frac, sigma, met))
    rows.sort(key=lambda x: x[0], reverse=True)
    best = rows[0]
    return dict(bias=best[1], assumed_short_fraction=best[2],
                long_sigma=best[3], short_prior=distribution.tolist(),
                validation_score=best[4], top_candidates=[
                    dict(score=round(r[0], 4), bias=r[1],
                         assumed_short_fraction=r[2], long_sigma=r[3])
                    for r in rows[:10]])


def threshold_decision(p_short, pred_short, thr=0.35, long_value=6):
    """Robust final decision validated on chronological windows.

    Below the short-probability threshold predict the rounded conditional
    short-head value in 0..3; otherwise predict a constant long value
    (long MAE is only worth 10/100 of the score, so a stable constant beats a
    noisy regression estimate; experiments/exp3 and exp4 verify this).
    """
    p = np.asarray(p_short, float)
    s = np.rint(np.asarray(pred_short, float)).clip(0, 3).astype(int)
    v = np.full(len(p), int(long_value), dtype=int)
    return np.where(p >= float(thr), s, v).astype(int)


def threshold_actions(p_short, pred_short, pred_long, dec):
    """Apply the calibration-selected threshold rule, optionally with the
    regressed long value (dec['use_long_head'])."""
    p = np.asarray(p_short, float)
    s = np.rint(np.asarray(pred_short, float)).clip(0, 3).astype(int)
    if dec.get("use_long_head") and pred_long is not None:
        v = np.clip(np.rint(np.asarray(pred_long, float)), 4, 45).astype(int)
    else:
        v = np.full(len(p), int(dec["long_value"]), dtype=int)
    return np.where(p >= float(dec["threshold"]), s, v).astype(int)


def select_threshold_decision(y, p_short, pred_short, pred_long=None):
    """Select (threshold, long_value) on a chronological validation window.

    The long segment contains values 4..45 with an interior mode near 28
    (verified on train/cal/audit/recent46 windows). Constants must therefore
    cover the whole range, not only the small long values used by early V2
    experiments. Passing pred_long additionally tries the regressed long value
    (reported with long_value=-1).
    """
    y = np.asarray(y, int)
    candidates = list(range(4, 46, 2)) + [45]
    rows = []
    for thr in np.arange(0.15, 0.76, 0.05):
        for long_value in candidates:
            pred = threshold_decision(p_short, pred_short, thr, long_value)
            met = official_score(y, pred)
            rows.append((met["score"], round(float(thr), 3), int(long_value), met))
    if pred_long is not None:
        long_vals = np.clip(np.rint(np.asarray(pred_long, float)), 4, 45).astype(int)
        s = np.rint(np.asarray(pred_short, float)).clip(0, 3).astype(int)
        p = np.asarray(p_short, float)
        for thr in np.arange(0.15, 0.76, 0.05):
            pred = np.where(p >= float(thr), s, long_vals).astype(int)
            met = official_score(y, pred)
            rows.append((met["score"], round(float(thr), 3), -1, met))
    rows.sort(key=lambda x: x[0], reverse=True)
    best = rows[0]
    return dict(threshold=best[1], long_value=best[2], validation_score=best[3],
                use_long_head=bool(best[2] == -1),
                top_candidates=[dict(score=round(r[0], 4), threshold=r[1],
                                     long_value=r[2]) for r in rows[:10]])
