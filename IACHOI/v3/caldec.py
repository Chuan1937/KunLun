"""Prior-shift-corrected threshold decisions.

Protocol (calibration-only fitting, audit read-only):
1. isotonic regression q = P(short | p_short) on the calibration window;
2. grid-select decision threshold theta and long constant on calibration;
3. EM prior-shift correction of q on the target window (Saerens-style):
   self-consistently estimate the target short rate from the calibrated
   probabilities, then apply the prior-ratio shift;
4. decide short iff q_tgt_corrected >= theta, using the short regressor.

This addresses the observed failure mode where a threshold tuned on a
short-heavy calibration window over-predicts short on a long-heavy audit
window.
"""
from __future__ import annotations
import argparse

import numpy as np
from sklearn.isotonic import IsotonicRegression

from scoring import official_score


def fit_isotonic(p, short):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
    iso.fit(np.asarray(p, float), np.asarray(short, int))
    return iso


def em_prior(q, r_cal=None, iters=100, tol=1e-7):
    q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
    r = float(np.clip(q.mean(), 1e-4, 1 - 1e-4))
    if r_cal is None:
        r_cal = r
    lr = q / (1 - q)
    for _ in range(iters):
        odds = (r / (1 - r)) * ((1 - r_cal) / r_cal) * lr
        q2 = odds / (1 + odds)
        r_new = float(np.clip(q2.mean(), 1e-4, 1 - 1e-4))
        if abs(r_new - r) < tol:
            r = r_new
            break
        r = r_new
    odds = (r / (1 - r)) * ((1 - r_cal) / r_cal) * lr
    return odds / (1 + odds), r


def decide_with(q, s, theta, long_value=None, long_head=None):
    s = np.rint(np.asarray(s, float)).clip(0, 3).astype(int)
    if long_value is None:
        v = np.clip(np.rint(np.asarray(long_head, float)), 4, 45).astype(int)
    else:
        v = np.full(len(q), int(long_value), dtype=int)
    return np.where(np.asarray(q) >= float(theta), s, v).astype(int)


def select_on_calibration(p_cal, s_cal, y_cal, long_head_cal=None):
    iso = fit_isotonic(p_cal, (np.asarray(y_cal) <= 3).astype(int))
    q_cal = iso.predict(np.asarray(p_cal, float))
    best = (-1e9, None)
    for theta in np.arange(0.20, 0.801, 0.025):
        for v in list(range(4, 46, 2)):
            act = decide_with(q_cal, s_cal, theta, v)
            score = official_score(y_cal, act)["score"]
            if score > best[0]:
                best = (score, dict(theta=float(theta), long_value=v))
        if long_head_cal is not None:
            act = decide_with(q_cal, s_cal, theta, None, long_head_cal)
            score = official_score(y_cal, act)["score"]
            if score > best[0]:
                best = (score, dict(theta=float(theta), long_value=None))
    return iso, q_cal, best


def _short_mass(z):
    if "p_short" in z.files:
        return np.asarray(z["p_short"], float)
    return np.asarray(z["posterior"], float)[:, :4].sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-npz", required=True)
    ap.add_argument("--audit-npz", required=True)
    ap.add_argument("--label", default="model")
    args = ap.parse_args()

    cal = np.load(args.cal_npz, allow_pickle=True)
    aud = np.load(args.audit_npz, allow_pickle=True)

    def key(z, *names):
        for n in names:
            if n in z.files and z[n].size:
                return np.asarray(z[n])
        return None

    y_cal = np.asarray(cal["y"], int)
    y_aud = np.asarray(aud["y"], int)
    p_cal, p_aud = _short_mass(cal), _short_mass(aud)
    s_cal = key(cal, "pred_short", "short")
    s_aud = key(aud, "pred_short", "short")
    if s_cal is None:
        s_cal = np.full(len(y_cal), 1.0)
    if s_aud is None:
        s_aud = np.full(len(y_aud), 1.0)
    lh_cal = key(cal, "pred_long", "long")
    lh_aud = key(aud, "pred_long", "long")

    iso, q_cal, best = select_on_calibration(p_cal, s_cal, y_cal, lh_cal)
    # target: EM prior correction of calibrated scores
    q_aud_raw = iso.predict(np.asarray(p_aud, float))
    q_aud, r_hat = em_prior(q_aud_raw, r_cal=float(q_cal.mean()))
    act = decide_with(q_aud, s_aud, best[1]["theta"],
                      best[1]["long_value"], lh_aud)
    m = official_score(y_aud, act)
    print(f"[{args.label}] cal_best={best[0]:.3f} params={best[1]}")
    print(f"[{args.label}] target estimated short rate r_hat={r_hat:.3f} "
          f"(raw mass {q_aud_raw.mean():.3f})")
    print(f"[{args.label}] AUDIT score={m['score']:.3f} acc={m['segment_accuracy']:.4f} "
          f"short_mae={m['short_mae']:.3f} long_mae={m['long_mae']:.3f}")

    # baselines on raw probabilities for comparison
    raw_best = (-1e9, None)
    for theta in np.arange(0.15, 0.76, 0.05):
        for v in list(range(4, 46, 2)):
            act0 = decide_with(p_cal, s_cal, theta, v)
            score = official_score(y_cal, act0)["score"]
            if score > raw_best[0]:
                raw_best = (score, dict(theta=float(theta), long_value=v))
    act_raw = decide_with(p_aud, s_aud, raw_best[1]["theta"],
                          raw_best[1]["long_value"], lh_aud)
    m_raw = official_score(y_aud, act_raw)
    print(f"[{args.label}] raw-prob baseline cal={raw_best[0]:.3f} "
          f"params={raw_best[1]} -> audit={m_raw['score']:.3f} "
          f"acc={m_raw['segment_accuracy']:.4f} short_mae={m_raw['short_mae']:.3f} "
          f"long_mae={m_raw['long_mae']:.3f}")


if __name__ == "__main__":
    main()
