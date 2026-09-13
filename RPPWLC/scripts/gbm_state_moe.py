"""E600B: state-conditioned GBM Mixture-of-Experts (clean rich features).

- 8-state joint boundary classifier (POR/PERM/SW boundary bits).
- Per-target global regressor + one expert per state where the target is
  continuous (fallback to global for long-tail states / low router confidence).
- Hard routing: use expert only when its state probability exceeds tau.
- Honest leave-one-fold-out selection of (tau, gate threshold).

Usage:
    python scripts/gbm_state_moe.py --out experiments/E600B_state_moe
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from src.preprocessing import load_config, load_well, clean_raw_df
from src.features import build_features_for_well, get_feature_columns
from gbm_honest import BOUND, VR, TARGETS, CLS, REG, clean_target

STATE_CLS = dict(CLS)
STATE_CLS.update(n_estimators=400, max_depth=6)
MIN_EXPERT = 3000


def acc_fn(yt, yp, t):
    eps = 1e-5
    if t == 'POR':
        return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.08 * (np.abs(yt) + eps))))
    if t == 'PERM':
        return np.mean(np.maximum(0, 1 - np.abs(np.log10(np.maximum(yp, eps) / yt))))
    return np.mean(np.maximum(0, 1 - np.abs(yp - yt) / (0.05 * (np.abs(yt) + eps))))


def build_flat(cfg):
    files = sorted((PROJECT_ROOT / cfg['train_dir']).glob('*.txt'))
    Xs, Ys, wids = [], {t: [] for t in TARGETS}, []
    feat_cols = None
    for i, fp in enumerate(files):
        raw = load_well(fp)
        df = clean_raw_df(raw, cfg)
        feats, _ = build_features_for_well(df)
        drop = [c for c in cfg.get('drop_columns', []) if c in feats.columns]
        if drop:
            feats = feats.drop(columns=drop)
        if feat_cols is None:
            feat_cols = get_feature_columns(feats)
        feats = feats.reindex(columns=feat_cols, fill_value=np.nan)
        X = feats.values.astype(np.float32)
        X[~np.isfinite(X)] = np.nan
        Xs.append(X)
        for t in TARGETS:
            v = df[t].values.astype(np.float64)
            v[np.abs(v + 99999) < 1e-3] = np.nan
            v[v < -1e6] = np.nan
            Ys[t].append(v.astype(np.float32))
        wids.extend([fp.stem] * len(df))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)} wells")
    return np.concatenate(Xs, 0), {t: np.concatenate(Ys[t]) for t in TARGETS}, wids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='experiments/E600B_state_moe')
    args = ap.parse_args()

    cfg = load_config()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    X, y, wids = build_flat(cfg)
    fold_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(fold_df['logId'], fold_df['fold']))
    folds = np.array([wf[w] for w in wids])
    print(f"X={X.shape}")

    b, valid = {}, {}
    for t in TARGETS:
        v, val = clean_target(y[t], t)
        b[t] = np.isclose(v, BOUND[t]) & val
        valid[t] = val
        y[t] = v
    both = valid['POR'] & valid['PERM'] & valid['SW']
    state = (b['POR'].astype(int) * 4 + b['PERM'].astype(int) * 2 +
             b['SW'].astype(int))
    print("state counts (both valid):",
          {s: int(((state == s) & both).sum()) for s in range(8)})
    le = LabelEncoder()
    state_enc = le.fit_transform(state[both])
    state_enc_full = np.full(len(X), -1)
    state_enc_full[both] = state_enc
    print("encoded classes:", list(le.classes_.astype(int)))

    use_folds = sorted(set(folds))
    n = len(X)
    gate_oof = {t: np.full(n, np.nan) for t in TARGETS}
    glob_oof = {t: np.full(n, np.nan) for t in TARGETS}
    state_prob = np.full((n, 8), np.nan)
    expert_oof = {t: {s: np.full(n, np.nan) for s in range(8)} for t in TARGETS}

    for f in use_folds:
        tr = folds != f
        vl = folds == f
        t0 = time.time()
        mtr, mvl = tr & both, vl & both
        sclf = XGBClassifier(**STATE_CLS)
        sclf.fit(X[mtr], state_enc_full[mtr])
        proba = sclf.predict_proba(X[mvl])
        sp = np.zeros((proba.shape[0], 8), dtype=np.float32)
        orig_ids = le.classes_[sclf.classes_.astype(int)].astype(int)
        sp[:, orig_ids] = proba
        state_prob[mvl] = sp
        print(f"  fold{f} state clf {time.time()-t0:.0f}s")

        for t in TARGETS:
            gtr, gvl = tr & valid[t], vl & valid[t]
            gclf = XGBClassifier(**CLS)
            gclf.fit(X[gtr], b[t][gtr].astype(int))
            gate_oof[t][gvl] = gclf.predict_proba(X[gvl])[:, 1]

            d = 0.01 if t == 'POR' else 1.0
            if t == 'PERM':
                fwd = lambda z: np.log10(np.maximum(z, 1e-5))
                inv = lambda z: 10.0 ** z
            else:
                fwd = lambda z, d=d: np.log(np.maximum(z, 0.0) + d)
                inv = lambda z, d=d: np.exp(z) - d
            rp = dict(REG); rp['objective'] = 'reg:absoluteerror'
            base = valid[t] & (~b[t])
            rtr = tr & base
            gm = XGBRegressor(**rp)
            gm.fit(X[rtr], fwd(y[t][rtr]))
            glob_oof[t][vl] = np.clip(inv(gm.predict(X[vl])), *VR[t])
            for s in range(8):
                str_ = tr & base & (state == s)
                if str_.sum() < MIN_EXPERT:
                    continue
                em = XGBRegressor(**rp)
                em.fit(X[str_], fwd(y[t][str_]))
                expert_oof[t][s][vl] = np.clip(inv(em.predict(X[vl])), *VR[t])
        print(f"  fold{f} regs {time.time()-t0:.0f}s")

    np.savez_compressed(out / 'oof_state.npz', folds=folds, state_prob=state_prob,
                        **{f'{t}_gate': gate_oof[t] for t in TARGETS},
                        **{f'{t}_glob': glob_oof[t] for t in TARGETS},
                        **{f'{t}_expert_{s}': expert_oof[t][s]
                           for t in TARGETS for s in range(8)},
                        **{f'{t}_y': y[t] for t in TARGETS})
    print(f"saved OOF -> {out / 'oof_state.npz'}")

    print("\n--- honest LOO state routing ---")
    taus = np.arange(0.30, 0.96, 0.05)
    thrs = np.arange(0.05, 0.95, 0.02)
    per_target = {}
    for t in TARGETS:
        vt, val = clean_target(y[t], t)
        rel = [s for s in range(8) if np.isfinite(expert_oof[t][s][val]).mean() > 0.5]

        def routed(tau):
            p = glob_oof[t].copy()
            if rel:
                rel_sp = state_prob[:, rel]
                valid_rows = ~np.all(~np.isfinite(rel_sp), axis=1)
                mx = np.full(n, -np.inf)
                chosen = np.full(n, -1)
                if valid_rows.any():
                    sub = rel_sp[valid_rows]
                    idx = np.nanargmax(sub, axis=1)
                    mx[valid_rows] = sub[np.arange(sub.shape[0]), idx]
                    chosen[valid_rows] = np.array(rel)[idx]
                for s in rel:
                    m = np.isfinite(mx) & (mx >= tau) & (chosen == s)
                    p[m] = expert_oof[t][s][m]
            return p

        cache = {tau: routed(tau) for tau in taus}
        fold_scores = []
        for f in use_folds:
            fit = val & (folds != f)
            ev = val & (folds == f)
            best = (taus[0], 0.5, -1)
            for tau in taus:
                pf = cache[tau][fit]
                gf = gate_oof[t][fit]
                yv = vt[fit]
                for thr in thrs:
                    pp = pf.copy()
                    pp[gf >= thr] = BOUND[t]
                    a = acc_fn(yv, pp, t)
                    if a > best[2]:
                        best = (tau, float(thr), a)
            tau, thr = best[0], best[1]
            pe = cache[tau][ev].copy()
            pe[gate_oof[t][ev] >= thr] = BOUND[t]
            fold_scores.append(acc_fn(vt[ev], pe, t))
            print(f"  {t} fold{f}: rel={rel} tau={tau:.2f} thr={thr:.2f} acc={fold_scores[-1]:.4f}")
        per_target[t] = float(np.mean(fold_scores))
        print(f"  {t} mean acc = {per_target[t]:.4f}")

    total = 0.30 * per_target['POR'] + 0.35 * per_target['PERM'] + 0.35 * per_target['SW']
    print(f"\nE600B State-MoE honest TOTAL = {total*100:.4f}")
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    json.dump({'experiment': 'E600B_state_moe', 'Acc_POR': per_target['POR'],
               'Acc_PERM': per_target['PERM'], 'Acc_SW': per_target['SW'],
               'Total_Score': total * 100}, open(out / 'metrics.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
