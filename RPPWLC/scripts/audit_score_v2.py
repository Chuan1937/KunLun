"""R1200_audit_v2: corrected error-localisation audit.

Fixes over scripts/audit_score.py:
  * unique key (logId, row_idx) + DEPTH carried but never used alone
  * perfect-gate counterfactual now fixes BOTH false positives and false
    negatives: where(true-boundary, b, r)
  * separate perfect-non-boundary-regression counterfactual that keeps the
    ORIGINAL gate: reg_oracle = where(true-boundary, r, y); final = where(H, b, reg_oracle)
  * both-perfect reference (should be 100)
  * gate decomposition into FN loss and FP loss (additive)
  * missing prediction on a valid point flags the experiment invalid
  * coverage / out-of-range / zero-PERM accounting
  * reg-vs-reg and final-vs-final TabICL comparison

Usage:
    python scripts/audit_score_v2.py --oof experiments/E600A_clean_gbm/oof.npz \
        --out experiments/R1200_audit_v2 [--tabicl]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import (BASE_CURVES, BOUND, EPS, TARGETS, TW, VR, apply_threshold,
                        boundary, build_base_frame, loo_thresholds, off_acc,
                        search_threshold, total_from_pooled, valid_official)


def self_test():
    """Plan 3.2 acceptance: perfect=100, tolerance edges=0, counterfactuals."""
    y = np.array([10.0, 50.0, 5.0, 80.0])
    assert abs(off_acc(y, y, 'POR').mean() - 1.0) < 1e-9
    assert abs(off_acc(y, y, 'PERM').mean() - 1.0) < 1e-9
    assert abs(off_acc(y, y, 'SW').mean() - 1.0) < 1e-9
    # POR/SW tolerance edge -> 0
    assert abs(off_acc(np.array([10.0]), np.array([10.0 + 0.08 * 10.00001]), 'POR')[0]) < 1e-6
    assert abs(off_acc(np.array([80.0]), np.array([80.0 + 0.05 * 80.00001]), 'SW')[0]) < 1e-6
    # PERM ratio 10 / 0.1 -> ~0
    assert off_acc(np.array([1.0]), np.array([10.0]), 'PERM')[0] < 1e-6
    assert off_acc(np.array([1.0]), np.array([0.1]), 'PERM')[0] < 1e-6
    # counterfactual: FP fixed by perfect gate, FN fixed by perfect gate
    b = BOUND['POR']
    yt = np.array([b, 15.0])          # one true boundary, one non-boundary
    reg = np.array([15.0, 15.0])      # FN: boundary not snapped; non-bnd exactly right
    gate = np.array([0.0, 1.0])       # FP: non-boundary snapped
    H = gate >= 0.5
    Bm = boundary(yt, 'POR')
    cur = np.where(H, b, reg)
    pgate = np.where(Bm, b, reg)
    assert off_acc(yt, pgate, 'POR').mean() > off_acc(yt, cur, 'POR').mean()
    assert abs(off_acc(yt, pgate, 'POR').mean() - 1.0) < 1e-9
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default='experiments/E600A_clean_gbm/oof.npz')
    ap.add_argument('--out', default='experiments/R1200_audit_v2')
    ap.add_argument('--tabicl', action='store_true')
    args = ap.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    assert self_test(), "self-test failed"
    df, wells = build_base_frame(args.oof)

    # --- per-point aux features -------------------------------------------------
    rel_depth = np.zeros(len(df), dtype=np.float64)
    any_missing = np.zeros(len(df), dtype=bool)
    caliper_flag = np.zeros(len(df), dtype=bool)
    pos = 0
    for w in sorted(wells):
        d = wells[w]
        N = len(d['depth'])
        dep = np.asarray(d['depth'], dtype=np.float64)
        span = max(dep[-1] - dep[0], 1e-6) if N > 1 else 1.0
        rel_depth[pos:pos + N] = (dep - dep[0]) / span
        miss = np.zeros(N, dtype=bool)
        for c in BASE_CURVES:
            mk = d['channels'].get(f'{c}_mask')
            if mk is not None:
                miss |= np.asarray(mk) > 0.5
        any_missing[pos:pos + N] = miss
        cal = d['channels'].get('CAL')
        if cal is not None:
            cal = np.asarray(cal)
            caliper_flag[pos:pos + N] = (~np.isfinite(cal)) | (cal <= 0)
        pos += N
    df['rel_depth'] = rel_depth
    df['any_missing'] = any_missing
    df['caliper_flag'] = caliper_flag
    assert pos == len(df)

    report = {'experiment': Path(args.oof).parent.name,
              'oof': args.oof, 'n_rows': int(len(df)),
              'n_wells': int(df['logId'].nunique()),
              'key': '(logId, row_idx)', 'epsilon': EPS,
              'self_test': 'pass', 'targets': {}}
    pooled = {}
    group_rows = []

    for t in TARGETS:
        y = df[f'{t}_y'].values
        v = df[f'{t}_valid'].values
        Bm = df[f'{t}_bnd'].values & v
        gate = df[f'{t}_gate'].values
        reg = df[f'{t}_reg'].values
        thr_pt, thr_folds = loo_thresholds(df, t)
        H = gate >= thr_pt
        r = np.clip(reg, *VR[t])

        n_finite_label = int(np.isfinite(y).sum())
        n_missing_label = int(df[f'{t}_missing'].sum())
        n_valid = int(v.sum())
        n_out_of_range = int((np.isfinite(y) & ~v).sum())
        n_zero = int(((y == 0) & (t == 'PERM')).sum()) if t == 'PERM' else 0
        pred_missing = int((v & ~(np.isfinite(reg) & np.isfinite(gate))).sum())
        if pred_missing > 0:
            report['targets'].setdefault('_invalid', []).append(t)

        # exclude valid points with missing prediction from scoring (flagged)
        S = v & np.isfinite(r) & np.isfinite(gate)
        cur = np.where(H, BOUND[t], r)
        pgate = np.where(Bm, BOUND[t], r)
        r_oracle = np.where(Bm, r, y)
        preg = np.where(H, BOUND[t], r_oracle)
        both = np.where(Bm, BOUND[t], y)

        acc_cur = float(off_acc(y[S], cur[S], t).mean())
        acc_pg = float(off_acc(y[S], pgate[S], t).mean())
        acc_pr = float(off_acc(y[S], preg[S], t).mean())
        acc_both = float(off_acc(y[S], both[S], t).mean())
        pooled[t] = acc_cur

        S_b = S & Bm
        S_nb = S & ~Bm
        nb = S_nb
        acc_bnd_cur = float(off_acc(y[S_b], cur[S_b], t).mean()) if S_b.any() else float('nan')
        acc_nb_cur = float(off_acc(y[S_nb], cur[S_nb], t).mean()) if S_nb.any() else float('nan')
        acc_nb_reg = float(off_acc(y[S_nb], r[S_nb], t).mean()) if S_nb.any() else float('nan')
        bnd_frac = float(S_b.mean())
        tp = int((H & Bm & S).sum()); fn = int((~H & Bm & S).sum())
        fp = int((H & ~Bm & S).sum()); tn = int((~H & ~Bm & S).sum())

        gain_gate = acc_pg - acc_cur
        gain_reg = acc_pr - acc_cur
        gain_both = acc_both - acc_cur
        interaction = gain_both - gain_gate - gain_reg
        # additive gate decomposition
        loss_fn = bnd_frac * (1.0 - acc_bnd_cur) if S_b.any() else float('nan')
        loss_fp = (1.0 - bnd_frac) * (acc_nb_reg - acc_nb_cur) if S_nb.any() else float('nan')

        per_fold = []
        for f in sorted(df['fold'].unique()):
            fm = S & (df['fold'].values == f)
            per_fold.append(float(off_acc(y[fm], cur[fm], t).mean()))
        accs_well = []
        for w in df['logId'].unique():
            wm = S & (df['logId'].values == w)
            if wm.any():
                accs_well.append(float(off_acc(y[wm], cur[wm], t).mean()))
        accs_well = np.array(accs_well)

        report['targets'][t] = {
            'n_finite_label': n_finite_label, 'n_valid_official': n_valid,
            'n_missing_label': n_missing_label, 'n_out_of_range': n_out_of_range,
            'n_perm_zero': n_zero, 'n_valid_missing_prediction': pred_missing,
            'n_scored': int(S.sum()),
            'boundary_frac': bnd_frac, 'thresholds_loo': thr_folds,
            'acc_pooled': acc_cur,
            'acc_perfect_gate': acc_pg, 'acc_perfect_reg': acc_pr,
            'acc_both': acc_both,
            'gain_gate': gain_gate, 'gain_reg': gain_reg,
            'gain_both': gain_both, 'interaction': interaction,
            'gate_loss_fn': loss_fn, 'gate_loss_fp': loss_fp,
            'acc_boundary_current': acc_bnd_cur,
            'acc_nonboundary_current': acc_nb_cur,
            'acc_nonboundary_ungated_reg': acc_nb_reg,
            'confusion': {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn},
            'per_fold': per_fold, 'per_fold_mean': float(np.mean(per_fold)),
            'per_well_macro': float(accs_well.mean()),
            'per_well_worst': float(accs_well.min()),
            'per_well_p10': float(np.percentile(accs_well, 10)),
        }

        # --- error groups (over scored non-boundary points) -------------------
        def add_groups(sel_idx, gtype, labels):
            labels = np.asarray(labels)
            for lab in pd.unique(labels):
                sel = sel_idx[labels == lab]
                group_rows.append({
                    'target': t, 'group_type': gtype, 'group_label': str(lab),
                    'n': int(len(sel)),
                    'bnd_frac': float(Bm[sel].mean()),
                    'acc_current': float(off_acc(y[sel], cur[sel], t).mean()),
                    'acc_perfect_gate': float(off_acc(y[sel], pgate[sel], t).mean()),
                    'acc_ungated_reg': float(off_acc(y[sel], r[sel], t).mean()),
                })

        sel_nb = np.where(S_nb)[0]
        if len(sel_nb) > 0:
            yv = y[sel_nb]
            try:
                add_groups(sel_nb, 'value_bin',
                           pd.qcut(yv, 5, labels=False, duplicates='drop'))
            except Exception:
                pass
            add_groups(sel_nb, 'depth_bin',
                       pd.cut(df['rel_depth'].values[sel_nb], 4, labels=False))
            add_groups(sel_nb, 'missing_pattern',
                       df['any_missing'].values[sel_nb].astype(int))
            add_groups(sel_nb, 'caliper',
                       df['caliper_flag'].values[sel_nb].astype(int))

    total = total_from_pooled(pooled)
    report['pooled_per_target'] = pooled
    report['pooled_total'] = total
    report['counterfactual_total'] = {
        'perfect_gate': total_from_pooled(
            {t: report['targets'][t]['acc_perfect_gate'] for t in TARGETS}),
        'perfect_reg': total_from_pooled(
            {t: report['targets'][t]['acc_perfect_reg'] for t in TARGETS}),
        'both': total_from_pooled(
            {t: report['targets'][t]['acc_both'] for t in TARGETS}),
    }
    report['valid'] = '_invalid' not in report['targets']
    if '_invalid' in report['targets']:
        report['invalid_targets_missing_prediction'] = report['targets'].pop('_invalid')

    # ---- per-well csv ---------------------------------------------------------
    lids_arr = df['logId'].values
    pw_rows = []
    for w in sorted(wells):
        d = wells[w]
        dep = np.asarray(d['depth'], dtype=np.float64)
        dt = np.diff(dep)
        row = {'logId': w, 'n_rows': int(len(dep)),
               'depth_min': float(dep.min()), 'depth_max': float(dep.max()),
               'dt_median_m': float(np.median(dt)) if len(dt) else np.nan,
               'dt_min_m': float(dt.min()) if len(dt) else np.nan,
               'dt_max_m': float(dt.max()) if len(dt) else np.nan,
               'n_dup_depth': int(len(dep) - len(np.unique(dep))),
               'n_gap_gt_1m': int((dt > 1.0).sum()) if len(dt) else 0}
        for c in BASE_CURVES:
            v = d['channels'].get(c)
            if v is None:
                row[f'{c}_missrate'] = np.nan
                row[f'{c}_const'] = np.nan
                continue
            v = np.asarray(v, dtype=np.float64)
            row[f'{c}_missrate'] = float(np.mean(~np.isfinite(v)))
            row[f'{c}_const'] = float(np.mean(v == v[0])) if len(v) else np.nan
        for t in TARGETS:
            yv = df[f'{t}_y'].values
            vv = df[f'{t}_valid'].values
            thr_pt, _ = loo_thresholds(df, t)
            H = df[f'{t}_gate'].values >= thr_pt
            cv = np.where(H, BOUND[t], np.clip(df[f'{t}_reg'].values, *VR[t]))
            mm = (lids_arr == w) & vv & np.isfinite(cv)
            row[f'{t}_n'] = int(mm.sum())
            row[f'{t}_n_bnd'] = int((mm & df[f'{t}_bnd'].values).sum())
            row[f'{t}_acc'] = float(off_acc(yv[mm], cv[mm], t).mean()) if mm.any() else np.nan
        pw_rows.append(row)
    pw = pd.DataFrame(pw_rows)
    pw.to_csv(out / 'per_well.csv', index=False)

    pd.DataFrame(group_rows).to_csv(out / 'error_groups.csv', index=False)

    # ---- tabicl comparison ----------------------------------------------------
    if args.tabicl:
        report['tabicl_por_recomputed'] = tabicl_compare(df)

    json.dump(report, open(out / 'audit_v2.json', 'w'), indent=2, default=float)
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ('targets', 'pooled_per_target')}, indent=2))
    for t in TARGETS:
        r = report['targets'][t]
        print(f"{t}: acc={r['acc_pooled']:.4f} pool | gate={r['gain_gate']:+.4f} "
              f"reg={r['gain_reg']:+.4f} both={r['gain_both']:+.4f} "
              f"inter={r['interaction']:+.4f} | bnd={r['boundary_frac']:.3f} "
              f"tp/fn/fp/tn={r['confusion']}")
    print(f"saved {out}/audit_v2.json, per_well.csv, error_groups.csv")


def tabicl_compare(df):
    """reg-vs-reg and final-vs-final for the saved TabICL POR fold0 run."""
    p = PROJECT_ROOT / 'experiments' / 'E800_tabicl_rich' / 'POR_tabicl_reg.npz'
    if not p.exists():
        return {'status': 'missing tabicl dump'}
    d = np.load(p, allow_pickle=True)
    t = 'POR'
    y = df[f'{t}_y'].values
    v = df[f'{t}_valid'].values
    fold = df['fold'].values
    bnd = df[f'{t}_bnd'].values
    gbm_reg = np.clip(df[f'{t}_reg'].values, *VR[t])
    tab_reg = np.clip(d['reg'].astype(np.float64), *VR[t])
    nb = v & ~bnd
    f0 = fold == 0
    ev = nb & f0 & np.isfinite(tab_reg) & np.isfinite(gbm_reg)
    reg_vs_reg = {
        'n': int(ev.sum()),
        'tabicl_reg_nonboundary': float(off_acc(y[ev], tab_reg[ev], t).mean()),
        'gbm_reg_nonboundary': float(off_acc(y[ev], gbm_reg[ev], t).mean()),
    }
    # final-vs-final: each model + its own in-sample threshold on fold0
    def final(reg):
        thr, _ = search_threshold(df[f'{t}_gate'].values[f0 & v], reg[f0 & v],
                                  y[f0 & v], t)
        pred = reg.copy()
        pred[df[f'{t}_gate'].values >= thr] = BOUND[t]
        m = v & f0
        return float(off_acc(y[m], pred[m], t).mean()), thr
    ft_tab, thr_t = final(tab_reg)
    ft_gbm, thr_g = final(gbm_reg)
    return {'reg_vs_reg_nonboundary': reg_vs_reg,
            'final_vs_final_fold0_pooled': {
                'tabicl': ft_tab, 'tabicl_thr': thr_t,
                'gbm': ft_gbm, 'gbm_thr': thr_g,
                'note': 'in-sample threshold on fold0 for both (tabicl dump only has fold0)'}}


if __name__ == '__main__':
    main()
