"""R62: regression model selector (gate FIXED).

Isolates the +4.4 multi-model oracle: for non-snapped points, choose which
regression candidate (gbm/uf/tm/fus/s2d) to output. Does NOT re-learn the gate.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, TARGETS, TW, search_threshold, off_acc, valid_official

EPS = 1e-5
TAU = {'POR': 0.08, 'SW': 0.05}


def score(t, a, y):
    return off_acc(y, a, t)


def load_s2d(d, bdf):
    Lsw = lambda z: np.log(np.maximum(z, 0) + 1.0)
    Lpor = lambda z: np.log(np.maximum(z, 0) + 0.01)
    Lp = lambda z: np.log10(np.maximum(z, 1e-5))

    def keyed(rel, arrkey='new_reg'):
        a = np.load(PROJECT_ROOT / rel, allow_pickle=True)
        arr = a[arrkey] if arrkey in a else a['sw_reg']
        x = pd.DataFrame({'logId': a['logId'].astype(str), 'v': np.asarray(arr, float)})
        x['ri'] = x.groupby('logId').cumcount()
        return bdf[['logId', 'ri']].merge(x, on=['logId', 'ri'], how='left')['v'].values

    POR_OOF = ['experiments/R28b_longctx_por/oof.npz', 'experiments/R34_tta_por/oof.npz',
               'experiments/R36_seed2_por/oof.npz', 'experiments/R36_seed3_por/oof.npz']
    SW_OOF = ['experiments/R28b_longctx_sw/oof.npz', 'experiments/R34_tta_sw/oof.npz',
              'experiments/R36_seed2_sw/oof.npz', 'experiments/R36_seed3_sw/oof.npz']
    TM_OOF = ['experiments/R1413_sw_D/sw_oof.npz', 'experiments/R37_sw_seed42/sw_oof.npz',
              'experiments/R37_sw_seed123/sw_oof.npz', 'experiments/R37_sw_seed2024/sw_oof.npz']

    por_seeds = [np.clip(keyed(r), *VR['POR']) for r in POR_OOF]
    por_s2d = np.exp(np.mean([Lpor(p) for p in por_seeds], 0)) - 0.01
    sw_seeds = [np.clip(keyed(r), *VR['SW']) for r in SW_OOF]
    tm_seeds = [np.clip(keyed(r, 'sw_reg'), *VR['SW']) for r in TM_OOF]
    sw_s2d = np.exp(0.7 * np.mean([Lsw(x) for x in tm_seeds], 0)
                    + 0.3 * np.mean([Lsw(x) for x in sw_seeds], 0)) - 1.0
    pe = np.load(PROJECT_ROOT / 'experiments/R24_tabpfn_perm/oof.npz', allow_pickle=True)
    perm_tab = pe['new_reg'][:len(bdf)].astype(float)
    if len(perm_tab) != len(bdf):
        xp = pd.DataFrame({'logId': pe['logId'].astype(str), 'v': perm_tab})
        xp['ri'] = xp.groupby('logId').cumcount()
        perm_tab = bdf[['logId', 'ri']].merge(xp, on=['logId', 'ri'], how='left')['v'].values
    perm_s2d = 10 ** (0.4 * Lp(np.clip(d['PERM_reg'], *VR['PERM']))
                      + 0.6 * Lp(np.clip(perm_tab, *VR['PERM'])))
    return por_s2d, perm_s2d, sw_s2d, por_seeds, tm_seeds, sw_seeds


def main():
    out = PROJECT_ROOT / 'experiments/R62_reg_selector'
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    bdf = pd.DataFrame({'logId': d['logId'].astype(str)})
    bdf['ri'] = bdf.groupby('logId').cumcount()
    base = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')

    print('S2d...', flush=True)
    por_s2d, perm_s2d, sw_s2d, por_seeds, tm_seeds, sw_seeds = load_s2d(d, bdf)

    report = {}
    totals = {k: 0.0 for k in ['s2d', 'oracle_multi', 'selector', 'selector_blend']}

    for t in TARGETS:
        y = d[f'{t}_y'].astype(np.float64)
        g = d[f'{t}_gate'].astype(np.float64)
        v = valid_official(y, t) & np.isfinite(g)
        if t == 'POR':
            s2d = por_s2d
            cands = {
                'gbm': np.clip(d['POR_reg'].astype(float), *VR['POR']),
                'uf': base['POR_reg_uf'].values.astype(float),
                'tm': base['POR_reg_tm'].values.astype(float),
                'fus': base['POR_reg_fus'].values.astype(float),
                's2d': por_s2d,
            }
            for i, p in enumerate(por_seeds):
                cands[f'seed{i}'] = p
        elif t == 'SW':
            s2d = sw_s2d
            cands = {
                'gbm': np.clip(d['SW_reg'].astype(float), *VR['SW']),
                'uf': base['SW_reg_uf'].values.astype(float),
                'tm': base['SW_reg_tm'].values.astype(float),
                'fus': base['SW_reg_fus'].values.astype(float),
                's2d': sw_s2d,
            }
            for i, p in enumerate(tm_seeds):
                cands[f'tm{i}'] = p
        else:
            s2d = perm_s2d
            cands = {
                'gbm': np.clip(d['PERM_reg'].astype(float), *VR['PERM']),
                'uf': base['PERM_reg_uf'].values.astype(float),
                'tm': base['PERM_reg_tm'].values.astype(float),
                'fus': base['PERM_reg_fus'].values.astype(float),
                's2d': perm_s2d,
            }

        # validity across candidates
        for k in list(cands):
            vv = np.isfinite(cands[k])
            if t == 'PERM':
                vv &= (cands[k] > 0)
            v = v & vv

        yv, gv, fl = y[v], g[v], folds[v]
        cv = {k: np.clip(cands[k][v], *VR[t]) for k in cands}
        bnd = np.isclose(yv, BOUND[t])
        names = list(cv.keys())
        C = np.stack([cv[k] for k in names], 0)  # [M, N]

        # official scores per candidate
        S = np.stack([score(t, C[i], yv) for i in range(len(names))], 0)

        # oracle_multi on non-boundary (regression selection only; gate still snaps boundary)
        # Full pipeline: snap if gate>=thr else use selected reg
        thr, acc_s2d = search_threshold(gv, cv['s2d'], yv, t)
        acc_s2d = float(score(t, np.where(gv >= thr, BOUND[t], cv['s2d']), yv).mean())

        # best reg per point among candidates (for nb points)
        best_idx = np.argmax(S, 0)
        best_reg = C[best_idx, np.arange(len(yv))]
        acc_oracle_sel = float(score(t, np.where(gv >= thr, BOUND[t], best_reg), yv).mean())
        # true multi oracle also lets us snap optimally
        s_snap = score(t, np.full_like(yv, BOUND[t]), yv)
        s_best = S.max(0)
        # for full oracle: snap if s_snap > s_best
        acc_oracle_full = float(np.maximum(s_snap, s_best).mean())

        # features for selector: all candidate preds, spreads, gate, dist
        meta = [gv]
        for k in names:
            meta.append(cv[k])
            meta.append(np.abs(cv[k] - BOUND[t]))
        Cstack = np.stack([cv[k] for k in names], 0)
        meta.append(Cstack.std(0))
        meta.append(Cstack.max(0) - Cstack.min(0))
        # relative dists
        if t == 'PERM':
            for k in names:
                meta.append(np.abs(np.log10(np.maximum(cv[k], EPS) / BOUND[t])))
        else:
            tau = TAU[t]
            for k in names:
                meta.append(np.abs(cv[k] - BOUND[t]) / (tau * (np.abs(BOUND[t]) + EPS)))
        Xf = np.column_stack(meta).astype(np.float32)

        # Only train selector on points where we would NOT snap (use regression)
        # But snap decision depends on thr; use a conservative "likely reg" mask:
        # points with low gate OR we'll evaluate full pipeline with original thr.
        # Train on ALL points: target = best candidate index (among regs only).
        # At inference: if snap, ignore; else use predicted best reg.
        y_cls = best_idx.astype(int)

        oof_pick = np.zeros(len(yv), dtype=int)
        oof_score_pred = np.zeros((len(names), len(yv)), dtype=np.float32)
        for f in range(5):
            tr, vl = fl != f, fl == f
            clf = XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                min_child_weight=80, subsample=0.8, colsample_bytree=0.6,
                reg_lambda=5, tree_method='hist', max_bin=64,
                random_state=2026, n_jobs=8,
            )
            clf.fit(Xf[tr], y_cls[tr])
            oof_pick[vl] = clf.predict(Xf[vl])
            # also predict expected score of each candidate (regression)
            for mi in range(len(names)):
                reg = XGBRegressor(
                    n_estimators=250, max_depth=4, learning_rate=0.06,
                    min_child_weight=80, subsample=0.8, colsample_bytree=0.6,
                    reg_lambda=5, tree_method='hist', max_bin=64,
                    random_state=2026, n_jobs=8, objective='reg:absoluteerror',
                )
                reg.fit(Xf[tr], S[mi, tr])
                oof_score_pred[mi, vl] = reg.predict(Xf[vl])
            print(f'  {t} fold{f} pick_acc={np.mean(oof_pick[vl]==y_cls[vl]):.3f}', flush=True)

        # selected reg by classifier
        sel_reg = C[oof_pick, np.arange(len(yv))]
        acc_sel = float(score(t, np.where(gv >= thr, BOUND[t], sel_reg), yv).mean())

        # selected by predicted score (argmax of predicted scores)
        pick2 = np.argmax(oof_score_pred, 0)
        sel2 = C[pick2, np.arange(len(yv))]
        acc_sel2 = float(score(t, np.where(gv >= thr, BOUND[t], sel2), yv).mean())

        # blend: mix selected with s2d
        sel_blend = 0.5 * sel_reg + 0.5 * cv['s2d']
        acc_sb = float(score(t, np.where(gv >= thr, BOUND[t], sel_blend), yv).mean())

        # soft selection: weight by predicted scores (softmax)
        w = oof_score_pred - oof_score_pred.max(0, keepdims=True)
        w = np.exp(np.clip(w, -10, 0))
        w = w / (w.sum(0, keepdims=True) + 1e-8)
        soft_reg = (w * C).sum(0)
        acc_soft = float(score(t, np.where(gv >= thr, BOUND[t], soft_reg), yv).mean())

        report[t] = {
            's2d': acc_s2d, 'oracle_sel': acc_oracle_sel, 'oracle_full': acc_oracle_full,
            'cls_sel': acc_sel, 'score_sel': acc_sel2, 'soft_sel': acc_soft,
            'cls_blend': acc_sb, 'thr': thr, 'n': int(len(yv)),
            'pick_acc': float(np.mean(oof_pick == y_cls)),
            'best_model_frac': {names[i]: float(np.mean(best_idx == i)) for i in range(len(names))},
        }
        totals['s2d'] += TW[t] * acc_s2d
        totals['oracle_multi'] += TW[t] * acc_oracle_full
        totals['selector'] += TW[t] * max(acc_sel, acc_sel2, acc_soft)
        totals['selector_blend'] += TW[t] * max(acc_sb, acc_sel, acc_sel2, acc_soft)

        print(f"{t}: s2d={acc_s2d:.4f} oracle_sel={acc_oracle_sel:.4f} oracle_full={acc_oracle_full:.4f}", flush=True)
        print(f"     cls={acc_sel:.4f} score={acc_sel2:.4f} soft={acc_soft:.4f} blend={acc_sb:.4f} "
              f"pick_acc={report[t]['pick_acc']:.3f}", flush=True)

        np.savez_compressed(out / f'{t}.npz', gate=gv, y=yv, folds=fl,
                            s2d=cv['s2d'], sel_reg=sel_reg, best_idx=best_idx,
                            oof_pick=oof_pick, thr=thr)
        json.dump({'totals': {k: round(x * 100, 3) for k, x in totals.items()}, **report},
                  open(out / 'metrics.json', 'w'), indent=2)

    print('TOTALS', {k: round(x * 100, 3) for k, x in totals.items()})
    report['_totals_x100'] = {k: round(x * 100, 3) for k, x in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
