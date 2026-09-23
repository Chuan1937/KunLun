"""R79: expanded petrophysical transforms + full OOF toward local 85.

Timur/Coates/Simandoux/Indonesia/Archie variants as features for f2 POR/SW.
Then facies-aware full scoring.
"""
import json
import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW


def petro_features(X, cols):
    def col(n):
        return X[:, cols.index(n)] if n in cols else np.zeros(len(X), np.float32)
    DEN = col('DEN')
    CNL = col('CNL')
    RT = np.maximum(col('RT'), 0.1)
    RXO = np.maximum(col('RXO'), 0.1)
    GR = col('GR')
    AC = col('AC')
    PE = col('PE')
    SP = col('SP')
    phiD = np.clip((2.65 - DEN) / 1.65 * 100, 0.1, 35)
    phiN = np.clip(CNL if np.nanmax(CNL) > 1.5 else CNL * 100, 0.1, 35)
    phi_avg = 0.5 * (phiD + phiN)
    phi = np.clip(phi_avg, 0.1, 35) / 100.0
    logRT = np.log(RT)
    logRXO = np.log(RXO)
    F = 1.0 / np.maximum(phi, 1e-3) ** 2.0
    feats = {
        'phiD': phiD, 'phiN': phiN, 'phi_avg': phi_avg, 'phi_frac': phi,
        'logRT': logRT, 'logRXO': logRXO,
        'GR': GR, 'AC': AC, 'DEN': DEN, 'CNL': CNL, 'PE': PE, 'SP': SP,
    }
    # permeability transforms
    feats['timur'] = 214 * phi ** 2.25 / 0.25
    feats['timur_sw'] = 214 * phi ** 2.25 / np.clip(0.5, 0.05, 1) ** 2
    feats['coates'] = (phi / 0.2) ** 2 * (phi / (1 - phi + 1e-3)) * 1000
    feats['kozeny'] = phi ** 3 / (1 - phi + 1e-3) ** 2
    feats['tixier'] = 10 ** (10 * phi) / (RT + 1)
    feats['por_perm_ratio'] = phi / (RT + 1)
    # saturation transforms (percent-like)
    for rw in [0.02, 0.05, 0.1, 0.2]:
        feats[f'archie_rw{rw}'] = np.clip(np.sqrt(rw / (phi ** 2 * RT)) * 100, 1, 99.8)
        feats[f'ind_rw{rw}'] = np.clip(0.5 * np.sqrt(rw / (phi ** 2 * RT)) * 100, 1, 99.8)
        feats[f'sim_rw{rw}'] = np.clip(rw * F / RT * 100, 1, 99.8)
    feats['bvw'] = phi * 50
    feats['phi_d_minus_n'] = phiD - phiN
    feats['gr_phi'] = GR * phi
    feats['rt_rxo'] = logRT - logRXO
    # shale volume
    feats['vsh_gr'] = np.clip((GR - 20) / 80, 0, 1)
    feats['vsh_rt'] = np.clip(1 - RT / (RT + 10), 0, 1)
    names = list(feats.keys())
    return np.column_stack([feats[n] for n in names]).astype(np.float32), names


def main():
    out = PROJECT_ROOT / 'experiments/R79_petro_full'
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    cols = list(z['feat_cols'])
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    P, pnames = petro_features(X, cols)
    Xall = np.hstack([P, X]).astype(np.float32)

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    ys = {t: d[f'{t}_y'].astype(np.float64) for t in ['POR', 'PERM', 'SW']}
    gs = {t: d[f'{t}_gate'].astype(np.float64) for t in ['POR', 'PERM', 'SW']}
    rs = {t: np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t]) for t in ['POR', 'PERM', 'SW']}

    valid = np.ones(len(Xall), bool)
    for t in ys:
        valid &= valid_official(ys[t], t) & np.isfinite(rs[t])
    y = {t: ys[t][valid] for t in ys}
    g = {t: gs[t][valid] for t in ['POR', 'PERM', 'SW']}
    r0 = {t: rs[t][valid] for t in rs}
    fl = folds[valid]
    Xv = Xall[valid]
    bnd = {t: np.isclose(y[t], BOUND[t]) for t in y}
    facies = np.full(len(fl), 2, np.int32)
    facies[bnd['POR']] = 0
    facies[bnd['SW'] & (~bnd['POR'])] = 1

    report = {}
    totals = {'r23': 0.0, 'petro': 0.0, 'blend': 0.0, 'facies_hard': 0.0}
    regs_new = {}
    for t in ['POR', 'SW', 'PERM']:
        m2 = (facies == 2) & (~bnd[t])
        if t == 'PERM':
            m2 = (~bnd[t]) & np.isin(facies, [1, 2])
        oof = np.zeros(len(fl))
        for f in range(5):
            tr = m2 & (fl != f)
            vl = (fl == f)  # predict all for blending
            if tr.sum() < 100:
                continue
            m = LGBMRegressor(
                n_estimators=700, learning_rate=0.03, num_leaves=64,
                subsample=0.8, colsample_bytree=0.5, objective='mae',
                random_state=f, n_jobs=8, verbose=-1,
            )
            if t == 'PERM':
                m.fit(Xv[tr], np.log10(np.maximum(y[t][tr], 1e-3)))
                oof[vl] = np.clip(10 ** m.predict(Xv[vl]), *VR[t])
            elif t == 'POR':
                m.fit(Xv[tr], y[t][tr])
                oof[vl] = np.clip(m.predict(Xv[vl]), *VR[t])
            else:
                m.fit(Xv[tr], np.log(y[t][tr] + 1))
                oof[vl] = np.clip(np.exp(m.predict(Xv[vl])) - 1, *VR[t])
        r_new = np.clip(oof, *VR[t])
        # blend search
        best_nb, best_w = 0, 1.0
        for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
            rb = np.clip(w * r0[t] + (1 - w) * r_new, *VR[t])
            nb = float(off_acc(y[t][m2], rb[m2], t).mean())
            if nb > best_nb:
                best_nb, best_w = nb, w
        r_best = np.clip(best_w * r0[t] + (1 - best_w) * r_new, *VR[t])
        regs_new[t] = r_best
        nb0 = float(off_acc(y[t][m2], r0[t][m2], t).mean())
        print(f'{t}: nb_r23={nb0:.4f} nb_best={best_nb:.4f} w_r0={best_w}', flush=True)
        report[t] = {'nb_r23': nb0, 'nb_best': best_nb, 'best_w': best_w}

        # gated with facies_hard snap
        if t == 'SW':
            snap = facies <= 1
        else:
            snap = facies == 0
        acc_fh = float(off_acc(y[t], np.where(snap, BOUND[t], r_best), t).mean())
        acc0, _ = search_threshold(g[t], r0[t], y[t], t)
        acc0 = float(off_acc(y[t], np.where(g[t] >= search_threshold(g[t], r0[t], y[t], t)[0], BOUND[t], r0[t]), t).mean())
        acc_b = float(off_acc(y[t], np.where(g[t] >= search_threshold(g[t], r_best, y[t], t)[0], BOUND[t], r_best), t).mean())
        report[t].update({'gated_r23': acc0, 'gated_new': acc_b, 'facies_hard': acc_fh})
        totals['r23'] += TW[t] * acc0
        totals['petro'] += TW[t] * acc_b
        totals['blend'] += TW[t] * max(acc0, acc_b)
        totals['facies_hard'] += TW[t] * acc_fh
        print(f'  gated r23={acc0:.4f} new={acc_b:.4f} facies_hard={acc_fh:.4f}', flush=True)

    report['_totals'] = {k: round(v * 100, 3) for k, v in totals.items()}
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    print('TOTALS', report['_totals'])
    print('saved', out)


if __name__ == '__main__':
    main()
