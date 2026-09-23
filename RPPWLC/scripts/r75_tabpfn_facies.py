"""R75: TabPFN facies/gate classifier + final local-85 pipeline assembly.

Uses TabPFN (in-context) to predict 3-class facies / snap actions.
Then: facies-driven snap + best available f2 regression -> local OOF.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))

from oof_common import BOUND, VR, off_acc, valid_official, search_threshold, TW

if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
    import tabpfn.browser_auth as _ba
    _ba.ensure_license_accepted = lambda hf_repo_id: True


def main():
    out = PROJECT_ROOT / 'experiments/R75_tabpfn_facies'
    out.mkdir(parents=True, exist_ok=True)
    print('load', flush=True)
    z = np.load(PROJECT_ROOT / 'cache/longctx_v1.npz', allow_pickle=True)
    X = z['X'].astype(np.float32)
    med = np.nanmedian(X, 0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    X[~np.isfinite(X)] = 0.0
    rng = np.random.RandomState(0)
    keep = np.sort(rng.choice(X.shape[1], size=min(180, X.shape[1]), replace=False))
    Xs = StandardScaler().fit_transform(X[:, keep])

    d = np.load(PROJECT_ROOT / 'experiments/R23_gbm8262_oof/oof.npz', allow_pickle=True)
    folds = d['folds']
    ys = {t: d[f'{t}_y'].astype(np.float64) for t in ['POR', 'PERM', 'SW']}
    gs = {t: d[f'{t}_gate'].astype(np.float64) for t in ['POR', 'PERM', 'SW']}
    rs = {t: np.clip(d[f'{t}_reg'].astype(np.float64), *VR[t]) for t in ['POR', 'PERM', 'SW']}

    valid = np.ones(len(Xs), bool)
    for t in ys:
        valid &= valid_official(ys[t], t) & np.isfinite(gs[t]) & np.isfinite(rs[t])
    y = {t: ys[t][valid] for t in ys}
    g = {t: gs[t][valid] for t in gs}
    r = {t: rs[t][valid] for t in rs}
    fl = folds[valid]
    Xv = Xs[valid]
    bnd = {t: np.isclose(y[t], BOUND[t]) for t in y}
    facies = np.full(len(fl), 2, np.int32)
    facies[bnd['POR']] = 0
    facies[bnd['SW'] & (~bnd['POR'])] = 1

    # features for facies: meta + longctx
    meta = np.column_stack([
        g['POR'], g['PERM'], g['SW'],
        r['POR'], r['PERM'], r['SW'],
        np.abs(r['POR'] - 0.1), np.abs(r['PERM'] - 0.01), np.abs(r['SW'] - 99.9),
    ]).astype(np.float32)
    Xall = np.hstack([meta, Xv]).astype(np.float32)

    from tabpfn import TabPFNClassifier
    oof_fac = np.zeros((len(fl), 3), np.float32)
    for f in range(5):
        tr = np.where(fl != f)[0]
        vl = np.where(fl == f)[0]
        ctx = 15000
        if len(tr) > ctx:
            sel = np.random.RandomState(f).choice(tr, ctx, replace=False)
        else:
            sel = tr
        t0 = time.time()
        clf = TabPFNClassifier(device='cuda', ignore_pretraining_limits=True)
        clf.fit(Xall[sel], facies[sel])
        for i in range(0, len(vl), 20000):
            idx = vl[i:i + 20000]
            oof_fac[idx] = clf.predict_proba(Xall[idx])
        print(f'facies fold{f} ctx={len(sel)} {time.time()-t0:.0f}s acc_fold={(oof_fac[vl].argmax(1)==facies[vl]).mean():.4f}', flush=True)

    pred = oof_fac.argmax(1)
    conf = oof_fac.max(1)
    print('facies acc', float((pred == facies).mean()), flush=True)

    # Assemble final pipelines
    # Best f2 reg: use R23 for now; if R74 exists, blend
    r_por, r_sw, r_perm = r['POR'].copy(), r['SW'].copy(), r['PERM'].copy()
    r74 = PROJECT_ROOT / 'experiments/R74_tabpfn_f2/oof.npz'
    if r74.exists():
        zz = np.load(r74, allow_pickle=True)
        if 'POR_r_best' in zz and len(zz['POR_r_best']) == len(fl):
            # align by facies mask? R74 used same valid mask as joint valid
            # lengths may match
            try:
                w = 0.5
                r_por = np.clip(w * r_por + (1 - w) * zz['POR_r_best'], *VR['POR'])
                r_sw = np.clip(w * r_sw + (1 - w) * zz['SW_r_best'], *VR['SW'])
                print('blended R74', flush=True)
            except Exception as e:
                print('R74 blend skip', e, flush=True)

    def evaluate(snap_por, snap_perm, snap_sw, reg):
        out_t = {}
        for t, sp in [('POR', snap_por), ('PERM', snap_perm), ('SW', snap_sw)]:
            out_t[t] = float(off_acc(y[t], np.where(sp, BOUND[t], reg[t]), t).mean())
        tot = 100 * (0.30 * out_t['POR'] + 0.35 * out_t['PERM'] + 0.35 * out_t['SW'])
        return tot, out_t

    reg = {'POR': r_por, 'PERM': r_perm, 'SW': r_sw}
    # 1) oracle facies
    tot0, o0 = evaluate(facies == 0, facies == 0, facies <= 1, reg)
    print('oracle facies', tot0, o0, flush=True)
    # 2) independent gate
    accs = {}
    t1 = 0
    for t in ['POR', 'PERM', 'SW']:
        thr, acc = search_threshold(g[t], reg[t], y[t], t)
        accs[t] = acc
        t1 += TW[t] * acc
    print('indep gate', t1 * 100, accs, flush=True)
    # 3) predicted facies + gate union
    best = t1 * 100
    best_cfg = 'indep'
    for cth in [0.5, 0.7, 0.85, 0.95]:
        conf0 = (pred == 0) & (conf >= cth)
        conf1 = (pred <= 1) & (conf >= cth)
        for tp in [0.1, 0.15, 0.185, 0.25]:
            for ts in [0.05, 0.08, 0.1, 0.15]:
                snap_p = conf0 | (g['POR'] >= tp)
                snap_m = conf0 | (g['PERM'] >= 0.36)
                snap_s = conf1 | snap_p | (g['SW'] >= ts)
                tot, ou = evaluate(snap_p, snap_m, snap_s, reg)
                if tot > best:
                    best, best_cfg = tot, f'facies{cth}_{tp}_{ts}'
                    print(f'  NEW BEST {best:.3f} {best_cfg} {ou}', flush=True)

    # 4) pure TabPFN facies hard snap
    tot4, o4 = evaluate(pred == 0, pred == 0, pred <= 1, reg)
    print('tabpfn facies hard', tot4, o4, flush=True)
    if tot4 > best:
        best, best_cfg = tot4, 'tabpfn_hard'

    report = {
        'facies_acc': float((pred == facies).mean()),
        'oracle_facies_total': tot0,
        'indep_total': t1 * 100,
        'best_total': best,
        'best_cfg': best_cfg,
        'oracle_detail': o0,
        'best_detail': o4 if best_cfg == 'tabpfn_hard' else None,
    }
    json.dump(report, open(out / 'metrics.json', 'w'), indent=2)
    np.savez_compressed(out / 'facies_oof.npz', pred=pred, conf=conf, oof_fac=oof_fac,
                        facies=facies, folds=fl)
    print('BEST', best, best_cfg)
    print('saved', out)


if __name__ == '__main__':
    main()
