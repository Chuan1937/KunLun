"""TabPFN with large context on all targets.
Uses cached features directly to avoid data loading overhead.
"""
import sys, time, os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')
os.environ['TABPFN_ALLOW_OFFLINE'] = '1'
import tabpfn.browser_auth as _ba
_ba.ensure_license_accepted = lambda hf_repo_id: True

from oof_common import off_acc, BOUND, TARGETS, TW, VR, search_threshold
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

def load_cached_features(cache_dir, prefix='ch_'):
    """Load features from cached npz files."""
    import glob
    files = sorted(glob.glob(str(cache_dir / '*.npz')))
    d0 = np.load(files[0], allow_pickle=True)
    keys = sorted([k for k in d0.keys() if k.startswith(prefix)])
    
    Xs, well_ids = [], []
    for f in files:
        d = np.load(f)
        N = len(d['depth'])
        Xs.append(np.stack([d[k] for k in keys], axis=1))
        well_ids.extend([Path(f).stem] * N)
    return np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0), np.array(well_ids), keys


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default='PERM', choices=['POR', 'PERM', 'SW'])
    ap.add_argument('--context', type=int, default=50000)
    ap.add_argument('--version', default='V2', choices=['V2', 'V3'])
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    
    target = args.target
    context = args.context
    run_folds = [int(x) for x in args.folds.split(',')]
    out_dir = PROJECT_ROOT / (args.out or f'experiments/R21_tabpfn_{target.lower()}_{args.version.lower()}_ctx{context}')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f'Target: {target}, Context: {context}, Version: {args.version}')
    print('Loading cached features...')
    X, well_ids, feat_keys = load_cached_features(PROJECT_ROOT / 'cache' / 'train_wells_rich')
    print(f'X={X.shape}, features={len(feat_keys)}, wells={len(set(well_ids))}')
    
    # Load labels and folds from selector
    sb = pd.read_parquet(PROJECT_ROOT / 'experiments/R1300_selector/selector_base.parquet')
    sb['logId'] = sb['logId'].astype(str)
    folds = sb['fold'].values
    y = sb[f'{target}_y'].values
    valid = sb[f'{target}_valid'].values
    bnd = sb[f'{target}_bnd'].values
    nb = valid & ~bnd & np.isfinite(y)
    
    assert len(X) == len(sb), f'Row mismatch: {len(X)} vs {len(sb)}'
    
    # Transform
    if target == 'PERM':
        fwd = lambda z: np.log10(np.maximum(z, 1e-5))
        inv = lambda z: 10 ** z
    elif target == 'POR':
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
        inv = lambda z: np.exp(z) - 0.01
    else:
        fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
        inv = lambda z: np.exp(z) - 1.0
    
    X = np.nan_to_num(X, nan=0.0)
    tp_pred = np.full(len(X), np.nan)
    
    ver = ModelVersion[args.version]
    meta = {}
    
    for f in run_folds:
        tr = nb & (folds != f)
        te = valid & (folds == f)
        tr_idx = np.where(tr)[0]
        
        # Subsample to context size
        rng = np.random.default_rng(2026 + f)
        if len(tr_idx) > context:
            lid_tr = well_ids[tr_idx]
            unique_wells = np.unique(lid_tr)
            per_well = max(1, context // len(unique_wells))
            chosen = []
            for w in unique_wells:
                idx = tr_idx[lid_tr == w]
                chosen.append(rng.choice(idx, size=min(per_well, len(idx)), replace=False))
            tr_idx = np.concatenate(chosen)
            if len(tr_idx) > context:
                tr_idx = rng.choice(tr_idx, size=context, replace=False)
        
        te_idx = np.where(te)[0]
        Xtr, ytr = X[tr_idx], fwd(y[tr_idx])
        
        import torch; torch.cuda.empty_cache()
        t0 = time.time()
        mdl = TabPFNRegressor(device='cuda', ignore_pretraining_limits=True)
        mdl.fit(Xtr, ytr)
        fit_time = time.time() - t0
        
        t0 = time.time()
        chunk = 8192
        for i in range(0, len(te_idx), chunk):
            idx = te_idx[i:i + chunk]
            tp_pred[idx] = np.clip(inv(mdl.predict(X[idx])), *VR[target])
        pred_time = time.time() - t0
        
        del mdl; torch.cuda.empty_cache()
        
        # Fold metrics
        te_nb = te & ~bnd
        acc_tp = float(off_acc(y[te_nb], tp_pred[te_nb], target).mean())
        acc_fz = float(off_acc(y[te_nb], np.clip(sb[f'{target}_reg_fus'].values[te_nb], *VR[target]), target).mean())
        print(f'  fold{f}: ctx={len(tr_idx)} fit={fit_time:.0f}s pred={pred_time:.0f}s '
              f'tabpfn={acc_tp:.4f} fus={acc_fz:.4f} delta={acc_tp-acc_fz:+.4f}')
        meta[f'fold{f}'] = {'tabpfn': acc_tp, 'fus': acc_fz, 'delta': acc_tp-acc_fz,
                            'fit_s': fit_time, 'pred_s': pred_time, 'n_ctx': len(tr_idx)}
    
    # Full evaluation
    ev = valid & np.isin(folds, run_folds)
    nb_ev = nb & np.isin(folds, run_folds)
    acc_tp = float(off_acc(y[nb_ev], tp_pred[nb_ev], target).mean())
    acc_fz = float(off_acc(y[nb_ev], np.clip(sb[f'{target}_reg_fus'].values[nb_ev], *VR[target]), target).mean())
    
    # Full score with gate
    gate = sb[f'{target}_gate_fus'].values
    thrs = {}
    for f in sorted(np.unique(folds)):
        fit = ev & (folds != f)
        thr, _ = search_threshold(gate[fit], tp_pred[fit], y[fit], target)
        thrs[int(f)] = thr
    thr_pt = np.array([thrs[int(f)] for f in folds])
    pred_final = np.where(gate >= thr_pt, BOUND[target], tp_pred)
    full_acc = float(off_acc(y[ev], pred_final[ev], target).mean())
    
    # Fus baseline
    thrs_fz = {}
    fus_reg = np.clip(sb[f'{target}_reg_fus'].values, *VR[target])
    for f in sorted(np.unique(folds)):
        fit = ev & (folds != f)
        thr, _ = search_threshold(gate[fit], fus_reg[fit], y[fit], target)
        thrs_fz[int(f)] = thr
    thr_fz_pt = np.array([thrs_fz[int(f)] for f in folds])
    pred_fz = np.where(gate >= thr_fz_pt, BOUND[target], fus_reg)
    full_acc_fz = float(off_acc(y[ev], pred_fz[ev], target).mean())
    
    results = {
        'target': target, 'version': args.version, 'context': context,
        'nb_tabpfn': acc_tp, 'nb_fus': acc_fz, 'nb_delta': acc_tp - acc_fz,
        'full_tabpfn': full_acc, 'full_fus': full_acc_fz,
        'full_delta': full_acc - full_acc_fz,
        'contrib_tabpfn': TW[target] * full_acc * 100,
        'contrib_fus': TW[target] * full_acc_fz * 100,
        'contrib_delta': TW[target] * (full_acc - full_acc_fz) * 100,
        'folds': meta
    }
    
    print(f'\n{target} Summary (context={context}):')
    print(f'  nb_acc: tabpfn={acc_tp:.4f} fus={acc_fz:.4f} delta={acc_tp-acc_fz:+.4f}')
    print(f'  full_acc: tabpfn={full_acc:.4f} fus={full_acc_fz:.4f} delta={full_acc-full_acc_fz:+.4f}')
    print(f'  contrib delta: {results["contrib_delta"]:+.3f} pts')
    
    json.dump(results, open(out_dir / 'metrics.json', 'w'), indent=2, default=float)
    np.savez_compressed(out_dir / 'oof.npz',
                        tabpfn_reg=tp_pred, fus_reg=fus_reg,
                        gate=gate, y=y, valid=valid, bnd=bnd, folds=folds,
                        logId=sb['logId'].values, depth=sb['DEPTH'].values)
    print(f'Saved to {out_dir}')


if __name__ == '__main__':
    main()
