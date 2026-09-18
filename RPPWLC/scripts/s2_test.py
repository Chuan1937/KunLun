"""S2/S2b test predictions: TabPFN v2 with extended context for POR and SW.

--long uses [0.5,2,8,16,32,50,100] m -> experiments/R28b_longctx_{por,sw}/_test.npz
default uses [0.5,2,8,16,32,50] m     -> experiments/R28_s2_multiscale_{por,sw}/_test.npz

Usage:
    HF_ENDPOINT=... TABPFN_ALLOW_OFFLINE=1 python scripts/s2_test.py [--long]
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

from oof_common import BOUND, VR, load_wells
from tabpfn3_regressor import build_matrix, CTX_METRES_EXT, CTX_METRES_EXT2


def run(target, fwd, inv, out_path, metres):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion as MV
    from src.preprocessing import prepare_all_wells, load_config
    cfg = load_config(); cfg['rich_features'] = True
    trw = load_wells(rich=True)
    Xtr, trlids, cols = build_matrix(trw, 'context', target, ctx_metres=metres)
    tw = prepare_all_wells(PROJECT_ROOT / cfg['test_dir'], config=cfg, has_targets=False,
                           cache_dir=PROJECT_ROOT / 'cache' / 'test_wells_rich')
    Xte, tlids, tcols = build_matrix(tw, 'context', target, ctx_metres=metres)
    cmap = {c: i for i, c in enumerate(tcols)}
    Xt = np.zeros((Xte.shape[0], len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in cmap:
            Xt[:, j] = Xte[:, cmap[c]]
    Xtr = np.nan_to_num(Xtr, nan=0.0); Xt = np.nan_to_num(Xt, nan=0.0)
    y = np.concatenate([np.asarray(trw[w]['targets'][target], float) for w in sorted(trw)])
    nb = np.isfinite(y) & (y >= VR[target][0]) & (y <= VR[target][1]) & ~np.isclose(y, BOUND[target])
    idx = np.where(nb)[0]; ids = trlids[idx]
    rng = np.random.default_rng(0); per = max(1, 10000 // len(np.unique(ids)))
    sel = np.concatenate([rng.choice(idx[ids == w], size=min(per, (ids == w).sum()), replace=False)
                          for w in np.unique(ids)])
    t0 = time.time()
    m = TabPFNRegressor.create_default_for_version(MV.V2, device='cuda')
    m.fit(Xtr[sel], fwd(y[sel]))
    pred = np.empty(len(Xt), dtype=np.float32)
    for i in range(0, len(Xt), 16384):
        pred[i:i + 16384] = m.predict(Xt[i:i + 16384])
    vals = np.clip(inv(pred), *VR[target]).astype(np.float32)
    depths = np.concatenate([np.asarray(tw[w]['depth']) for w in sorted(tw)])
    np.savez_compressed(out_path, logId=np.array(tlids), depth=depths, **{target: vals})
    print(f"{target}: nfeat={len(cols)} n={len(vals)} {time.time()-t0:.0f}s -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--long', action='store_true')
    args = ap.parse_args()
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    metres = CTX_METRES_EXT2 if args.long else CTX_METRES_EXT
    pref = 'R28b_longctx' if args.long else 'R28_s2_multiscale'
    run('POR', lambda z: np.log(np.maximum(z, 0.0) + 0.01), lambda z: np.exp(z) - 0.01,
        PROJECT_ROOT / f'experiments/{pref}_por/_test.npz', metres)
    run('SW', lambda z: np.log(np.maximum(z, 0.0) + 1.0), lambda z: np.exp(z) - 1.0,
        PROJECT_ROOT / f'experiments/{pref}_sw/_test.npz', metres)


if __name__ == '__main__':
    main()
