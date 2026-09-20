"""Generate TabPFN extended-context test predictions for arbitrary sample seeds.

Usage:
    HF_ENDPOINT=... TABPFN_ALLOW_OFFLINE=1 python scripts/s2_test_seeds.py \
        --target POR --ctx ext2 --seeds 1,2,3 --out experiments/R45_tta_test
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
from tabpfn3_regressor import build_matrix, CTX_METRES_EXT, CTX_METRES_EXT2, CTX_METRES_EXT3


def run(target, fwd, inv, out_dir, metres, seeds):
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
    depths = np.concatenate([np.asarray(tw[w]['depth']) for w in sorted(tw)])
    for s in seeds:
        rng = np.random.default_rng(2026 + s)
        per = max(1, 10000 // len(np.unique(ids)))
        sel = np.concatenate([rng.choice(idx[ids == w], size=min(per, (ids == w).sum()), replace=False)
                              for w in np.unique(ids)])
        t0 = time.time()
        m = TabPFNRegressor.create_default_for_version(MV.V2, device='cuda')
        m.fit(Xtr[sel], fwd(y[sel]))
        pred = np.empty(len(Xt), dtype=np.float32)
        for i in range(0, len(Xt), 16384):
            pred[i:i + 16384] = m.predict(Xt[i:i + 16384])
        vals = np.clip(inv(pred), *VR[target]).astype(np.float32)
        np.savez_compressed(out_dir / f'{target}_seed{s}_test.npz', logId=np.array(tlids), depth=depths,
                            **{target: vals})
        print(f"{target} seed{s}: nfeat={len(cols)} n={len(vals)} {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True, choices=['POR', 'SW'])
    ap.add_argument('--ctx', default='ext2', choices=['ext', 'ext2', 'ext3'])
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('--out', default='experiments/R45_tta_test')
    args = ap.parse_args()
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    metres = {'ext': CTX_METRES_EXT, 'ext2': CTX_METRES_EXT2, 'ext3': CTX_METRES_EXT3}[args.ctx]
    out = PROJECT_ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    if args.target == 'POR':
        run('POR', lambda z: np.log(np.maximum(z, 0.0) + 0.01), lambda z: np.exp(z) - 0.01,
            out, metres, [int(x) for x in args.seeds.split(',')])
    else:
        run('SW', lambda z: np.log(np.maximum(z, 0.0) + 1.0), lambda z: np.exp(z) - 1.0,
            out, metres, [int(x) for x in args.seeds.split(',')])


if __name__ == '__main__':
    main()
