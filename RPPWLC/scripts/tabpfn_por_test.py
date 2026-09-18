"""One-off: TabPFN v2 (context, 10k) POR test predictions, cached to npz.

Usage:
    HF_ENDPOINT=... TABPFN_ALLOW_OFFLINE=1 python scripts/tabpfn_por_test.py
"""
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
from tabpfn3_regressor import build_matrix

OUT = PROJECT_ROOT / 'experiments' / 'R19_por_gain' / 'por_test.npz'


def main():
    if os.environ.get('TABPFN_ALLOW_OFFLINE') == '1':
        import tabpfn.browser_auth as _ba
        _ba.ensure_license_accepted = lambda hf_repo_id: True
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion as MV
    from src.preprocessing import prepare_all_wells, load_config

    cfg = load_config(); cfg['rich_features'] = True
    trw = load_wells(rich=True)
    Xtr, trlids, cols = build_matrix(trw, 'context', 'POR')
    tw = prepare_all_wells(PROJECT_ROOT / cfg['test_dir'], config=cfg, has_targets=False,
                           cache_dir=PROJECT_ROOT / 'cache' / 'test_wells_rich')
    Xte, tlids, tcols = build_matrix(tw, 'context', 'POR')
    cmap = {c: i for i, c in enumerate(tcols)}
    Xt = np.zeros((Xte.shape[0], len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in cmap:
            Xt[:, j] = Xte[:, cmap[c]]
    Xtr = np.nan_to_num(Xtr, nan=0.0); Xt = np.nan_to_num(Xt, nan=0.0)

    y = np.concatenate([np.asarray(trw[w]['targets']['POR'], float) for w in sorted(trw)])
    nb = np.isfinite(y) & (y >= 0) & (y <= 30) & ~np.isclose(y, BOUND['POR'])
    idx = np.where(nb)[0]; ids = trlids[idx]
    rng = np.random.default_rng(0)
    per = max(1, 10000 // len(np.unique(ids)))
    sel = np.concatenate([rng.choice(idx[ids == w], size=min(per, (ids == w).sum()), replace=False)
                          for w in np.unique(ids)])
    print(f"train ctx={len(sel)} test rows={len(Xt)}", flush=True)
    t0 = time.time()
    mdl = TabPFNRegressor.create_default_for_version(MV.V2, device='cuda')
    mdl.fit(Xtr[sel], np.log(np.maximum(y[sel], 0.0) + 0.01))
    print(f"fitted {time.time()-t0:.0f}s", flush=True)
    pred = np.empty(len(Xt), dtype=np.float32)
    for i in range(0, len(Xt), 16384):
        pred[i:i + 16384] = mdl.predict(Xt[i:i + 16384])
        print(f"  predicted {min(i+16384, len(Xt))}/{len(Xt)} {time.time()-t0:.0f}s", flush=True)
    por = np.clip(np.exp(pred) - 0.01, *VR['POR']).astype(np.float32)
    np.savez_compressed(OUT, logId=np.array(tlids), depth=np.array(
        [d for w in sorted(tw) for d in tw[w]['depth']]), por=por)
    print(f"saved {OUT}")


if __name__ == '__main__':
    main()
