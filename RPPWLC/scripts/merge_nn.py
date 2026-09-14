"""Average multiple NN OOF/test dumps into one (gate mean, log-space reg mean).

All dumps must share the same row order (same fold_list, same wells).
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
warnings.filterwarnings('ignore')

TARGETS = ['POR', 'PERM', 'SW']
DELTA = {'POR': 0.01, 'SW': 1.0}


def logreg(t, v):
    return (np.log10(np.maximum(v, 1e-6)) if t == 'PERM'
            else np.log(np.maximum(v, 0.0) + DELTA[t]))


def invlogreg(t, lv):
    return (10 ** lv if t == 'PERM' else np.exp(lv) - DELTA[t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exps', required=True)
    ap.add_argument('--kind', choices=['oof', 'test'], default='oof')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    exps = [e for e in args.exps.split(',') if e]
    ds = []
    for e in exps:
        p = PROJECT_ROOT / 'experiments' / e / (
            'nn_oof.npz' if args.kind == 'oof' else 'nn_test_raw.npz')
        d = np.load(p, allow_pickle=True)
        ds.append(d)
    ref = ds[0]
    for d in ds[1:]:
        assert len(d['logId']) == len(ref['logId'])
        assert (np.array(d['logId']) == np.array(ref['logId'])).all()
        assert np.allclose(d['depth'], ref['depth'])

    out = {'logId': ref['logId'], 'depth': ref['depth']}
    if args.kind == 'oof':
        out['folds'] = ref['folds']
    for t in TARGETS:
        gate = np.mean([d[f'{t}_gate'] for d in ds], axis=0)
        lr = np.mean([logreg(t, d[f'{t}_reg']) for d in ds], axis=0)
        out[f'{t}_gate'] = gate.astype(np.float32)
        out[f'{t}_reg'] = invlogreg(t, lr).astype(np.float32)
        if args.kind == 'oof':
            out[f'{t}_y'] = ref[f'{t}_y']
    op = PROJECT_ROOT / args.out
    op.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(op, **out)
    print(f"merged {len(exps)} exps ({args.kind}) -> {op} rows={len(out['logId'])}")


if __name__ == '__main__':
    main()
