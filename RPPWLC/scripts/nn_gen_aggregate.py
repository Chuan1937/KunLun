"""Aggregate Stage-1 (augmentation) runs into one comparison table.

Reads experiments/NN_Generalization/runs/*/metrics.json (+ per_well.csv) and
writes experiments/NN_Generalization/stage1_results.csv + .md.

Primary metrics (all on the dev fold, well-level, frozen gate for the total):
  val_sw_nb          SW non-boundary accuracy (checkpoint-selection metric)
  full_total         full total with frozen R1300 gate/POR/PERM + new SW
  full_total_delta   full_total - frozen_full_total_reference
  pos_wells          #val wells with positive SW non-boundary delta
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT / 'experiments' / 'NN_Generalization'
RUNS = ROOT / 'runs'


def collect():
    rows = []
    for d in sorted(RUNS.glob('*')):
        m = d / 'metrics.json'
        if not m.exists():
            continue
        mm = json.load(open(m))
        r = {
            'run': mm.get('experiment', d.name).split('/')[-1],
            'arm': d.name.split('_f')[0],
            'seed': mm.get('seed'), 'fold': mm.get('fold'),
            'feature_subset': mm.get('feature_subset'), 'aug': mm.get('aug'),
            'n_channels': mm.get('n_channels'),
            'val_sw_nb': mm.get('val_sw_nb'),
            'best_val_sw_nb': mm.get('best_val_sw_nb'),
            'best_epoch': mm.get('best_epoch'),
            'train_sw_nb_subset': mm.get('train_sw_nb_subset'),
            'full_total': mm.get('full_total_frozen_gate'),
            'frozen_total': mm.get('frozen_full_total_reference'),
            'full_total_delta': mm.get('full_total_delta'),
            'pos_wells': mm.get('per_well_positive'),
            'neg_wells': mm.get('per_well_negative'),
            'per_well_mean_delta': mm.get('per_well_mean_delta'),
        }
        pw = d / 'per_well.csv'
        if pw.exists():
            pdf = pd.read_csv(pw)
            r['n_val_wells'] = len(pdf)
            r['well_delta_low'] = float(pdf['delta'].min())
            r['well_delta_high'] = float(pdf['delta'].max())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'stage1_results'))
    args = ap.parse_args()
    df = collect()
    if df.empty:
        print('no runs found'); return
    df = df.sort_values(['feature_subset', 'aug', 'seed']).reset_index(drop=True)
    df.to_csv(args.out + '.csv', index=False)

    # summary by (subset, aug)
    g = df.groupby(['feature_subset', 'aug'], dropna=False)
    summ = g.agg(n=('seed', 'count'),
                 val_sw_nb=('val_sw_nb', 'mean'),
                 val_sw_nb_std=('val_sw_nb', 'std'),
                 full_total=('full_total', 'mean'),
                 full_total_std=('full_total', 'std'),
                 full_total_delta=('full_total_delta', 'mean'),
                 pos_wells=('pos_wells', 'mean')).round(4).reset_index()
    summ.to_csv(args.out + '_summary.csv', index=False)

    with open(args.out + '.md', 'w') as f:
        f.write('# Stage 1 — augmentation screen (dev fold)\n\n')
        f.write('## Per run\n\n')
        f.write(df.to_csv(index=False))
        f.write('\n\n## Summary by (feature_subset, aug)\n\n')
        f.write(summ.to_csv(index=False))
        f.write('\n')
    print(df.to_string(index=False))
    print()
    print(summ.to_string(index=False))
    print('\nwrote', args.out + '.csv / _summary.csv / .md')


if __name__ == '__main__':
    main()
