"""Stage 2 driver: pretraining vs random init, matched fine-tune harness.

All arms use the raw+maps+depth input (24 ch) and the incumbent fine-tune
protocol (sw_only, aug off, seed, fold 2).  Difference is only initialization /
budget, so any gap is attributable.

  P0_raw        random init, 60 epochs
  P1_raw        init from masked-recon pretraining, 60 epochs (uniform lr)
  P1_raw_slow   same but encoder lr scaled to 1/5 (probe, one seed)
  P2_raw_long   random init, 120 epochs (compute control)

Usage: python scripts/nn_gen_stage2.py --fold 2 --seeds 2026,42
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT / 'experiments' / 'NN_Generalization'
RUNS = ROOT / 'runs'
LOGS = ROOT / 'logs'
PRET = ROOT / 'pretrain'


def runs_for(fold, seed):
    ck = PRET / f'P1_recon_f{fold}_s{seed}.pt'
    base = ['--task', 'sw_only', '--aug', 'off', '--feature-subset', 'raw',
            '--fold', str(fold), '--seed', str(seed)]
    out = [
        ('P0_raw_rand', f'P0_raw_f{fold}_s{seed}', base + ['--epochs', '60']),
        ('P1_raw_pre', f'P1_raw_f{fold}_s{seed}',
         base + ['--epochs', '60', '--init-ckpt', str(ck)]),
        ('P2_raw_long', f'P2_raw_f{fold}_s{seed}', base + ['--epochs', '120']),
    ]
    if seed == 2026:
        out.append(('P1_raw_slow', f'P1_raw_slow_f{fold}_s{seed}',
                    base + ['--epochs', '60', '--init-ckpt', str(ck),
                            '--encoder-lr-scale', '0.2']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=2)
    ap.add_argument('--seeds', default='2026,42')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    queue = []
    for s in [int(x) for x in args.seeds.split(',')]:
        for arm, name, extra in runs_for(args.fold, s):
            queue.append((arm, name, s, extra))

    manifest = []
    for i, (arm, name, seed, extra) in enumerate(queue, 1):
        out = RUNS / name
        rec = {'run': name, 'arm': arm, 'fold': args.fold, 'seed': seed}
        if (out / 'metrics.json').exists() and not args.force:
            rec['status'] = 'skipped'; manifest.append(rec)
            print(f'[{i}/{len(queue)}] skip {name}'); continue
        cmd = [sys.executable, str(PROJECT / 'scripts' / 'train_sw.py')] + extra + \
              ['--exp', f'NN_Generalization/runs/{name}']
        log = LOGS / f'{name}.log'
        print(f'[{i}/{len(queue)}] run {name}')
        t0 = time.time()
        with open(log, 'w') as f:
            rc = subprocess.run(cmd, cwd=PROJECT, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        rec['status'] = 'ok' if rc == 0 else f'fail rc={rc}'
        rec['minutes'] = round((time.time() - t0) / 60, 1)
        manifest.append(rec)
        print(f'    -> {rec["status"]} ({rec["minutes"]} min)')
        json.dump(manifest, open(ROOT / 'stage2_manifest.json', 'w'), indent=2)
    json.dump(manifest, open(ROOT / 'stage2_manifest.json', 'w'), indent=2)
    print('done')


if __name__ == '__main__':
    main()
