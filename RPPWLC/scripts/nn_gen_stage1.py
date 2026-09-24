"""Stage 1 driver for the NN_Generalization series.

Screen augmentation arms on the dev fold (default 2), two seeds each:
  N0  rich  aug=on       (legacy augmentation, current architecture)
  N1  rich  aug=off      (incumbent config; reproduction anchor)
  C   core  aug=off      (matched control for the consistent arms)
  N2  core  aug=missing  (consistent missingness; updates observation mask)
  N3  core  aug=noise    (weak per-curve noise on observed values)

Runs are sequential; each writes to experiments/NN_Generalization/runs/<run>/.
Re-running is skipped if metrics.json already exists (unless --force).

Usage:
    python scripts/nn_gen_stage1.py --fold 2 --seeds 2026,42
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

ARMS = {
    'N0_rich_augon':  dict(feature_subset='rich', aug='on'),
    'N1_rich_augoff': dict(feature_subset='rich', aug='off'),
    'C_core_augoff':  dict(feature_subset='core', aug='off'),
    'N2_core_missing': dict(feature_subset='core', aug='missing'),
    'N3_core_noise':  dict(feature_subset='core', aug='noise'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=2)
    ap.add_argument('--seeds', default='2026,42')
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',')]
    arms = [a for a in args.arms.split(',') if a]
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    queue = []
    for arm in arms:
        for s in seeds:
            name = f'{arm}_f{args.fold}_s{s}'
            queue.append((name, arm, s))

    manifest = []
    for i, (name, arm, seed) in enumerate(queue, 1):
        cfg = ARMS[arm]
        out = RUNS / name
        metrics = out / 'metrics.json'
        rec = {'run': name, 'arm': arm, 'fold': args.fold, 'seed': seed, **cfg,
               'status': 'pending'}
        if metrics.exists() and not args.force:
            rec['status'] = 'skipped (exists)'
            manifest.append(rec)
            print(f'[{i}/{len(queue)}] skip {name}')
            continue
        cmd = [sys.executable, str(PROJECT / 'scripts' / 'train_sw.py'),
               '--task', 'sw_only', '--aug', cfg['aug'], '--fold', str(args.fold),
               '--seed', str(seed), '--feature-subset', cfg['feature_subset'],
               '--exp', f'NN_Generalization/runs/{name}']
        log = LOGS / f'{name}.log'
        t0 = time.time()
        rec['status'] = 'running'
        rec['cmd'] = ' '.join(cmd)
        manifest.append(rec)
        print(f'[{i}/{len(queue)}] run {name} -> {log}')
        with open(log, 'w') as f:
            rc = subprocess.run(cmd, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT).returncode
        rec['status'] = 'ok' if rc == 0 else f'fail rc={rc}'
        rec['minutes'] = round((time.time() - t0) / 60, 1)
        print(f'    -> {rec["status"]} ({rec["minutes"]} min)')
        json.dump(manifest, open(ROOT / 'stage1_manifest.json', 'w'), indent=2)

    json.dump(manifest, open(ROOT / 'stage1_manifest.json', 'w'), indent=2)
    print('done; manifest at', ROOT / 'stage1_manifest.json')


if __name__ == '__main__':
    main()
