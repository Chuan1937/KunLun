"""Dump fold-averaged NN test predictions (raw gate/reg) for hybrid fusion."""
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import train as T
from src.preprocessing import clean_and_prepare, load_well, load_config
from src.inference import infer_well
from src.postprocess import inverse_transform_preds

TARGETS = ['POR', 'PERM', 'SW']
EXP = sys.argv[1] if len(sys.argv) > 1 else 'E501T_rich_norm_uformer'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
exp_dir = PROJECT_ROOT / 'experiments' / EXP
ckpt_paths = sorted(exp_dir.glob('fold*_best.pt'))
assert ckpt_paths, f'no checkpoints in {exp_dir}'
first = torch.load(ckpt_paths[0], map_location='cpu', weights_only=False)
is_rich = bool(first['config'].get('rich_features'))

data_config = load_config()
if is_rich:
    data_config['rich_features'] = True

loaded = []
for cp in ckpt_paths:
    ck = torch.load(cp, map_location=device, weights_only=False)
    model = T.load_model(ck['config'], device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    cnames = ck.get('channel_names', T.get_channel_names(is_rich))
    loaded.append((ck, model, cnames))
    print(f"loaded {cp.name}")

test_files = sorted((PROJECT_ROOT / data_config['test_dir']).glob('*.txt'))
gate_acc = {t: [] for t in TARGETS}
reg_acc = {t: [] for t in TARGETS}
lids, depths = [], []
for fp in test_files:
    df = load_well(fp)
    wd = clean_and_prepare(df, data_config, has_targets=False)
    g = {t: None for t in TARGETS}
    rl = {t: None for t in TARGETS}
    for ck, model, cnames in loaded:
        cfg, stats = ck['config'], ck['target_stats']
        out = infer_well(model, wd, cnames, window=cfg['training']['window'],
                         stride=cfg['training']['stride'], device=device)
        inv = inverse_transform_preds(out, stats)
        for t in TARGETS:
            gg = out[f'gate_{t.lower()}']
            g[t] = gg if g[t] is None else g[t] + gg
            rr = np.maximum(inv[f'reg_{t.lower()}'], 1e-6)
            lr = (np.log10(rr) if t == 'PERM'
                  else np.log(np.maximum(rr, 0) + (0.01 if t == 'POR' else 1.0)))
            rl[t] = lr if rl[t] is None else rl[t] + lr
    n = len(loaded)
    for t in TARGETS:
        gate_acc[t].append(g[t] / n)
        lr = rl[t] / n
        reg_acc[t].append(10 ** lr if t == 'PERM'
                           else np.exp(lr) - (0.01 if t == 'POR' else 1.0))
    lids.extend([fp.stem] * len(wd['depth']))
    depths.append(wd['depth'])
    print(f"  {fp.stem} done")

out = {'logId': np.array(lids), 'depth': np.concatenate(depths)}
for t in TARGETS:
    out[f'{t}_gate'] = np.concatenate(gate_acc[t])
    out[f'{t}_reg'] = np.concatenate(reg_acc[t])
np.savez_compressed(exp_dir / 'nn_test_raw.npz', **out)
print(f"saved {exp_dir / 'nn_test_raw.npz'}")
