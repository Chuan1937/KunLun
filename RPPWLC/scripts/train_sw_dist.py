"""R15xx: conditional SW distribution head (first round: non-boundary only).

Learns p_nb(y|x) as a categorical distribution over K SW bins (edges uniform in
log(SW+1) from training non-boundary labels), trained by cross-entropy on true
non-boundary SW labels. The gate is reused (frozen) for the full output.

At inference we compare, on the SAME distribution/checkpoint:
  * mean output        a_mean = E[Y|x]
  * expected-official-score output  a* = argmax_a sum_k p_k s(a, c_k)

Usage:
    python scripts/train_sw_dist.py --fold 0 --exp R1510_sw_dist --bins 64
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'scripts'))
warnings.filterwarnings('ignore')

import yaml
from src.preprocessing import prepare_all_wells, load_config
from src.dataset import WellLogDataset, collate_fn
from src.inference import infer_well
from oof_common import off_acc
from train import EMA, compute_target_stats, get_channel_names, load_model

AUG_OFF = {'noise_std': 0.0, 'scale_range': [1.0, 1.0],
           'channel_dropout': 0, 'mask_prob': 0.0}


def kw_nb_score(y, v, b, pred):
    m = v & ~b & np.isfinite(pred)
    return float(off_acc(y[m], pred[m], 'SW').mean()), int(m.sum())


def expected_score_pred(P, centers):
    """a* = argmax_a sum_k P_k s(a, c_k). P:[N,K] centers:[K]"""
    C = centers.astype(np.float64)
    S = 1.0 - np.abs(C[:, None] - C[None, :]) / (0.05 * (C[None, :] + 1e-5))
    S = np.maximum(S, 0.0)              # [K(a), K(true)]
    E = P @ S.T                        # [N, K(a)]
    return C[E.argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--exp', default='R1510_sw_dist')
    ap.add_argument('--config', default='configs/e700m.yaml')
    ap.add_argument('--bins', type=int, default=64)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--val-every', type=int, default=2)
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--aux-reg', type=float, default=0.0)
    args = ap.parse_args()

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    tc = cfg['training']
    tc['max_epochs'] = args.epochs
    tc['curriculum_gate_epochs'] = 0
    cfg['model']['dist_bins'] = args.bins

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_config = load_config(); data_config['rich_features'] = True
    wells = prepare_all_wells(PROJECT_ROOT / data_config['train_dir'],
                              config=data_config, has_targets=True,
                              cache_dir=PROJECT_ROOT / 'cache' / 'train_wells_rich')
    folds_df = pd.read_csv(PROJECT_ROOT / 'folds' / 'folds.csv')
    wf = dict(zip(folds_df['logId'], folds_df['fold']))
    train_wells = {k: v for k, v in wells.items() if wf.get(k) != args.fold}
    val_wells = {k: v for k, v in wells.items() if wf.get(k) == args.fold}

    # bins from training non-boundary SW labels
    sw_tr = np.concatenate([train_wells[k]['targets']['SW'] for k in train_wells]).astype(np.float64)
    v_tr = np.concatenate([train_wells[k]['valid']['SW'] for k in train_wells]).astype(bool)
    b_tr = np.concatenate([train_wells[k]['boundaries']['SW'] for k in train_wells]).astype(bool)
    lab = sw_tr[v_tr & ~b_tr & np.isfinite(sw_tr)]
    t = np.log(np.maximum(lab, 0.0) + 1.0)
    edges = np.linspace(t.min(), t.max(), args.bins + 1)
    edges[0] -= 1e-6; edges[-1] += 1e-6
    mid = 0.5 * (edges[:-1] + edges[1:])
    centers = np.exp(mid) - 1.0
    centers_t = torch.tensor(centers, dtype=torch.float32)
    edges_t = torch.tensor(edges, dtype=torch.float32)
    # binning loss: replacing the true label by its bin centre
    binc = centers[np.clip(np.digitize(t, edges) - 1, 0, args.bins - 1)]
    binning_loss = float(off_acc(lab, binc, 'SW').mean())
    print(f"bins={args.bins} range=[{centers.min():.2f},{centers.max():.2f}] "
          f"binning_loss(1.0=perfect)={binning_loss:.4f} n_nb={len(lab)}")

    channel_names = get_channel_names(True)
    cfg['model']['in_channels'] = len(channel_names)
    stats = compute_target_stats(train_wells, wf, args.fold, data_config)
    sw_mu, sw_sig = stats['sw']['mu'], stats['sw']['sigma']
    centers_log_std = (np.log(np.maximum(centers, 0.0) + 1.0) - sw_mu) / sw_sig
    centers_log_std_t = torch.tensor(centers_log_std, dtype=torch.float32)
    from train import get_physical_indices
    train_ds = WellLogDataset(train_wells, channel_names, window=tc['window'],
                              crops_per_epoch=tc.get('crops_per_epoch', 3000),
                              augment=False, aug_config=AUG_OFF,
                              physical_indices=get_physical_indices(channel_names))
    train_loader = DataLoader(train_ds, batch_size=tc['batch_size'], shuffle=True,
                              num_workers=tc.get('num_workers', 4),
                              collate_fn=collate_fn, pin_memory=True, drop_last=True)

    out = PROJECT_ROOT / 'experiments' / args.exp
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
    total_steps = tc['max_epochs'] * len(train_loader)
    warm = int(total_steps * tc.get('warmup_ratio', 0.05))

    def lr_lambda(step):
        if step < warm:
            return step / max(1, warm)
        p = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + np.cos(np.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema = EMA(model, decay=tc.get('ema_decay', 0.999))

    def infer_val():
        Ps = []
        for lid, wd in val_wells.items():
            o = infer_well(model, wd, channel_names, window=tc['window'],
                           stride=tc['stride'], device=device, extra_keys=('sw_dist',))
            P = torch.softmax(torch.from_numpy(o['sw_dist']).T, dim=1).numpy()  # [N,K]
            Ps.append(P)
        return np.concatenate(Ps, 0)

    vy = np.concatenate([val_wells[k]['targets']['SW'] for k in val_wells]).astype(np.float64)
    vv = np.concatenate([val_wells[k]['valid']['SW'] for k in val_wells]).astype(bool)
    vb = np.concatenate([val_wells[k]['boundaries']['SW'] for k in val_wells]).astype(bool)

    best = {'score': -1, 'epoch': -1}; pc = 0
    patience = tc.get('early_stopping', 10) // max(1, args.val_every)
    log = []
    for epoch in range(tc['max_epochs']):
        model.train(); el = 0; nb = 0; t0 = time.time()
        for batch in train_loader:
            x = batch['x'].to(device)
            y = batch['targets']['SW'].to(device)
            bnd = batch['boundaries']['SW'].to(device)
            val = batch['valid']['SW'].to(device)
            y_safe = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            tgt = torch.log(torch.clamp(y_safe, min=0.0) + 1.0)
            idx = torch.bucketize(tgt, edges_t.to(device)) - 1
            idx = idx.clamp(0, args.bins - 1)
            mask = (val > 0.5) & (bnd < 0.5)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                preds = model(x)
            logits = preds['sw_dist'].permute(0, 2, 1).reshape(-1, args.bins).float()
            loss = F.cross_entropy(logits, idx.reshape(-1), reduction='none')
            loss = (loss * mask.reshape(-1).float()).sum() / mask.reshape(-1).float().sum().clamp(min=1)
            if args.aux_reg > 0:
                P = logits.softmax(1)
                mean_std = P @ centers_log_std_t.to(device)
                tgt_std = (tgt.reshape(-1) - sw_mu) / sw_sig
                aux = F.smooth_l1_loss(mean_std, tgt_std, reduction='none', beta=0.05)
                aux = (aux * mask.reshape(-1).float()).sum() / mask.reshape(-1).float().sum().clamp(min=1)
                loss = loss + args.aux_reg * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get('gradient_clip', 1.0))
            opt.step(); sched.step(); ema.update(model)
            el += loss.item(); nb += 1
        print(f"  ep{epoch}: loss={el/max(nb,1):.4f} {time.time()-t0:.0f}s", flush=True)
        if (epoch % args.val_every == 0) or (epoch == tc['max_epochs'] - 1):
            ema.apply(model)
            P = infer_val()
            mean_pred = P @ centers
            exp_pred = expected_score_pred(P, centers)
            s_mean, _ = kw_nb_score(vy, vv, vb, np.clip(mean_pred, 0, 100))
            s_exp, _ = kw_nb_score(vy, vv, vb, np.clip(exp_pred, 0, 100))
            ema.restore(model)
            log.append({'epoch': epoch, 'mean': s_mean, 'exp': s_exp})
            print(f"    val SW nb mean={s_mean:.4f} exp={s_exp:.4f}", flush=True)
            if s_mean > best['score']:
                best = {'score': s_mean, 'exp': s_exp, 'epoch': epoch}; pc = 0
                ema.apply(model)
                torch.save({'model_state_dict': model.state_dict(), 'config': cfg,
                            'target_stats': stats, 'channel_names': channel_names,
                            'centers': centers, 'edges': edges,
                            'epoch': epoch, 'val_mean': s_mean, 'val_exp': s_exp},
                           out / f'fold{args.fold}_best.pt')
                ema.restore(model)
            else:
                pc += 1
                if pc >= patience:
                    print(f"  early stop ep{epoch}", flush=True); break

    ck = torch.load(out / f'fold{args.fold}_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    P = infer_val()
    mean_pred = np.clip(P @ centers, 0, 100)
    exp_pred = np.clip(expected_score_pred(P, centers), 0, 100)
    bestbin = np.clip(centers[P.argmax(1)], 0, 100)
    res = {
        'experiment': args.exp, 'fold': args.fold, 'bins': args.bins,
        'binning_loss': binning_loss, 'n_nb_train': int(len(lab)),
        'best_epoch': best['epoch'],
        'val_sw_nb_mean': kw_nb_score(vy, vv, vb, mean_pred)[0],
        'val_sw_nb_exp_score': kw_nb_score(vy, vv, vb, exp_pred)[0],
        'val_sw_nb_best_bin': kw_nb_score(vy, vv, vb, bestbin)[0],
        'checkpoints': log,
    }
    json.dump(res, open(out / 'metrics.json', 'w'), indent=2, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != 'checkpoints'}, indent=2))
    print(f"saved {out/'metrics.json'}")


if __name__ == '__main__':
    main()
