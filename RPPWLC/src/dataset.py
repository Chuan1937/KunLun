"""PyTorch Dataset for well log sequences.
Each well is a continuous 1D multi-channel signal.
Training uses random crops; validation uses sliding windows."""
import numpy as np
import torch
from torch.utils.data import Dataset
import random


BASE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT',
               'DEVI', 'BIT']
ROLL_COLS = ['GR', 'DEN', 'CNL', 'AC', 'RT', 'RXO']
ROLL_WINDOWS = [5, 21, 51]


def _recompute_wz(x, channel_names, base_names, wz_stats):
    """Recompute per-well robust z-scores from the perturbed base rows."""
    idx = {n: i for i, n in enumerate(channel_names)}
    for c in base_names:
        n = f'{c}_wz'
        if n not in idx:
            continue
        med, mad = wz_stats.get(c, (0.0, 0.0))
        if mad > 1e-8:
            x[idx[n]] = np.clip((x[idx[c]] - med) / (1.4826 * mad),
                                -8, 8).astype(np.float32)
        else:
            x[idx[n]] = 0.0


def _recompute_context(x, channel_names, full_series, start, end):
    """Recompute rolling/derivative context from the perturbed full-well series.

    Uses the full well for side context so the crop edges stay unbiased.
    """
    import pandas as pd
    idx = {n: i for i, n in enumerate(channel_names)}
    for col in ROLL_COLS:
        if col not in full_series:
            continue
        s = pd.Series(full_series[col])
        for w in ROLL_WINDOWS:
            roll = s.rolling(w, center=True, min_periods=1)
            k = f'{col}_r{w}_mean'
            if k in idx:
                x[idx[k]] = roll.mean().to_numpy()[start:end].astype(np.float32)
            k = f'{col}_r{w}_std'
            if k in idx:
                x[idx[k]] = roll.std().fillna(0).to_numpy()[start:end].astype(np.float32)
    for col in ROLL_COLS:
        if col not in full_series:
            continue
        v = full_series[col]
        k = f'{col}_d1'
        if k in idx:
            x[idx[k]] = np.diff(v, prepend=v[0])[start:end].astype(np.float32)


def _recompute_derived(x, channel_names):
    """Recompute pointwise derived channels from the current base rows (in place).

    Only the derived channels that are pure pointwise functions of base curves
    are touched; this keeps base and derived mutually consistent after an
    augmentation step.
    """
    idx = {n: i for i, n in enumerate(channel_names)}

    def base(name):
        return x[idx[name]] if name in idx else None

    rt, rxo = base('RT'), base('RXO')
    cal, bit = base('CAL'), base('BIT')
    den, cnl = base('DEN'), base('CNL')
    eps = 1e-6
    if 'log_RT' in idx and rt is not None:
        x[idx['log_RT']] = np.log1p(np.maximum(rt, 0))
    if 'log_RXO' in idx and rxo is not None:
        x[idx['log_RXO']] = np.log1p(np.maximum(rxo, 0))
    if 'log_RT_RXO_ratio' in idx and rt is not None and rxo is not None:
        x[idx['log_RT_RXO_ratio']] = np.log(
            np.maximum(rt, eps) / np.maximum(rxo, eps))
    if 'CAL_minus_BIT' in idx and cal is not None and bit is not None:
        x[idx['CAL_minus_BIT']] = cal - bit
    if 'DEN_x_CNL' in idx and den is not None and cnl is not None:
        x[idx['DEN_x_CNL']] = den * cnl
    return x


class WellLogDataset(Dataset):
    """Training dataset: random crops from wells."""

    def __init__(self, wells, channel_names, window=2048, crops_per_epoch=2500,
                 augment=True, aug_config=None, physical_indices=None,
                 aug_mode='legacy', sample_interval=0.1, phys_ranges=None,
                 noise_scale=None):
        self.wells = wells
        self.channel_names = channel_names
        self.window = window
        self.crops_per_epoch = crops_per_epoch
        self.augment = augment
        self.aug_config = aug_config or {}
        self.physical_indices = physical_indices
        self.aug_mode = aug_mode
        self.sample_interval = sample_interval
        self.phys_ranges = phys_ranges or {}
        self.noise_scale = noise_scale or {}
        # index bookkeeping for consistent augmentation
        self.idx = {n: i for i, n in enumerate(channel_names)}
        self.base_idx = [self.idx[c] for c in BASE_CURVES if c in self.idx]
        self.base_names = [c for c in BASE_CURVES if c in self.idx]
        self.mask_idx = {c: self.idx[f'{c}_mask']
                         for c in BASE_CURVES if f'{c}_mask' in self.idx}
        self.has_context = any(f'{c}_r5_mean' in self.idx for c in ROLL_COLS)
        # per-well fill value + robust z stats, for consistent augmentation
        self.fill = {}
        self.wz_stats = {}
        for log_id, data in wells.items():
            self.fill[log_id] = {c: float(np.nanmedian(data['channels'][c]))
                                 for c in self.base_names
                                 if c in data['channels']}
            st = {}
            for c in self.base_names:
                if c not in data['channels']:
                    continue
                v = data['channels'][c]
                med = float(np.nanmedian(v))
                st[c] = (med, float(np.nanmedian(np.abs(v - med))))
            self.wz_stats[log_id] = st

        # Build well list with valid lengths
        self.well_ids = []
        self.well_lengths = []
        for log_id, data in wells.items():
            n = len(data['depth'])
            if n >= window:
                self.well_ids.append(log_id)
                self.well_lengths.append(n)

        # Reservoir-aware sampling weights
        self._compute_sampling_weights()

    def _compute_sampling_weights(self):
        """Weight wells by non-boundary ratio to ensure balanced sampling."""
        weights = []
        for log_id in self.well_ids:
            data = self.wells[log_id]
            if 'boundaries' in data and 'JOINT' in data['boundaries']:
                joint = data['boundaries']['JOINT']
                non_bnd = 1.0 - joint.mean()
                if non_bnd < 0.05:
                    w = 0.25
                elif non_bnd < 0.30:
                    w = 0.35
                else:
                    w = 0.40
                weights.append(w)
            else:
                weights.append(1.0)
        total = sum(weights)
        self.well_weights = [w / total for w in weights]

    def __len__(self):
        return self.crops_per_epoch

    def __getitem__(self, idx):
        log_id = random.choices(self.well_ids, weights=self.well_weights, k=1)[0]
        data = self.wells[log_id]
        n = len(data['depth'])

        start = random.randint(0, n - self.window)
        end = start + self.window

        # Build input tensor [C, window]
        channels = []
        for ch_name in self.channel_names:
            if ch_name in data['channels']:
                ch = data['channels'][ch_name][start:end]
            else:
                ch = np.zeros(self.window, dtype=np.float32)
            channels.append(ch)
        x = np.stack(channels, axis=0).astype(np.float32)

        # Augmentation
        if self.augment:
            if self.aug_mode == 'legacy':
                x = self._augment(x)
            elif self.aug_mode == 'missing':
                x = self._augment_missing(x, data, start, end, log_id)
            elif self.aug_mode == 'noise':
                x = self._augment_noise(x, data, start, end, log_id)
            else:
                raise ValueError(f'unknown aug_mode {self.aug_mode}')

        # Build targets, boundaries, valid masks
        targets = {}
        boundaries = {}
        valid = {}
        if 'targets' in data:
            for tgt in ['POR', 'PERM', 'SW']:
                if tgt in data['targets']:
                    targets[tgt] = data['targets'][tgt][start:end].astype(np.float32)
            for bnd in ['POR', 'PERM', 'SW', 'JOINT']:
                if bnd in data['boundaries']:
                    boundaries[bnd] = data['boundaries'][bnd][start:end].astype(np.float32)
        if 'valid' in data:
            for tgt in ['POR', 'PERM', 'SW']:
                if tgt in data['valid']:
                    valid[tgt] = data['valid'][tgt][start:end].astype(np.float32)

        return {
            'x': torch.from_numpy(x),
            'targets': {k: torch.from_numpy(v) for k, v in targets.items()},
            'boundaries': {k: torch.from_numpy(v) for k, v in boundaries.items()},
            'valid': {k: torch.from_numpy(v) for k, v in valid.items()},
            'logId': log_id,
            'start': start,
        }

    def _augment(self, x):
        """Apply data augmentation to physical channels only."""
        C, L = x.shape
        cfg = self.aug_config
        phys = self.physical_indices if self.physical_indices is not None else list(range(C))

        if not phys:
            return x

        x_p = x[phys].copy()
        P = len(phys)

        # Gaussian noise on physical channels only
        noise_std = cfg.get('noise_std', 0.01)
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, x_p.shape).astype(np.float32)
            ch_std = np.nanstd(x_p, axis=1, keepdims=True)
            ch_std = np.where(ch_std > 1e-6, ch_std, 1.0)
            x_p = x_p + noise * ch_std

        # Random amplitude scaling on physical channels only
        scale_range = cfg.get('scale_range', [0.98, 1.02])
        scales = np.random.uniform(scale_range[0], scale_range[1], (P, 1)).astype(np.float32)
        x_p = x_p * scales

        # Channel dropout on physical channels only
        max_drop = cfg.get('channel_dropout', 2)
        if max_drop > 0 and P > 5:
            n_drop = random.randint(0, max_drop)
            drop_idx = random.sample(range(P), n_drop)
            x_p[drop_idx] = 0.0

        x[phys] = x_p

        # Random short masking on all channels (simulates missing data)
        mask_prob = cfg.get('mask_prob', 0.05)
        if random.random() < mask_prob:
            mask_len = random.randint(5, 20)
            mask_start = random.randint(0, L - mask_len)
            x[:, mask_start:mask_start + mask_len] = 0.0

        return x

    def _propagate(self, x, full_series, start, end, log_id):
        """Recompute every dependent channel after a base-curve perturbation."""
        _recompute_derived(x, self.channel_names)
        st = self.wz_stats.get(log_id)
        if st:
            _recompute_wz(x, self.channel_names, self.base_names, st)
        if self.has_context:
            _recompute_context(x, self.channel_names, full_series, start, end)

    def _augment_missing(self, x, data, start, end, log_id):
        """N2: consistent missingness augmentation.

        Per window: with p=0.10 occlude a contiguous 0.5-2 m interval of one
        base curve, or with p=0.05 occlude one base curve over the whole window.
        Fill uses the well imputation value, the observation mask is updated, and
        derived/wz/context channels (when present) are recomputed from the
        perturbed full-well series.
        """
        C, L = x.shape
        fill_map = self.fill.get(log_id)
        if not self.base_names or not fill_map:
            return x
        draw = random.random()
        if draw >= 0.15:
            return x
        c = random.choice(self.base_names)
        if c not in fill_map or c not in data['channels']:
            return x
        i = self.idx[c]
        full = {k: data['channels'][k].copy()
                for k in self.base_names if k in data['channels']}
        fill = np.float32(fill_map[c])
        if draw < 0.10:
            seg_m = random.uniform(0.5, 2.0)
            seg = int(round(seg_m / max(self.sample_interval, 1e-6)))
            seg = max(1, min(seg, max(1, int(0.10 * L))))
            s = random.randint(0, L - seg)
            x[i, s:s + seg] = fill
            full[c][start + s:start + s + seg] = fill
            if c in self.mask_idx:
                x[self.mask_idx[c], s:s + seg] = 1.0
        else:
            x[i] = fill
            full[c][start:end] = fill
            if c in self.mask_idx:
                x[self.mask_idx[c]] = 1.0
        self._propagate(x, full, start, end, log_id)
        return x

    def _augment_noise(self, x, data, start, end, log_id):
        """N3: weak, per-curve noise on observed values only.

        Triggered with p=0.20; perturbs 1-2 base curves using training-well
        per-curve scales; observed positions only; dependent channels recomputed;
        out-of-range values redrawn once then clipped.
        """
        C, L = x.shape
        if not self.base_names or random.random() >= 0.20:
            return x
        names = [c for c in self.base_names if c in self.noise_scale
                 and self.noise_scale[c] > 0]
        if not names:
            return x
        full = {k: data['channels'][k].copy()
                for k in self.base_names if k in data['channels']}
        k = min(len(names), random.randint(1, 2))
        for c in random.sample(names, k):
            if c not in full:
                continue
            i = self.idx[c]
            obs = (x[self.mask_idx[c]] < 0.5) if c in self.mask_idx \
                else np.ones(L, dtype=bool)
            if not obs.any():
                continue
            scale = float(self.noise_scale[c])
            noise = np.random.normal(0, scale, L).astype(np.float32)
            pert = x[i].copy()
            pert[obs] = (pert[obs] + noise[obs]).astype(np.float32)
            lo, hi = self.phys_ranges.get(c, (None, None))
            if lo is not None:
                bad = np.isfinite(pert) & ((pert < lo) | (pert > hi))
                if bad.any():
                    redraw = np.random.normal(0, scale, int(bad.sum())).astype(np.float32)
                    pert[bad] = (x[i][bad] + redraw).astype(np.float32)
                    bad2 = (pert < lo) | (pert > hi)
                    pert[bad2] = np.clip(pert[bad2], lo, hi)
            x[i] = pert
            full[c][start:end] = pert
        self._propagate(x, full, start, end, log_id)
        return x


def collate_fn(batch):
    """Custom collate for variable-length metadata."""
    x = torch.stack([b['x'] for b in batch])
    targets = {}
    for tgt in batch[0]['targets']:
        targets[tgt] = torch.stack([b['targets'][tgt] for b in batch])
    boundaries = {}
    for bnd in batch[0]['boundaries']:
        boundaries[bnd] = torch.stack([b['boundaries'][bnd] for b in batch])
    valid = {}
    for v in batch[0]['valid']:
        valid[v] = torch.stack([b['valid'][v] for b in batch])
    log_ids = [b['logId'] for b in batch]
    starts = [b['start'] for b in batch]
    return {'x': x, 'targets': targets, 'boundaries': boundaries,
            'valid': valid, 'logIds': log_ids, 'starts': starts}


class MaskedReconDataset(Dataset):
    """Self-supervised masked-reconstruction dataset (Stage-2 pretraining).

    Input channels = raw base curves + their observation masks + depth (no
    derived / wz / rolling / rich copies), so a reconstruction target cannot be
    recovered from a redundant clean channel.  Each window is occluded with two
    operation types (cross-channel long gaps, contiguous spans); the observation
    mask is updated consistently.

    Returns x, the pre-occlusion base targets, and recon_mask = artificially
    occluded AND originally-observed positions (the only loss positions).
    """

    def __init__(self, wells, channel_names, recon_names, window=1024,
                 crops_per_epoch=3000, span_m=(0.5, 4.0), sample_interval=0.1,
                 max_occluded_frac=0.40):
        self.wells = wells
        self.channel_names = channel_names
        self.recon_names = recon_names
        self.window = window
        self.crops_per_epoch = crops_per_epoch
        self.span_m = span_m
        self.sample_interval = sample_interval
        self.max_occluded_frac = max_occluded_frac
        self.idx = {n: i for i, n in enumerate(channel_names)}
        self.recon_idx = [self.idx[c] for c in recon_names if c in self.idx]
        self.recon_names = [c for c in recon_names if c in self.idx]
        self.mask_idx = [self.idx[f'{c}_mask'] for c in self.recon_names
                         if f'{c}_mask' in self.idx]
        self.mask_of = {c: self.idx[f'{c}_mask'] for c in self.recon_names
                        if f'{c}_mask' in self.idx}
        self.well_ids = [w for w, d in wells.items() if len(d['depth']) >= window]
        self.fill = {w: {c: float(np.nanmedian(d['channels'][c]))
                         for c in self.recon_names if c in d['channels']}
                     for w, d in wells.items()}

    def __len__(self):
        return self.crops_per_epoch

    def __getitem__(self, idx):
        log_id = random.choice(self.well_ids)
        data = self.wells[log_id]
        n = len(data['depth'])
        start = random.randint(0, n - self.window)
        end = start + self.window
        L = self.window

        chans = []
        for name in self.channel_names:
            if name in data['channels']:
                chans.append(data['channels'][name][start:end])
            else:
                chans.append(np.zeros(L, dtype=np.float32))
        x = np.stack(chans).astype(np.float32)

        base = np.stack([data['channels'][c][start:end]
                         for c in self.recon_names]).astype(np.float32)
        orig_missing = np.zeros_like(base, dtype=bool)
        for j, c in enumerate(self.recon_names):
            if c in self.mask_of:
                orig_missing[j] = x[self.mask_of[c]] > 0.5

        occ = np.zeros_like(base, dtype=bool)
        B = len(self.recon_names)
        # cross-channel long occlusion: 30-80% of the window on 1-2 channels
        for c in random.sample(range(B), min(random.randint(1, 2), B)):
            ln = max(1, int(random.uniform(0.3, 0.8) * L))
            st = random.randint(0, L - ln)
            occ[c, st:st + ln] = True
        # contiguous spans: 0.5-4 m, up to 10% of window
        for _ in range(random.randint(1, 3)):
            c = random.randrange(B)
            seg = int(round(random.uniform(*self.span_m) /
                            max(self.sample_interval, 1e-6)))
            seg = max(1, min(seg, max(1, int(0.10 * L))))
            st = random.randint(0, L - seg)
            occ[c, st:st + seg] = True
        if occ.mean() > self.max_occluded_frac:
            # keep at most the first cells up to the cap
            flat = occ.reshape(-1)
            keep = np.zeros_like(flat)
            allowed = int(self.max_occluded_frac * flat.size)
            keep[np.flatnonzero(flat)[:allowed]] = True
            occ = keep.reshape(occ.shape)

        fm = self.fill[log_id]
        for j, c in enumerate(self.recon_names):
            oc = occ[j]
            if oc.any() and c in fm:
                x[self.recon_idx[j], oc] = np.float32(fm[c])
                if c in self.mask_of:
                    x[self.mask_of[c], oc] = 1.0

        recon_mask = occ & ~orig_missing & np.isfinite(base)
        return {
            'x': torch.from_numpy(x),
            'recon_target': torch.from_numpy(base),
            'recon_mask': torch.from_numpy(recon_mask),
            'logId': log_id,
        }


def collate_recon(batch):
    return {
        'x': torch.stack([b['x'] for b in batch]),
        'recon_target': torch.stack([b['recon_target'] for b in batch]),
        'recon_mask': torch.stack([b['recon_mask'] for b in batch]),
        'logIds': [b['logId'] for b in batch],
    }
