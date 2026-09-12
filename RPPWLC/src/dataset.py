"""PyTorch Dataset for well log sequences.
Each well is a continuous 1D multi-channel signal.
Training uses random crops; validation uses sliding windows."""
import numpy as np
import torch
from torch.utils.data import Dataset
import random


class WellLogDataset(Dataset):
    """Training dataset: random crops from wells."""

    def __init__(self, wells, channel_names, window=2048, crops_per_epoch=2500,
                 augment=True, aug_config=None, physical_indices=None):
        self.wells = wells
        self.channel_names = channel_names
        self.window = window
        self.crops_per_epoch = crops_per_epoch
        self.augment = augment
        self.aug_config = aug_config or {}
        self.physical_indices = physical_indices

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

        # Augmentation (physical channels only)
        if self.augment:
            x = self._augment(x)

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
