"""Data loading and preprocessing for NN pipeline.
Each well is treated as a continuous 1D signal, not tabular rows."""
import numpy as np
import pandas as pd
from pathlib import Path
import yaml
import json

CACHE_VERSION = 6

# Explicit multi-scale context features (mirror the engineered features that
# made tree models strong). Kept moderate to avoid channel explosion.
ROLLING_CONTEXT_COLS = ['GR', 'DEN', 'CNL', 'AC', 'RT', 'RXO']
ROLLING_CONTEXT_WINDOWS = [5, 21, 51]
DERIV_CONTEXT_COLS = ['GR', 'DEN', 'CNL', 'AC', 'RT', 'RXO']


def _rich_feature_names():
    """Canonical ordered names of the engineered features (prefixed ``ft_``)."""
    from src.features import build_features_for_well, get_feature_columns
    cols = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'AZIM', 'BIT']
    n = 8
    dummy = pd.DataFrame({c: np.ones(n, dtype=np.float32) for c in cols})
    dummy['DEPTH'] = np.arange(n, dtype=np.float32)
    feat, _ = build_features_for_well(dummy)
    return ['ft_' + c for c in get_feature_columns(feat)]


_RICH_STATS = None


def _load_rich_stats():
    """Global per-feature mean/std for the engineered features (train-only)."""
    global _RICH_STATS
    if _RICH_STATS is None:
        path = Path(__file__).resolve().parent.parent / 'configs' / 'rich_feat_stats.npz'
        if path.exists():
            d = np.load(path, allow_pickle=True)
            _RICH_STATS = {str(n): (float(m), float(s))
                           for n, m, s in zip(d['names'], d['mean'], d['std'])}
        else:
            _RICH_STATS = {}
    return _RICH_STATS


def add_rich_features(df, channels):
    """Append the full engineered feature set as standardized ``ft_*`` channels."""
    from src.features import build_features_for_well, get_feature_columns
    stats = _load_rich_stats()
    feat_df, _ = build_features_for_well(df)
    for c in get_feature_columns(feat_df):
        name = 'ft_' + c
        v = np.nan_to_num(feat_df[c].values.astype(np.float32),
                          nan=0.0, posinf=0.0, neginf=0.0)
        if name in stats:
            mu, sigma = stats[name]
            v = (v - mu) / max(sigma, 1e-6)
        channels[name] = np.clip(v, -8.0, 8.0).astype(np.float32)
    return channels


def get_feature_channel_names(rich=False):
    """Ordered channel names produced by clean_and_prepare (single source of truth)."""
    base = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
    derived = ['log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL']
    angular = ['AZIM_sin', 'AZIM_cos', 'DEVI_sin', 'DEVI_cos']
    depth = ['depth_norm', 'depth_from_top']
    wz = [f'{c}_wz' for c in base]
    masks = [f'{c}_mask' for c in base]
    context = []
    for col in ROLLING_CONTEXT_COLS:
        for w in ROLLING_CONTEXT_WINDOWS:
            context += [f'{col}_r{w}_mean', f'{col}_r{w}_std']
    for col in DERIV_CONTEXT_COLS:
        context.append(f'{col}_d1')
    names = base + derived + angular + depth + wz + masks + context
    if rich:
        names = names + _rich_feature_names()
    return names


def add_context_features(channels):
    """Append multi-scale rolling/derivative channels (in place)."""
    for col in ROLLING_CONTEXT_COLS:
        if col not in channels:
            continue
        series = pd.Series(channels[col])
        for w in ROLLING_CONTEXT_WINDOWS:
            roll = series.rolling(w, center=True, min_periods=1)
            channels[f'{col}_r{w}_mean'] = roll.mean().to_numpy(dtype=np.float32)
            channels[f'{col}_r{w}_std'] = roll.std().fillna(0).to_numpy(dtype=np.float32)
    for col in DERIV_CONTEXT_COLS:
        if col not in channels:
            continue
        vals = channels[col]
        channels[f'{col}_d1'] = np.diff(vals, prepend=vals[0]).astype(np.float32)
    return channels


def load_config(config_path=None):
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'configs' / 'data.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)['data']


def load_well(filepath, skip_unit_row=True):
    return pd.read_csv(filepath, skiprows=[1] if skip_unit_row else None,
                       encoding='utf-8-sig')


def load_all_wells(data_dir, has_targets=True):
    """Load all wells as dict of DataFrames."""
    data_dir = Path(data_dir)
    wells = {}
    for f in sorted(data_dir.glob('*.txt')):
        df = load_well(f)
        wells[f.stem] = df
    return wells


def clean_raw_df(df, config):
    """Apply the shared cleaning pipeline to a raw well DataFrame.

    sentinel -> NaN, extreme negatives -> NaN, physical-range clipping -> NaN,
    BIT correction. Target columns are left untouched. Used by the GBM feature
    pipeline so train and test (and the NN) share identical cleaning.
    """
    df = df.copy()
    sentinels = config.get('sentinels', [-99999, -9999, -999])
    for col in config.get('drop_columns', []):
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    feature_cols = [c for c in df.columns
                    if c not in ['DEPTH', 'POR', 'PERM', 'SW', 'logId']]
    for col in feature_cols:
        vals = df[col].values.astype(np.float64)
        for s in sentinels:
            vals[vals == s] = np.nan
        vals[vals < -1e6] = np.nan
        df[col] = vals

    for col, (lo, hi) in config.get('physical_ranges', {}).items():
        if col in df.columns:
            vals = df[col].values.astype(np.float64)
            mask = np.isfinite(vals) & ((vals < lo) | (vals > hi))
            vals[mask] = np.nan
            df[col] = vals

    if 'BIT' in df.columns:
        bit_median = df['BIT'].dropna().median()
        if bit_median > config.get('bit_correction_threshold', 100.0):
            df['BIT'] = df['BIT'] / config.get('bit_correction_divisor', 10.0)
    return df


def clean_and_prepare(df, config, has_targets=True):
    """Clean a single well and prepare input channels.

    Returns:
        dict with keys:
            'channels': dict of channel_name -> np.ndarray (float32)
            'depth': np.ndarray
            'targets': dict (if has_targets) with POR, PERM, SW
            'boundaries': dict (if has_targets) with boundary masks
            'valid': dict (if has_targets) with validity masks
            'logId': str
    """
    df = df.copy()
    sentinels = config.get('sentinels', [-99999, -9999, -999])
    drop_cols = config.get('drop_columns', [])
    physical_ranges = config.get('physical_ranges', {})

    # Drop unwanted columns
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    depth = df['DEPTH'].values.astype(np.float32)

    # Replace sentinels with NaN for all feature columns
    feature_cols = [c for c in df.columns if c not in ['DEPTH', 'POR', 'PERM', 'SW', 'logId']]
    for col in feature_cols:
        for s in sentinels:
            df.loc[df[col] == s, col] = np.nan
        # Catch extreme negatives not in sentinel list
        df.loc[df[col] < -1e6, col] = np.nan

    # Clip to physical ranges (set out-of-range to NaN)
    for col, (lo, hi) in physical_ranges.items():
        if col in df.columns:
            vals = df[col].values
            mask = np.isfinite(vals) & ((vals < lo) | (vals > hi))
            df.loc[mask, col] = np.nan

    # BIT correction
    if 'BIT' in df.columns:
        bit_thresh = config.get('bit_correction_threshold', 100.0)
        bit_div = config.get('bit_correction_divisor', 10.0)
        bit_median = df['BIT'].dropna().median()
        if bit_median > bit_thresh:
            df['BIT'] = df['BIT'] / bit_div

    # Build channels
    channels = {}
    base = config.get('base_channels', [])
    eps = 1e-6
    max_gap = config.get('max_interp_gap', 10)

    for col in base:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            # Track missing BEFORE interpolation
            orig = df[col].values
            miss_mask = np.zeros(len(orig), dtype=np.float32)
            miss_mask[~np.isfinite(orig)] = 1.0
            # Short gap interpolation
            vals = _interpolate_short_gaps(vals, max_gap)
            # Fill remaining NaN with well median
            mask = np.isnan(vals)
            if mask.any():
                median = np.nanmedian(vals) if not mask.all() else 0.0
                vals[mask] = median
            channels[col] = vals
            channels[f'{col}_mask'] = miss_mask

    # Derived channels
    if 'RT' in channels:
        channels['log_RT'] = np.log1p(np.maximum(channels['RT'], 0)).astype(np.float32)
    if 'RXO' in channels:
        channels['log_RXO'] = np.log1p(np.maximum(channels['RXO'], 0)).astype(np.float32)
    if 'RT' in channels and 'RXO' in channels:
        channels['log_RT_RXO_ratio'] = np.log(
            (np.maximum(channels['RT'], eps)) / (np.maximum(channels['RXO'], eps))
        ).astype(np.float32)
    if 'CAL' in channels and 'BIT' in channels:
        channels['CAL_minus_BIT'] = (channels['CAL'] - channels['BIT']).astype(np.float32)
    if 'DEN' in channels and 'CNL' in channels:
        channels['DEN_x_CNL'] = (channels['DEN'] * channels['CNL']).astype(np.float32)

    # Angular encoding
    if 'AZIM' in df.columns:
        azim = df['AZIM'].values.astype(np.float32)
        azim = _interpolate_short_gaps(azim, max_gap)
        mask = np.isnan(azim)
        if mask.any():
            azim[mask] = np.nanmedian(azim) if not mask.all() else 0.0
        channels['AZIM_sin'] = np.sin(np.deg2rad(azim)).astype(np.float32)
        channels['AZIM_cos'] = np.cos(np.deg2rad(azim)).astype(np.float32)
    if 'DEVI' in channels:
        channels['DEVI_sin'] = np.sin(np.deg2rad(channels['DEVI'])).astype(np.float32)
        channels['DEVI_cos'] = np.cos(np.deg2rad(channels['DEVI'])).astype(np.float32)

    # Depth features
    depth_range = depth[-1] - depth[0] if len(depth) > 1 else 1.0
    channels['depth_norm'] = ((depth - depth[0]) / max(depth_range, 1e-6)).astype(np.float32)
    channels['depth_from_top'] = (depth - depth[0]).astype(np.float32)

    # Well-level robust z-score for key logs, clipped to [-8, 8]
    wz_clip = 8.0
    for col in ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RT', 'RXO', 'DEVI', 'BIT']:
        if col in channels:
            vals = channels[col]
            med = np.nanmedian(vals)
            mad = np.nanmedian(np.abs(vals - med))
            if mad > 1e-8:
                wz = ((vals - med) / (1.4826 * mad)).astype(np.float32)
            else:
                wz = np.zeros_like(vals, dtype=np.float32)
            channels[f'{col}_wz'] = np.clip(wz, -wz_clip, wz_clip)

    # Explicit multi-scale context features
    channels = add_context_features(channels)

    # Full engineered feature set (267-d), optional for the NN hybrid
    if config.get('rich_features', False):
        channels = add_rich_features(df, channels)

    result = {
        'channels': channels,
        'depth': depth,
    }

    # Targets
    if has_targets:
        boundaries = config.get('boundaries', {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9})
        valid_ranges = config.get('valid_ranges', {
            'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]
        })
        targets = {}
        bnd_masks = {}
        valid_masks = {}

        for tgt in ['POR', 'PERM', 'SW']:
            if tgt in df.columns:
                vals = df[tgt].values.astype(np.float32)
                for s in sentinels:
                    vals[vals == s] = np.nan
                # Catch extreme negatives not in sentinel list
                vals[vals < -1e6] = np.nan
                targets[tgt] = vals

                # Boundary mask
                bval = boundaries.get(tgt)
                bnd_masks[tgt] = (np.abs(vals - bval) < 1e-6).astype(np.float32) if bval is not None else np.zeros(len(vals), dtype=np.float32)

                # Valid mask: finite and within valid range
                vr = valid_ranges.get(tgt, [-np.inf, np.inf])
                valid_masks[tgt] = (np.isfinite(vals) & (vals >= vr[0]) & (vals <= vr[1])).astype(np.float32)

        if all(t in bnd_masks for t in ['POR', 'PERM', 'SW']):
            bnd_masks['JOINT'] = (
                (bnd_masks['POR'] == 1) & (bnd_masks['PERM'] == 1) & (bnd_masks['SW'] == 1)
            ).astype(np.float32)

        result['targets'] = targets
        result['boundaries'] = bnd_masks
        result['valid'] = valid_masks

    return result


def _interpolate_short_gaps(vals, max_gap):
    """Linear interpolation for gaps of at most max_gap consecutive NaN."""
    result = vals.copy()
    n = len(result)
    i = 0
    while i < n:
        if np.isnan(result[i]):
            start = i
            while i < n and np.isnan(result[i]):
                i += 1
            end = i
            gap_len = end - start
            if gap_len <= max_gap and start > 0 and end < n:
                left = result[start - 1]
                right = result[end]
                for j in range(start, end):
                    t = (j - start + 1) / (gap_len + 1)
                    result[j] = left * (1 - t) + right * t
        else:
            i += 1
    return result


def prepare_all_wells(data_dir, config=None, has_targets=True, cache_dir=None):
    """Load, clean, and prepare all wells."""
    if config is None:
        config = load_config()

    # Check cache
    if cache_dir:
        cache_dir = Path(cache_dir)
        version_file = cache_dir / 'cache_version.txt'
        if version_file.exists():
            with open(version_file) as f:
                if f.read().strip() == str(CACHE_VERSION):
                    wells = {}
                    for npz_file in sorted(cache_dir.glob('*.npz')):
                        log_id = npz_file.stem
                        data = dict(np.load(npz_file, allow_pickle=True))
                        channels = {}
                        for k in data:
                            if k.startswith('ch_'):
                                channels[k[3:]] = data[k]
                        result = {'channels': channels, 'depth': data['depth']}
                        if 'tgt_POR' in data:
                            result['targets'] = {t: data[f'tgt_{t}'] for t in ['POR', 'PERM', 'SW'] if f'tgt_{t}' in data}
                            result['boundaries'] = {t: data[f'bnd_{t}'] for t in ['POR', 'PERM', 'SW', 'JOINT'] if f'bnd_{t}' in data}
                            result['valid'] = {t: data[f'val_{t}'] for t in ['POR', 'PERM', 'SW'] if f'val_{t}' in data}
                        wells[log_id] = result
                    return wells

    raw_wells = load_all_wells(data_dir, has_targets)
    wells = {}
    for log_id, df in raw_wells.items():
        wells[log_id] = clean_and_prepare(df, config, has_targets)
        wells[log_id]['logId'] = log_id

    # Cache to numpy
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for log_id, data in wells.items():
            save_dict = {'depth': data['depth']}
            for k, v in data['channels'].items():
                save_dict[f'ch_{k}'] = v
            if 'targets' in data:
                for t, v in data['targets'].items():
                    save_dict[f'tgt_{t}'] = v
                for t, v in data['boundaries'].items():
                    save_dict[f'bnd_{t}'] = v
                if 'valid' in data:
                    for t, v in data['valid'].items():
                        save_dict[f'val_{t}'] = v
            np.savez_compressed(cache_dir / f'{log_id}.npz', **save_dict)
        with open(cache_dir / 'cache_version.txt', 'w') as f:
            f.write(str(CACHE_VERSION))

    return wells
