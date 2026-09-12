"""Data loading and cleaning for RPPWLC competition."""
import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path


def load_config(config_path=None):
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'configs' / 'data_cleaning.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_well(filepath, skip_unit_row=True):
    """Load a single well txt file."""
    kwargs = {'encoding': 'utf-8-sig'}
    if skip_unit_row:
        kwargs['skiprows'] = [1]
    df = pd.read_csv(filepath, **kwargs)
    return df


def load_all_wells(data_dir, has_targets=True):
    """Load all wells from a directory. Returns dict of {logId: DataFrame}."""
    data_dir = Path(data_dir)
    wells = {}
    for f in sorted(data_dir.glob('*.txt')):
        log_id = f.stem
        df = load_well(f)
        df['logId'] = log_id
        wells[log_id] = df
    return wells


def clean_well(df, config, has_targets=True):
    """Clean a single well DataFrame. Returns cleaned copy."""
    df = df.copy()
    cfg = config
    
    # Replace sentinel values with NaN for features
    sentinels = cfg.get('sentinel_values', [-99999, -9999, -999])
    feature_cols = [c for c in df.columns if c not in ['logId', 'POR', 'PERM', 'SW', 'DEPTH']]
    for col in feature_cols:
        for s in sentinels:
            df.loc[df[col] == s, col] = np.nan
    
    # CNL cap
    cnl_max = cfg.get('cnl_max', 60.0)
    if 'CNL' in df.columns:
        cnl_mask = df['CNL'] > cnl_max
        if cnl_mask.any():
            df.loc[cnl_mask, 'CNL'] = np.nan
    
    # BIT correction per well
    bit_cfg = cfg.get('bit_correction', {})
    if bit_cfg.get('enabled', False) and 'BIT' in df.columns:
        bit_median = df['BIT'].dropna().median()
        if bit_median > bit_cfg.get('threshold', 100.0):
            divisor = bit_cfg.get('divisor', 10.0)
            df['BIT'] = df['BIT'] / divisor
            df.attrs['bit_corrected'] = True
        else:
            df.attrs['bit_corrected'] = False
    
    # Drop unwanted columns
    drop_cols = cfg.get('drop_columns', [])
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    
    # Handle targets
    if has_targets:
        boundaries = cfg.get('boundaries', {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9})
        for target in ['POR', 'PERM', 'SW']:
            if target in df.columns:
                # Replace sentinels in targets
                for s in sentinels:
                    df.loc[df[target] == s, target] = np.nan
                # Mark boundary values (NOT as NaN)
                bval = boundaries.get(target)
                if bval is not None:
                    df[f'{target}_is_boundary'] = (df[target] == bval).astype(np.float32)
                else:
                    df[f'{target}_is_boundary'] = 0.0
        # Joint boundary
        if all(f'{t}_is_boundary' in df.columns for t in ['POR', 'PERM', 'SW']):
            df['JOINT_boundary'] = (
                (df['POR_is_boundary'] == 1) &
                (df['PERM_is_boundary'] == 1) &
                (df['SW_is_boundary'] == 1)
            ).astype(np.float32)
    
    return df


def load_and_clean_all(data_dir, has_targets=True, config_path=None):
    """Load and clean all wells."""
    config = load_config(config_path)
    wells = load_all_wells(data_dir, has_targets)
    cleaned = {}
    for log_id, df in wells.items():
        cleaned[log_id] = clean_well(df, config, has_targets)
    return cleaned, config


def build_well_summary(wells_dict):
    """Build per-well summary statistics for audit."""
    rows = []
    for log_id, df in wells_dict.items():
        row = {
            'logId': log_id,
            'n_rows': len(df),
            'depth_min': df['DEPTH'].min(),
            'depth_max': df['DEPTH'].max(),
            'depth_range': df['DEPTH'].max() - df['DEPTH'].min(),
        }
        # Sample interval
        if len(df) > 1:
            diffs = df['DEPTH'].diff().dropna()
            row['sample_interval'] = diffs.median()
        
        # Feature stats
        for col in ['GR', 'AC', 'DEN', 'CNL', 'RT', 'RXO', 'PE', 'SP']:
            if col in df.columns:
                vals = df[col].dropna()
                if len(vals) > 0:
                    row[f'{col}_mean'] = vals.mean()
                    row[f'{col}_std'] = vals.std()
                    row[f'{col}_missing'] = df[col].isna().mean()
        
        # Target stats
        for target in ['POR', 'PERM', 'SW']:
            if target in df.columns:
                vals = df[target].dropna()
                if len(vals) > 0:
                    row[f'{target}_count'] = len(vals)
                    row[f'{target}_mean'] = vals.mean()
                    row[f'{target}_std'] = vals.std()
                    row[f'{target}_min'] = vals.min()
                    row[f'{target}_max'] = vals.max()
                    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
                    bval = boundaries.get(target, None)
                    if bval is not None:
                        row[f'{target}_boundary_ratio'] = (vals == bval).mean()
        
        rows.append(row)
    return pd.DataFrame(rows)
