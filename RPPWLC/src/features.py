"""Feature engineering for RPPWLC competition.
Multi-scale well-log features: rolling stats, derivatives, well-level normalization."""
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
import gc


# Base feature columns (available in both train and test)
BASE_FEATURES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'AZIM', 'BIT']

# Columns to create log transforms for
LOG_COLS = ['RT', 'RXO']

# Columns for rolling features
ROLLING_COLS = ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO']

# Columns for well-level zscore/robust/rank
WELL_NORM_COLS = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']

# Columns for well-level broadcast stats
WELL_STAT_COLS = ['GR', 'AC', 'DEN', 'CNL', 'RT', 'RXO', 'PE', 'SP']

# Rolling windows (in number of samples, ~0.1m per sample)
ROLLING_WINDOWS = [5, 11, 21, 51, 101]
# Extra min/max/median for these windows
EXTRA_WINDOWS = [21, 51]


def add_log_transforms(df):
    """Add log1p transforms for resistivity."""
    eps = 1e-5
    for col in LOG_COLS:
        if col in df.columns:
            df[f'log_{col}'] = np.log1p(np.maximum(df[col].values, 0)).astype(np.float32)
    return df


def add_ratios_and_interactions(df):
    """Add ratio and interaction features."""
    eps = 1e-5
    if 'RT' in df.columns and 'RXO' in df.columns:
        rt = np.maximum(df['RT'].values, eps)
        rxo = np.maximum(df['RXO'].values, eps)
        df['RT_RXO_ratio'] = np.log(rt / rxo).astype(np.float32)
        df['RT_minus_RXO'] = (df['RT'].values - df['RXO'].values).astype(np.float32)
    
    if 'CAL' in df.columns and 'BIT' in df.columns:
        df['CAL_minus_BIT'] = (df['CAL'].values - df['BIT'].values).astype(np.float32)
    
    if 'DEN' in df.columns and 'CNL' in df.columns:
        df['DEN_x_CNL'] = (df['DEN'].values * df['CNL'].values).astype(np.float32)
    
    if 'AC' in df.columns and 'DEN' in df.columns:
        df['AC_x_DEN'] = (df['AC'].values * df['DEN'].values).astype(np.float32)
    
    return df


def add_angular_encoding(df):
    """Cyclic encoding for azimuth and deviation."""
    if 'AZIM' in df.columns:
        azim_rad = np.deg2rad(df['AZIM'].values)
        df['AZIM_sin'] = np.sin(azim_rad).astype(np.float32)
        df['AZIM_cos'] = np.cos(azim_rad).astype(np.float32)
    
    if 'DEVI' in df.columns:
        devi_rad = np.deg2rad(df['DEVI'].values)
        df['DEVI_sin'] = np.sin(devi_rad).astype(np.float32)
        df['DEVI_cos'] = np.cos(devi_rad).astype(np.float32)
    
    return df


def add_depth_features(df):
    """Depth-based features within a well."""
    depth = df['DEPTH'].values
    df['depth_from_top'] = (depth - depth[0]).astype(np.float32)
    df['depth_to_bottom'] = (depth[-1] - depth).astype(np.float32)
    depth_range = depth[-1] - depth[0]
    if depth_range > 0:
        df['depth_norm_0_1'] = ((depth - depth[0]) / depth_range).astype(np.float32)
    else:
        df['depth_norm_0_1'] = np.float32(0.5)
    return df


def add_derivatives(df, cols=None):
    """First and second order differences along depth (within well)."""
    if cols is None:
        cols = ROLLING_COLS
    for col in cols:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            d1 = np.diff(vals, prepend=vals[0]).astype(np.float32)
            d2 = np.diff(d1, prepend=d1[0]).astype(np.float32)
            df[f'{col}_d1'] = d1
            df[f'{col}_d2'] = d2
    return df


def add_rolling_features(df, cols=None, windows=None):
    """Rolling statistics along depth (within well)."""
    if cols is None:
        cols = ROLLING_COLS
    if windows is None:
        windows = ROLLING_WINDOWS
    
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col]
        for w in windows:
            prefix = f'{col}_w{w}'
            # Mean and std for all windows
            rm = series.rolling(w, center=True, min_periods=1).mean()
            rs = series.rolling(w, center=True, min_periods=1).std().fillna(0)
            df[f'{prefix}_mean'] = rm.astype(np.float32)
            df[f'{prefix}_std'] = rs.astype(np.float32)
            
            # Min/max/median for key windows
            if w in EXTRA_WINDOWS:
                rmin = series.rolling(w, center=True, min_periods=1).min()
                rmax = series.rolling(w, center=True, min_periods=1).max()
                rmed = series.rolling(w, center=True, min_periods=1).median()
                df[f'{prefix}_min'] = rmin.astype(np.float32)
                df[f'{prefix}_max'] = rmax.astype(np.float32)
                df[f'{prefix}_median'] = rmed.astype(np.float32)
    return df


def add_well_normalization(df, cols=None):
    """Well-level z-score, robust z-score, percentile rank."""
    if cols is None:
        cols = WELL_NORM_COLS
    
    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].values
        valid = np.isfinite(vals)
        if valid.sum() < 3:
            continue
        
        mean = np.nanmean(vals)
        std = np.nanstd(vals)
        median = np.nanmedian(vals)
        # MAD = median absolute deviation
        mad = np.nanmedian(np.abs(vals - median))
        
        # z-score
        if std > 1e-8:
            df[f'{col}_wz'] = ((vals - mean) / std).astype(np.float32)
        else:
            df[f'{col}_wz'] = np.float32(0)
        
        # robust z-score
        if mad > 1e-8:
            df[f'{col}_wrz'] = ((vals - median) / (mad * 1.4826)).astype(np.float32)
        else:
            df[f'{col}_wrz'] = np.float32(0)
        
        # percentile rank
        from scipy.stats import rankdata
        ranks = rankdata(vals, nan_policy='omit')
        n_valid = valid.sum()
        if n_valid > 0:
            df[f'{col}_rank'] = (ranks / n_valid).astype(np.float32)
        else:
            df[f'{col}_rank'] = np.float32(0.5)
    
    return df


def add_well_broadcast_stats(df, cols=None):
    """Broadcast well-level summary stats to every row."""
    if cols is None:
        cols = WELL_STAT_COLS
    
    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().values
        if len(vals) < 3:
            for suffix in ['_mean', '_std', '_p10', '_p50', '_p90']:
                df[f'well_{col}{suffix}'] = np.float32(0)
            continue
        
        mean = np.mean(vals)
        std = np.std(vals)
        p10 = np.percentile(vals, 10)
        p50 = np.percentile(vals, 50)
        p90 = np.percentile(vals, 90)
        
        df[f'well_{col}_mean'] = np.float32(mean)
        df[f'well_{col}_std'] = np.float32(std)
        df[f'well_{col}_p10'] = np.float32(p10)
        df[f'well_{col}_p50'] = np.float32(p50)
        df[f'well_{col}_p90'] = np.float32(p90)
    
    return df


def add_missing_masks(df, base_cols=None):
    """Add missing indicator masks and rolling valid ratios."""
    if base_cols is None:
        base_cols = BASE_FEATURES
    
    for col in base_cols:
        if col in df.columns:
            miss = df[col].isna().astype(np.float32)
            df[f'{col}_miss'] = miss
            # Rolling valid ratio (how many non-NaN in window)
            df[f'{col}_valid_ratio'] = (1 - miss).rolling(21, center=True, min_periods=1).mean().astype(np.float32)
    
    return df


def add_physics_proxies(df):
    """Petrophysical proxy features (log-only, no target leakage)."""
    eps = 1e-5
    rho_f = 1.0
    if 'DEN' in df.columns:
        den = df['DEN'].values.astype(np.float32)
        for rho_ma in (2.65, 2.71, 2.87):
            df[f'phiD_{int(rho_ma * 100)}'] = (rho_ma - den) / (rho_ma - rho_f)
    if 'AC' in df.columns:
        ac = df['AC'].values.astype(np.float32)
        df['phiS'] = (ac - 182.0) / (620.0 - 182.0)
    if 'CNL' in df.columns:
        df['phiN'] = df['CNL'].values.astype(np.float32) / 100.0
    if 'phiD_265' in df.columns and 'phiN' in df.columns:
        pd_ = df['phiD_265'].values.astype(np.float32)
        pn = df['phiN'].values.astype(np.float32)
        df['phiD_minus_phiN'] = pd_ - pn
        df['phiD_abs_minus_phiN'] = np.abs(pd_ - pn)
        df['phiD_plus_phiN'] = pd_ + pn
    if 'RT' in df.columns and 'phiD_265' in df.columns:
        rt = np.maximum(df['RT'].values.astype(np.float32), eps)
        phi = np.clip(df['phiD_265'].values.astype(np.float32), eps, 0.6)
        logrt = np.log(rt)
        logphi = np.log(phi)
        for m in (1.5, 2.0, 2.5):
            tag = str(m).replace('.', '')
            df[f'archie_logRT_m{tag}'] = logrt + m * logphi
            df[f'archie_RT_phi{tag}'] = rt * (phi ** m)
    if 'phiD_265' in df.columns:
        phi = np.clip(df['phiD_265'].values.astype(np.float32), 1e-3, 0.99)
        df['kozeny'] = phi ** 3 / (1.0 - phi) ** 2
        df['phiD2'] = phi ** 2
        df['phiD3'] = phi ** 3
    return df


def build_features_for_well(df):
    """Build all features for a single well. Must be called per-well (no cross-well)."""
    df = df.copy()
    df = add_log_transforms(df)
    df = add_ratios_and_interactions(df)
    df = add_angular_encoding(df)
    df = add_depth_features(df)
    df = add_derivatives(df)
    df = add_rolling_features(df)
    df = add_well_normalization(df)
    df = add_well_broadcast_stats(df)
    df = add_missing_masks(df)
    df = add_physics_proxies(df)
    
    # Drop logId from features (keep separately)
    if 'logId' in df.columns:
        log_id = df['logId'].values
    else:
        log_id = None
    
    return df, log_id


def get_feature_columns(df, exclude=None):
    """Get list of feature columns (exclude targets, IDs, etc.)."""
    if exclude is None:
        exclude = {'logId', 'DEPTH', 'POR', 'PERM', 'SW',
                   'POR_is_boundary', 'PERM_is_boundary', 'SW_is_boundary', 'JOINT_boundary'}
    
    feat_cols = [c for c in df.columns if c not in exclude]
    return feat_cols


def build_all_features(wells_dict, cache_path=None):
    """Build features for all wells, optionally cache to parquet."""
    all_dfs = []

    for log_id, df in tqdm(wells_dict.items(), desc="Feature engineering", ncols=80):
        feat_df, lid = build_features_for_well(df)
        if lid is not None:
            feat_df['logId'] = lid
        all_dfs.append(feat_df)
        gc.collect()
    
    result = pd.concat(all_dfs, ignore_index=True)
    
    # Convert all numeric to float32
    for col in result.select_dtypes(include=[np.float64]).columns:
        result[col] = result[col].astype(np.float32)
    
    if cache_path:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(cache_path, index=False)
    
    return result
