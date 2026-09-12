"""
Standalone prediction script for RPPWLC competition.
Loads pre-computed ensemble predictions and generates result.json.

Usage:
    python predict.py --data_dir ./RPPWLC/test --output ./result.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
BASE_DIR = Path(__file__).resolve().parent


def load_well(filepath):
    return pd.read_csv(filepath, skiprows=[1], encoding='utf-8-sig')


def clean_data(df, config):
    df = df.copy()
    sentinels = config.get('sentinel_values', [-99999, -9999, -999])
    feature_cols = [c for c in df.columns if c not in ['logId', 'POR', 'PERM', 'SW', 'DEPTH']]
    for col in feature_cols:
        for s in sentinels:
            df.loc[df[col] == s, col] = np.nan
    cnl_max = config.get('cnl_max', 60.0)
    if 'CNL' in df.columns:
        df.loc[df['CNL'] > cnl_max, 'CNL'] = np.nan
    bit_cfg = config.get('bit_correction', {})
    if bit_cfg.get('enabled', False) and 'BIT' in df.columns:
        bit_median = df['BIT'].dropna().median()
        if bit_median > bit_cfg.get('threshold', 100.0):
            df['BIT'] = df['BIT'] / bit_cfg.get('divisor', 10.0)
    drop_cols = config.get('drop_columns', [])
    for col in drop_cols:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    return df


def build_features(df):
    """Build all features for a single well (replicates src/features.py logic)."""
    df = df.copy()
    eps = 1e-5

    for col in ['RT', 'RXO']:
        if col in df.columns:
            df[f'log_{col}'] = np.log1p(np.maximum(df[col].values, 0)).astype(np.float32)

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

    if 'AZIM' in df.columns:
        azim_rad = np.deg2rad(df['AZIM'].values)
        df['AZIM_sin'] = np.sin(azim_rad).astype(np.float32)
        df['AZIM_cos'] = np.cos(azim_rad).astype(np.float32)
    if 'DEVI' in df.columns:
        devi_rad = np.deg2rad(df['DEVI'].values)
        df['DEVI_sin'] = np.sin(devi_rad).astype(np.float32)
        df['DEVI_cos'] = np.cos(devi_rad).astype(np.float32)

    depth = df['DEPTH'].values
    df['depth_from_top'] = (depth - depth[0]).astype(np.float32)
    df['depth_to_bottom'] = (depth[-1] - depth).astype(np.float32)
    depth_range = depth[-1] - depth[0]
    df['depth_norm_0_1'] = ((depth - depth[0]) / depth_range).astype(np.float32) if depth_range > 0 else np.float32(0.5)

    deriv_cols = ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO']
    for col in deriv_cols:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            d1 = np.diff(vals, prepend=vals[0]).astype(np.float32)
            d2 = np.diff(d1, prepend=d1[0]).astype(np.float32)
            df[f'{col}_d1'] = d1
            df[f'{col}_d2'] = d2

    rolling_cols = ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO']
    windows = [5, 11, 21, 51, 101]
    extra_windows = [21, 51]
    for col in rolling_cols:
        if col not in df.columns:
            continue
        series = df[col]
        for w in windows:
            prefix = f'{col}_w{w}'
            df[f'{prefix}_mean'] = series.rolling(w, center=True, min_periods=1).mean().astype(np.float32)
            df[f'{prefix}_std'] = series.rolling(w, center=True, min_periods=1).std().fillna(0).astype(np.float32)
            if w in extra_windows:
                df[f'{prefix}_min'] = series.rolling(w, center=True, min_periods=1).min().astype(np.float32)
                df[f'{prefix}_max'] = series.rolling(w, center=True, min_periods=1).max().astype(np.float32)
                df[f'{prefix}_median'] = series.rolling(w, center=True, min_periods=1).median().astype(np.float32)

    from scipy.stats import rankdata
    norm_cols = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
    for col in norm_cols:
        if col not in df.columns:
            continue
        vals = df[col].values
        valid = np.isfinite(vals)
        if valid.sum() < 3:
            continue
        mean, std, median = np.nanmean(vals), np.nanstd(vals), np.nanmedian(vals)
        mad = np.nanmedian(np.abs(vals - median))
        df[f'{col}_wz'] = ((vals - mean) / std).astype(np.float32) if std > 1e-8 else np.float32(0)
        df[f'{col}_wrz'] = ((vals - median) / (mad * 1.4826)).astype(np.float32) if mad > 1e-8 else np.float32(0)
        ranks = rankdata(vals, nan_policy='omit')
        n_valid = valid.sum()
        df[f'{col}_rank'] = (ranks / n_valid).astype(np.float32) if n_valid > 0 else np.float32(0.5)

    stat_cols = ['GR', 'AC', 'DEN', 'CNL', 'RT', 'RXO', 'PE', 'SP']
    for col in stat_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().values
        if len(vals) < 3:
            for s in ['_mean', '_std', '_p10', '_p50', '_p90']:
                df[f'well_{col}{s}'] = np.float32(0)
            continue
        df[f'well_{col}_mean'] = np.float32(np.mean(vals))
        df[f'well_{col}_std'] = np.float32(np.std(vals))
        df[f'well_{col}_p10'] = np.float32(np.percentile(vals, 10))
        df[f'well_{col}_p50'] = np.float32(np.percentile(vals, 50))
        df[f'well_{col}_p90'] = np.float32(np.percentile(vals, 90))

    base_cols = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'AZIM', 'BIT']
    for col in base_cols:
        if col in df.columns:
            miss = df[col].isna().astype(np.float32)
            df[f'{col}_miss'] = miss
            df[f'{col}_valid_ratio'] = (1 - miss).rolling(21, center=True, min_periods=1).mean().astype(np.float32)

    return df


def find_predictions_file():
    """Find pre-computed test predictions parquet."""
    candidates = [
        BASE_DIR / 'artifacts' / 'test_predictions.parquet',
        BASE_DIR / 'outputs' / 'best' / 'test_predictions.parquet',
        BASE_DIR / 'test_predictions.parquet',
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def find_model_files():
    """Find saved model files."""
    candidates = [
        BASE_DIR / 'artifacts' / 'models',
        BASE_DIR / 'models',
    ]
    for d in candidates:
        if d.exists():
            pkls = list(d.glob('*.pkl'))
            if pkls:
                return {p.stem: p for p in pkls}
    return {}


def main():
    parser = argparse.ArgumentParser(description='RPPWLC Prediction')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to test data directory')
    parser.add_argument('--output', type=str, required=True, help='Output result.json path')
    args = parser.parse_args()

    test_dir = Path(args.data_dir)
    output_path = Path(args.output)

    # Load config
    import yaml
    config_path = BASE_DIR / 'configs' / 'data_cleaning.yaml'
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {'sentinel_values': [-99999, -9999, -999], 'drop_columns': ['CASE'],
                  'cnl_max': 60.0, 'bit_correction': {'enabled': True, 'threshold': 100.0, 'divisor': 10.0}}

    # Load feature manifest
    manifest_path = BASE_DIR / 'artifacts' / 'feature_manifest.json'
    if not manifest_path.exists():
        manifest_path = BASE_DIR / 'feature_manifest.json'
    if manifest_path.exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        feat_cols = manifest['feature_columns']
    else:
        feat_cols = None

    # Load ensemble weights and gate thresholds
    weights_path = BASE_DIR / 'artifacts' / 'ensemble_weights.json'
    gate_path = BASE_DIR / 'artifacts' / 'gate_thresholds.json'

    ensemble_weights = None
    gate_thresholds = None
    if weights_path.exists():
        with open(weights_path) as f:
            ensemble_weights = json.load(f)
    if gate_path.exists():
        with open(gate_path) as f:
            gate_thresholds = json.load(f)

    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}

    # Strategy 1: Load pre-computed test predictions
    pred_file = find_predictions_file()
    if pred_file is not None:
        print(f"Loading pre-computed predictions from {pred_file}")
        pred_df = pd.read_parquet(pred_file)

        test_files = sorted(test_dir.glob('*.txt'))
        result_data = []
        for test_file in test_files:
            log_id = test_file.stem
            tdf = load_well(test_file)
            mask = pred_df['logId'].values == log_id
            well_pred = pred_df[mask]

            if len(well_pred) != len(tdf):
                print(f"  WARNING: {log_id} row mismatch ({len(well_pred)} vs {len(tdf)})")
                # Try to align by depth
                well_pred = well_pred.head(len(tdf))

            predictions = []
            for i in range(len(well_pred)):
                predictions.append({
                    "depth": float(tdf['DEPTH'].values[i]),
                    "POR": float(np.clip(well_pred['POR'].values[i], 0, 30)),
                    "PERM": float(np.clip(well_pred['PERM'].values[i], 0.001, 500)),
                    "SW": float(np.clip(well_pred['SW'].values[i], 0, 99.9)),
                })
            result_data.append({"logId": log_id, "predictions": predictions})

        result = {"modelId": "", "modelName": "RPPWLC_Ensemble_v1", "version": "1.0",
                  "resultData": result_data}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        total = sum(len(r['predictions']) for r in result_data)
        print(f"Saved {len(result_data)} wells, {total} predictions -> {output_path}")
        return

    # Strategy 2: Build features and run model inference
    print("No pre-computed predictions found, running inference...")
    model_files = find_model_files()
    if not model_files:
        print("ERROR: No predictions file or model files found!")
        sys.exit(1)

    import pickle
    models = {}
    for name, path in model_files.items():
        with open(path, 'rb') as f:
            models[name] = pickle.load(f)

    test_files = sorted(test_dir.glob('*.txt'))
    result_data = []

    for test_file in test_files:
        log_id = test_file.stem
        df = load_well(test_file)
        df['logId'] = log_id
        df = clean_data(df, config)
        df = build_features(df)

        available = [c for c in feat_cols if c in df.columns]
        X = df[available].values.astype(np.float32)
        if len(available) < len(feat_cols):
            X_full = np.zeros((len(X), len(feat_cols)), dtype=np.float32)
            for i, c in enumerate(feat_cols):
                if c in available:
                    X_full[:, i] = X[:, available.index(c)]
            X = X_full
        X = np.nan_to_num(X, nan=-999.0)

        preds = {'POR': [], 'PERM': [], 'SW': []}
        for name, model_data in models.items():
            for t in ['POR', 'PERM', 'SW']:
                p = model_data[f'predict_{t.lower()}'](X)
                preds[t].append(p)

        por = np.mean(preds['POR'], axis=0)
        perm = np.mean(preds['PERM'], axis=0)
        sw = np.mean(preds['SW'], axis=0)

        predictions = []
        for i in range(len(df)):
            predictions.append({
                "depth": float(df['DEPTH'].values[i]),
                "POR": float(np.clip(por[i], 0, 30)),
                "PERM": float(np.clip(perm[i], 0.001, 500)),
                "SW": float(np.clip(sw[i], 0, 99.9)),
            })
        result_data.append({"logId": log_id, "predictions": predictions})

    result = {"modelId": "", "modelName": "RPPWLC_Ensemble_v1", "version": "1.0",
              "resultData": result_data}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    total = sum(len(r['predictions']) for r in result_data)
    print(f"Saved {len(result_data)} wells, {total} predictions -> {output_path}")


if __name__ == '__main__':
    main()
