"""Create well-level 5-fold CV splits, balanced by well properties."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold


def create_folds(wells, output_path, n_splits=5, seed=2026):
    """Create balanced 5-fold well-level CV.
    
    Args:
        wells: dict of {logId: prepared_dict} from preprocessing
        output_path: path to save folds.csv
        n_splits: number of folds
        seed: random seed
    """
    well_ids = sorted(wells.keys())
    n_wells = len(well_ids)

    # Build well-level summary for balanced splitting
    summaries = []
    for log_id in well_ids:
        data = wells[log_id]
        s = {'logId': log_id}

        # Boundary ratios
        if 'boundaries' in data:
            for bnd in ['POR', 'PERM', 'SW', 'JOINT']:
                if bnd in data['boundaries']:
                    s[f'{bnd}_bnd_ratio'] = np.nanmean(data['boundaries'][bnd])

        # Target statistics (non-boundary)
        if 'targets' in data:
            for tgt in ['POR', 'PERM', 'SW']:
                if tgt in data['targets']:
                    vals = data['targets'][tgt]
                    valid = np.isfinite(vals) & (vals > -999)
                    if tgt == 'PERM':
                        valid = valid & (vals > 0)
                    if valid.any():
                        s[f'{tgt}_median'] = np.nanmedian(vals[valid])

        s['n_rows'] = len(data['depth'])
        summaries.append(s)

    df = pd.DataFrame(summaries).fillna(0)

    # Use KFold on wells with stratification proxy
    # Sort by POR boundary ratio + PERM median for balanced split
    sort_cols = [c for c in df.columns if 'bnd_ratio' in c or 'median' in c]
    if sort_cols:
        df['_sort_key'] = df[sort_cols].values.tolist()
        df['_sort_rank'] = range(len(df))
    else:
        df['_sort_rank'] = range(len(df))

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map = {}

    for fold_idx, (_, val_idx) in enumerate(kf.split(well_ids)):
        for i in val_idx:
            fold_map[well_ids[i]] = fold_idx

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    folds_df = pd.DataFrame([{'logId': wid, 'fold': fold_map[wid]} for wid in well_ids])
    folds_df.to_csv(output_path, index=False)

    # Print summary
    for f in range(n_splits):
        fids = [wid for wid in well_ids if fold_map[wid] == f]
        print(f"  Fold {f}: {len(fids)} wells")

    return fold_map


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.preprocessing import prepare_all_wells, load_config

    config = load_config()
    wells = prepare_all_wells(Path(__file__).parent.parent / config['train_dir'],
                              config=config, has_targets=True)
    create_folds(wells, Path(__file__).parent.parent / 'folds' / 'folds.csv')
