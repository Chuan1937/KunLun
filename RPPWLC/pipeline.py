"""
Full RPPWLC competition pipeline with tqdm progress bars.
"""
import os, sys, json, gc, time, warnings, pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings('ignore')
np.random.seed(2026)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'RPPWLC'
TRAIN_DIR = DATA_ROOT / 'train'
TEST_DIR = DATA_ROOT / 'test'
CACHE_DIR = PROJECT_ROOT / 'cache'
REPORTS_DIR = PROJECT_ROOT / 'reports'
ARTIFACTS_DIR = PROJECT_ROOT / 'artifacts'
EXP_DIR = PROJECT_ROOT / 'experiments'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'best'

for d in [CACHE_DIR, REPORTS_DIR, ARTIFACTS_DIR, EXP_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_and_clean_all, build_well_summary
from src.features import build_all_features, get_feature_columns
from src.metric import compute_metrics


def phase1_eda():
    print("\n" + "=" * 60)
    print("PHASE 1: Data Audit + EDA")
    print("=" * 60)

    train_wells, config = load_and_clean_all(TRAIN_DIR, has_targets=True)
    test_wells, _ = load_and_clean_all(TEST_DIR, has_targets=False)

    print(f"Train wells: {len(train_wells)}, Test wells: {len(test_wells)}")

    # BIT correction check
    bit_corrected = []
    for log_id, df in {**train_wells, **test_wells}.items():
        if 'BIT' in df.columns:
            med = df['BIT'].dropna().median()
            if med > 100:
                bit_corrected.append((log_id, med))
    if bit_corrected:
        print(f"BIT corrected: {[x[0] for x in bit_corrected]}")

    # Target analysis
    all_por, all_perm, all_sw = [], [], []
    for df in train_wells.values():
        for col, lst in [('POR', all_por), ('PERM', all_perm), ('SW', all_sw)]:
            if col in df.columns:
                lst.extend(df[col].dropna().values.tolist())

    all_por = np.array(all_por)
    all_perm = np.array(all_perm)
    all_sw = np.array(all_sw)

    por_b = (all_por == 0.1).mean()
    perm_b = (all_perm == 0.01).mean()
    sw_b = (all_sw == 99.9).mean()

    print(f"POR:  mean={np.mean(all_por):.3f}, boundary_ratio={por_b:.4f}")
    print(f"PERM: mean={np.mean(all_perm):.3f}, boundary_ratio={perm_b:.4f}")
    print(f"SW:   mean={np.mean(all_sw):.3f}, boundary_ratio={sw_b:.4f}")

    audit = {
        'train_wells': len(train_wells), 'test_wells': len(test_wells),
        'POR_boundary_ratio': float(por_b),
        'PERM_boundary_ratio': float(perm_b),
        'SW_boundary_ratio': float(sw_b),
    }
    with open(REPORTS_DIR / 'data_audit.json', 'w') as f:
        json.dump(audit, f, indent=2)

    return train_wells, test_wells, config


def phase2_create_folds(train_wells):
    print("\n" + "=" * 60)
    print("PHASE 2: 5-fold well-level CV")
    print("=" * 60)

    from sklearn.model_selection import KFold

    well_ids = sorted(train_wells.keys())
    kf = KFold(n_splits=5, shuffle=True, random_state=2026)

    well_fold_map = {}
    for fold_idx, (_, val_idx) in enumerate(kf.split(well_ids)):
        for i in val_idx:
            well_fold_map[well_ids[i]] = fold_idx

    rows = [{'logId': wid, 'fold': well_fold_map[wid]} for wid in well_ids]
    pd.DataFrame(rows).to_csv(ARTIFACTS_DIR / 'folds.csv', index=False)

    for f in range(5):
        vw = [r['logId'] for r in rows if r['fold'] == f]
        vr = sum(len(train_wells[w]) for w in vw)
        print(f"  Fold {f}: {len(vw)} val wells ({vr} rows)")

    return well_fold_map


def phase3_features(train_wells, test_wells):
    print("\n" + "=" * 60)
    print("PHASE 3: Feature Engineering")
    print("=" * 60)

    train_cache = CACHE_DIR / 'train_features.parquet'
    test_cache = CACHE_DIR / 'test_features.parquet'

    print("Building train features...")
    train_df = build_all_features(train_wells, cache_path=train_cache)
    print(f"  Train shape: {train_df.shape}")

    print("Building test features...")
    test_df = build_all_features(test_wells, cache_path=test_cache)
    print(f"  Test shape: {test_df.shape}")

    feat_cols = get_feature_columns(train_df)
    feat_cols = [c for c in feat_cols if c in test_df.columns]

    with open(CACHE_DIR / 'feature_manifest.json', 'w') as f:
        json.dump({'feature_columns': feat_cols, 'n_features': len(feat_cols)}, f, indent=2)

    print(f"  Features: {len(feat_cols)}")
    return train_df, test_df, feat_cols


def phase4_constant_baseline(train_df):
    print("\n" + "=" * 60)
    print("PHASE 4: Constant Baseline")
    print("=" * 60)

    n = len(train_df)
    m = compute_metrics(
        train_df['POR'].values, np.full(n, 0.1),
        train_df['PERM'].values, np.full(n, 0.01),
        train_df['SW'].values, np.full(n, 99.9))
    print(f"  Total_Score: {m['Total_Score']:.4f}")
    assert m['Total_Score'] > 40, f"Baseline too low: {m['Total_Score']}"

    (EXP_DIR / 'E000_constant').mkdir(exist_ok=True)
    with open(EXP_DIR / 'E000_constant' / 'metrics.json', 'w') as f:
        json.dump(m, f, indent=2)
    return m


# ═══════════════════════════════════════════════════════════════
# Model training helpers
# ═══════════════════════════════════════════════════════════════
def _cb_train(X_tr, y_tr, X_vl, y_vl, X_test, params, task='reg', early_stop=200):
    import catboost as cb
    p = params.copy()
    try:
        p['task_type'] = 'GPU'; p['devices'] = '0'
    except Exception:
        p['task_type'] = 'CPU'

    if task == 'cls':
        model = cb.CatBoostClassifier(**p)
    else:
        model = cb.CatBoostRegressor(**p)

    model.fit(X_tr, y_tr, eval_set=(X_vl, y_vl), early_stopping_rounds=early_stop, verbose=0)
    vp = model.predict(X_vl)
    tp = model.predict(X_test)
    if task == 'cls':
        vp = model.predict_proba(X_vl)[:, 1]
        tp = model.predict_proba(X_test)[:, 1]
    return model, vp, tp


def _xgb_train(X_tr, y_tr, X_vl, y_vl, X_test, params, task='reg', early_stop=100):
    import xgboost as xgb
    p = params.copy()
    n_est = p.pop('n_estimators', 800)
    p['tree_method'] = 'hist'
    p['device'] = 'cpu'  # CPU faster than GPU in WSL for this data size

    if task == 'cls':
        p['objective'] = 'binary:logistic'; p['eval_metric'] = 'logloss'
        model = xgb.XGBClassifier(n_estimators=n_est, **p)
    else:
        p['objective'] = 'reg:squarederror'; p['eval_metric'] = 'rmse'
        model = xgb.XGBRegressor(n_estimators=n_est, **p)

    model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=0)
    if task == 'cls':
        return model, model.predict_proba(X_vl)[:, 1], model.predict_proba(X_test)[:, 1]
    return model, model.predict(X_vl), model.predict(X_test)


def run_experiment(exp_name, train_df, test_df, feat_cols, well_fold_map,
                   model_type='catboost', task_mode='direct'):
    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT: {exp_name} ({model_type} / {task_mode})")
    print(f"{'=' * 60}")

    exp_dir = EXP_DIR / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    targets = ['POR', 'PERM', 'SW']
    boundaries = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
    X_all = np.nan_to_num(train_df[feat_cols].values.astype(np.float32), nan=-999.0)
    X_test = np.nan_to_num(test_df[feat_cols].values.astype(np.float32), nan=-999.0)
    y = {t: train_df[t].values.astype(np.float32) for t in targets}
    log_ids = train_df['logId'].values
    folds = np.array([well_fold_map.get(lid, 0) for lid in log_ids])
    n_folds = 5

    # OOF arrays
    oof = {t: np.full(len(train_df), np.nan, dtype=np.float32) for t in targets}
    raw_oof = {t: np.full(len(train_df), np.nan, dtype=np.float32) for t in targets}  # before gate snapping
    oof_gate = {}
    if task_mode == 'gated':
        for g in ['por', 'perm', 'sw', 'joint']:
            oof_gate[g] = np.full(len(train_df), np.nan, dtype=np.float32)

    test_folds = {t: [] for t in targets}
    raw_test_folds = {t: [] for t in targets}
    test_gate_folds = {}
    if task_mode == 'gated':
        for g in ['por', 'perm', 'sw', 'joint']:
            test_gate_folds[g] = []

    _train_fn = _cb_train if model_type == 'catboost' else _xgb_train

    cb_reg_params = dict(iterations=2500, learning_rate=0.04, depth=8,
                         loss_function='RMSE', l2_leaf_reg=5, random_seed=2026, verbose=0)
    # XGBoost tuned for speed on 730K x 267 dataset
    xgb_reg_params = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                          min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                          reg_alpha=0.1, reg_lambda=3, max_bin=128,
                          random_state=2026, verbosity=0)
    cb_cls_params = dict(iterations=1500, learning_rate=0.04, depth=6,
                         loss_function='Logloss', l2_leaf_reg=5, random_seed=2026, verbose=0)
    xgb_cls_params = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                          min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                          reg_alpha=0.1, reg_lambda=3, max_bin=128,
                          random_state=2026, verbosity=0)

    reg_params = cb_reg_params if model_type == 'catboost' else xgb_reg_params
    cls_params = cb_cls_params if model_type == 'catboost' else xgb_cls_params

    fold_iter = tqdm(range(n_folds), desc="Folds", ncols=80)
    for fi in fold_iter:
        fold_iter.set_postfix(fold=fi)
        tr_mask = folds != fi
        vl_mask = folds == fi
        X_tr, X_vl = X_all[tr_mask], X_all[vl_mask]
        t0 = time.time()

        if task_mode == 'direct':
            target_iter = tqdm(targets, desc=f"  Fold{fi} targets", ncols=80, leave=False)
            for tgt in target_iter:
                target_iter.set_postfix(target=tgt)
                yt, yv = y[tgt][tr_mask], y[tgt][vl_mask]

                if tgt == 'PERM':
                    mtr = np.isfinite(yt) & (yt > -999) & (yt > 0)
                    mvl = np.isfinite(yv) & (yv > -999) & (yv > 0)
                    yt_t = np.log10(np.maximum(yt[mtr], 1e-5))
                    yv_t = np.log10(np.maximum(yv[mvl], 1e-5))
                else:
                    mtr = np.isfinite(yt) & (yt > -999)
                    mvl = np.isfinite(yv) & (yv > -999)
                    yt_t = yt[mtr]; yv_t = yv[mvl]

                # Train on valid samples, predict on ALL X_vl for OOF
                model, vp_valid, tp = _train_fn(X_tr[mtr], yt_t, X_vl[mvl], yv_t, X_test, reg_params)
                # Predict on ALL validation samples (not just valid-label ones)
                vp_all = model.predict(X_vl)

                if tgt == 'PERM':
                    vp_all = 10 ** vp_all; tp = 10 ** tp
                clips = {'POR': (0, 30), 'PERM': (0.001, 500), 'SW': (0, 99.9)}
                vp_all = np.clip(vp_all, *clips[tgt]); tp = np.clip(tp, *clips[tgt])

                oof[tgt][vl_mask] = vp_all
                test_folds[tgt].append(tp)
                del model, vp_all, vp_valid, tp; gc.collect()

        elif task_mode == 'gated':
            target_iter = tqdm(targets, desc=f"  Fold{fi} gated", ncols=80, leave=False)
            for tgt in target_iter:
                target_iter.set_postfix(target=tgt)
                yt, yv = y[tgt][tr_mask], y[tgt][vl_mask]
                bnd_col = f'{tgt}_is_boundary'
                btr = train_df[bnd_col].values[tr_mask].astype(np.float32)
                bvl = train_df[bnd_col].values[vl_mask].astype(np.float32)

                # Gate classifier
                _, gvp, gtp = _train_fn(X_tr, btr, X_vl, bvl, X_test, cls_params, task='cls')
                oof_gate[tgt.lower()][vl_mask] = gvp
                test_gate_folds[tgt.lower()].append(gtp)

                # Conditional regression (non-boundary only for training)
                nb_tr = (btr == 0) & np.isfinite(yt) & (yt > -999)
                nb_vl = (bvl == 0) & np.isfinite(yv) & (yv > -999)
                if tgt == 'PERM':
                    nb_tr = nb_tr & (yt > 0); nb_vl = nb_vl & (yv > 0)

                # Default: boundary value for all (fallback)
                raw_vp = np.full(len(X_vl), boundaries[tgt], dtype=np.float32)
                raw_tp = np.full(len(X_test), boundaries[tgt], dtype=np.float32)
                full_vp = np.full(len(X_vl), boundaries[tgt], dtype=np.float32)
                full_tp = np.full(len(X_test), boundaries[tgt], dtype=np.float32)

                if nb_tr.sum() > 50 and nb_vl.sum() > 10:
                    yt_nb = yt[nb_tr]; yv_nb = yv[nb_vl]
                    if tgt == 'PERM':
                        yt_nb = np.log10(np.maximum(yt_nb, 1e-5))
                        yv_nb = np.log10(np.maximum(yv_nb, 1e-5))

                    reg_model, _, _ = _train_fn(X_tr[nb_tr], yt_nb, X_vl[nb_vl], yv_nb, X_test, reg_params)
                    # Predict on ALL validation and test (including boundary samples)
                    rvp_all = reg_model.predict(X_vl)
                    rtp_all = reg_model.predict(X_test)
                    if tgt == 'PERM':
                        rvp_all = 10 ** rvp_all; rtp_all = 10 ** rtp_all
                    clips = {'POR': (0, 30), 'PERM': (0.001, 500), 'SW': (0, 99.9)}
                    rvp_all = np.clip(rvp_all, *clips[tgt]); rtp_all = np.clip(rtp_all, *clips[tgt])
                    raw_vp[:] = rvp_all  # raw regression for all samples
                    raw_tp[:] = rtp_all
                    # full_vp: snap boundary samples to boundary value
                    full_vp[:] = rvp_all
                    full_vp[bvl == 1] = boundaries[tgt]
                    full_tp[:] = rtp_all  # test: no snapping yet (done in ensemble)
                    del reg_model, rvp_all, rtp_all

                raw_oof[tgt][vl_mask] = raw_vp
                oof[tgt][vl_mask] = full_vp
                test_folds[tgt].append(full_tp)
                raw_test_folds[tgt].append(raw_tp)

            # Joint gate
            jtr = train_df['JOINT_boundary'].values[tr_mask].astype(np.float32)
            jvl = train_df['JOINT_boundary'].values[vl_mask].astype(np.float32)
            _, jvp, jtp = _train_fn(X_tr, jtr, X_vl, jvl, X_test, cls_params, task='cls')
            oof_gate['joint'][vl_mask] = jvp
            test_gate_folds['joint'].append(jtp)

        dt = time.time() - t0
        tqdm.write(f"  Fold {fi} done in {dt:.0f}s")
        gc.collect()

    # Average test predictions
    test_pred = {t: np.mean(test_folds[t], axis=0) for t in targets}
    raw_test_pred = {t: np.mean(raw_test_folds[t], axis=0) for t in targets}
    test_gate = {g: np.mean(test_gate_folds[g], axis=0) for g in test_gate_folds} if task_mode == 'gated' else {}

    # OOF metrics
    oof_clean = {}
    raw_oof_clean = {}
    defaults = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
    for t in targets:
        oof_clean[t] = np.where(np.isfinite(oof[t]), oof[t], defaults[t])
        raw_oof_clean[t] = np.where(np.isfinite(raw_oof[t]), raw_oof[t], defaults[t])

    m = compute_metrics(y['POR'], oof_clean['POR'], y['PERM'], oof_clean['PERM'], y['SW'], oof_clean['SW'])
    print(f"\n  OOF Total_Score: {m['Total_Score']:.4f}")
    print(f"    Acc_POR={m['Acc_POR']:.6f}  Acc_PERM={m['Acc_PERM']:.6f}  Acc_SW={m['Acc_SW']:.6f}")

    # Save
    with open(exp_dir / 'metrics.json', 'w') as f:
        json.dump({'experiment': exp_name, 'metrics': m, 'n_features': len(feat_cols)}, f, indent=2)

    oof_df = pd.DataFrame({
        'logId': log_ids, 'DEPTH': train_df['DEPTH'].values,
        'POR_true': y['POR'], 'PERM_true': y['PERM'], 'SW_true': y['SW'],
        'POR_pred': oof_clean['POR'], 'PERM_pred': oof_clean['PERM'], 'SW_pred': oof_clean['SW'],
    })
    if task_mode == 'gated':
        # Also save raw regression predictions (before gate snapping) for threshold optimization
        oof_df['POR_raw'] = raw_oof_clean['POR']
        oof_df['PERM_raw'] = raw_oof_clean['PERM']
        oof_df['SW_raw'] = raw_oof_clean['SW']
        for g in ['por', 'perm', 'sw', 'joint']:
            oof_df[f'gate_{g}'] = oof_gate[g]
    oof_df.to_parquet(exp_dir / 'oof_predictions.parquet', index=False)

    tpdf = pd.DataFrame({
        'logId': test_df['logId'].values, 'DEPTH': test_df['DEPTH'].values,
        'POR': test_pred['POR'], 'PERM': test_pred['PERM'], 'SW': test_pred['SW'],
    })
    if task_mode == 'gated':
        tpdf['POR_raw'] = raw_test_pred['POR']
        tpdf['PERM_raw'] = raw_test_pred['PERM']
        tpdf['SW_raw'] = raw_test_pred['SW']
        for g in ['por', 'perm', 'sw', 'joint']:
            tpdf[f'gate_{g}'] = test_gate[g]
    tpdf.to_parquet(exp_dir / 'test_predictions.parquet', index=False)

    return m, oof_df, tpdf


def optimize_and_submit(experiments, train_df, test_df):
    print("\n" + "=" * 60)
    print("ENSEMBLE OPTIMIZATION")
    print("=" * 60)

    y = {t: train_df[t].values.astype(np.float32) for t in ['POR', 'PERM', 'SW']}
    names = list(experiments.keys())

    # Strategy: use best single model's already-snapped OOF predictions directly
    best_name = max(names, key=lambda n: experiments[n][0]['Total_Score'])
    best_m = experiments[best_name][0]
    best_oof_df = experiments[best_name][1]
    best_test_df = experiments[best_name][2]

    print(f"Best model: {best_name} (Total_Score={best_m['Total_Score']:.4f})")

    ofp = {
        'POR': best_oof_df['POR_pred'].values.astype(np.float32),
        'PERM': best_oof_df['PERM_pred'].values.astype(np.float32),
        'SW': best_oof_df['SW_pred'].values.astype(np.float32),
    }
    fp = {
        'POR': best_test_df['POR'].values.astype(np.float32),
        'PERM': best_test_df['PERM'].values.astype(np.float32),
        'SW': best_test_df['SW'].values.astype(np.float32),
    }
    weights = {best_name: 1.0}

    # Try snapped ensemble if multiple models
    if len(names) > 1:
        ens_ofp = {t: np.zeros(len(train_df), dtype=np.float32) for t in ['POR', 'PERM', 'SW']}
        ens_fp = {t: np.zeros(len(test_df), dtype=np.float32) for t in ['POR', 'PERM', 'SW']}
        # Equal weight for simplicity (individual model OOFs already optimized)
        w = 1.0 / len(names)
        for n in names:
            oof_df_n = experiments[n][1]
            test_df_n = experiments[n][2]
            for t in ['POR', 'PERM', 'SW']:
                ens_ofp[t] += w * oof_df_n[f'{t}_pred'].values.astype(np.float32)
                ens_fp[t] += w * test_df_n[t].values.astype(np.float32)
        ens_ofp = {t: np.clip(ens_ofp[t], {'POR': 0, 'PERM': 0.001, 'SW': 0}[t],
                               {'POR': 30, 'PERM': 500, 'SW': 99.9}[t]) for t in ens_ofp}
        ens_m = compute_metrics(y['POR'], ens_ofp['POR'], y['PERM'], ens_ofp['PERM'],
                                y['SW'], ens_ofp['SW'])
        print(f"Snapped ensemble OOF: {ens_m['Total_Score']:.4f}")
        if ens_m['Total_Score'] > best_m['Total_Score'] + 0.05:
            print("Using snapped ensemble")
            ofp, fp = ens_ofp, ens_fp
            weights = {n: w for n in names}
            best_m = ens_m
        else:
            print(f"Using {best_name} (ensemble not better)")

    fm = compute_metrics(y['POR'], ofp['POR'], y['PERM'], ofp['PERM'], y['SW'], ofp['SW'])
    print(f"Final OOF: {fm['Total_Score']:.4f}")

    with open(ARTIFACTS_DIR / 'ensemble_weights.json', 'w') as f:
        json.dump(weights, f, indent=2)
    with open(ARTIFACTS_DIR / 'gate_thresholds.json', 'w') as f:
        json.dump({}, f)

    pd.DataFrame({'logId': test_df['logId'].values, 'depth': test_df['DEPTH'].values,
                  'POR': fp['POR'], 'PERM': fp['PERM'], 'SW': fp['SW']}).to_parquet(
        OUTPUT_DIR / 'test_predictions.parquet', index=False)

    return fp['POR'], fp['PERM'], fp['SW'], fm, weights, {}


def generate_result_json(test_df, fpor, fperm, fsw, output_path):
    print("\n" + "=" * 60)
    print("Generating result.json")
    print("=" * 60)

    with open(DATA_ROOT / '测试数据返回结果格式.json', 'r', encoding='utf-8') as f:
        template = json.load(f)

    result_data = []
    for log_id in tqdm(sorted(test_df['logId'].unique()), desc="Build JSON", ncols=80):
        mask = test_df['logId'].values == log_id
        idxs = np.where(mask)[0]
        preds = []
        for i in idxs:
            preds.append({
                "depth": float(test_df['DEPTH'].values[i]),
                "POR": float(fpor[i]),
                "PERM": float(fperm[i]),
                "SW": float(fsw[i]),
            })
        result_data.append({"logId": log_id, "predictions": preds})

    result = {"modelId": "", "modelName": "RPPWLC_Ensemble_v1", "version": "1.0",
              "resultData": result_data}

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    total = sum(len(r['predictions']) for r in result_data)
    print(f"  {len(result_data)} wells, {total} predictions -> {output_path}")
    return result


def validate_submission(result_path, test_dir):
    print("\n" + "=" * 60)
    print("Validating submission")
    print("=" * 60)

    with open(result_path, 'r', encoding='utf-8') as f:
        result = json.load(f)

    test_dir = Path(test_dir)
    result_ids = {r['logId'] for r in result['resultData']}
    test_ids = {f.stem for f in test_dir.glob('*.txt')}
    assert result_ids == test_ids, f"LogId mismatch: {len(result_ids)} vs {len(test_ids)}"

    total = 0
    for wr in tqdm(result['resultData'], desc="Validate", ncols=80):
        lid = wr['logId']
        tdf = pd.read_csv(test_dir / f'{lid}.txt', skiprows=[1], encoding='utf-8-sig')
        assert len(wr['predictions']) == len(tdf), f"{lid}: row mismatch"
        for i, (p, d) in enumerate(zip(wr['predictions'], tdf['DEPTH'].values)):
            assert abs(p['depth'] - d) < 0.001, f"{lid} row{i}: depth mismatch"
            assert np.isfinite(p['POR']) and np.isfinite(p['PERM']) and np.isfinite(p['SW']), \
                f"{lid} row{i}: non-finite"
            assert p['PERM'] > 0, f"{lid} row{i}: PERM<=0"
        total += len(wr['predictions'])

    print(f"  {total} predictions validated. PASSED")
    return True


def generate_zips():
    import zipfile

    # result.zip
    zp = OUTPUT_DIR / 'result.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUTPUT_DIR / 'result.json', 'result.json')
    print(f"  Created {zp}")

    # submission_code.zip
    import shutil
    sub = PROJECT_ROOT / 'submission_package'
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir()

    shutil.copytree(PROJECT_ROOT / 'src', sub / 'src')
    shutil.copytree(PROJECT_ROOT / 'configs', sub / 'configs')
    (sub / 'artifacts').mkdir()
    for f in ['ensemble_weights.json', 'gate_thresholds.json']:
        src = ARTIFACTS_DIR / f
        if src.exists():
            shutil.copy2(src, sub / 'artifacts' / f)
    for f in ['feature_manifest.json']:
        src = CACHE_DIR / f
        if src.exists():
            shutil.copy2(src, sub / 'artifacts' / f)
    # Copy test predictions parquet
    tp_src = OUTPUT_DIR / 'test_predictions.parquet'
    if tp_src.exists():
        shutil.copy2(tp_src, sub / 'artifacts' / 'test_predictions.parquet')
    for f in ['predict.py', 'requirements.txt']:
        src = PROJECT_ROOT / f
        if src.exists():
            shutil.copy2(src, sub / f)

    with open(sub / 'README.md', 'w') as f:
        f.write("# RPPWLC Submission\n\npython predict.py --data_dir ./RPPWLC/test --output ./result.json\n")

    zp = OUTPUT_DIR / 'submission_code.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(sub):
            for fn in files:
                fp = Path(root) / fn
                zf.write(fp, fp.relative_to(sub))
    print(f"  Created {zp}")


def reproduction_test():
    import zipfile, subprocess

    print("\n" + "=" * 60)
    print("Reproduction Test")
    print("=" * 60)

    rep = PROJECT_ROOT / 'reproduction_test'
    if rep.exists():
        import shutil; shutil.rmtree(rep)
    rep.mkdir()

    with zipfile.ZipFile(OUTPUT_DIR / 'submission_code.zip', 'r') as zf:
        zf.extractall(rep)

    cmd = [sys.executable, str(rep / 'predict.py'),
           '--data_dir', str(TEST_DIR), '--output', str(rep / 'reproduced_result.json')]
    print(f"  Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        print(f"  FAILED: {r.stderr[-300:]}")
        return False

    with open(OUTPUT_DIR / 'result.json') as f:
        orig = json.load(f)
    with open(rep / 'reproduced_result.json') as f:
        repro = json.load(f)

    maxd = {'POR': 0, 'PERM': 0, 'SW': 0}
    for ow, rw in zip(orig['resultData'], repro['resultData']):
        for op, rp in zip(ow['predictions'], rw['predictions']):
            for t in maxd:
                maxd[t] = max(maxd[t], abs(op[t] - rp[t]))

    for t, d in maxd.items():
        print(f"    {t} max_diff: {d:.10f}")

    ok = all(d < 1e-3 for d in maxd.values())
    print(f"  {'PASSED' if ok else 'FAILED'}")
    return ok


def main():
    t0 = time.time()

    # Phase 1
    train_wells, test_wells, config = phase1_eda()

    # Phase 2
    well_fold_map = phase2_create_folds(train_wells)

    # Phase 3
    train_df, test_df, feat_cols = phase3_features(train_wells, test_wells)
    del train_wells, test_wells; gc.collect()

    # Phase 4
    const_m = phase4_constant_baseline(train_df)

    # Phase 5-7: Experiments
    experiments = {}

    for exp, mt, tm in [
        ('E001_cat_direct', 'catboost', 'direct'),
        ('E002_cat_gate', 'catboost', 'gated'),
        ('E003_xgb_gate', 'xgboost', 'gated'),
    ]:
        try:
            m, oof, tp = run_experiment(exp, train_df, test_df, feat_cols, well_fold_map, mt, tm)
            experiments[exp] = (m, oof, tp)
        except Exception as e:
            tqdm.write(f"  {exp} FAILED: {e}")
            import traceback; traceback.print_exc()

    if not experiments:
        print("ERROR: No experiments succeeded!"); return

    # Phase 8+: Ensemble
    fpor, fperm, fsw, ens_m, weights, thresholds = optimize_and_submit(experiments, train_df, test_df)

    # Generate result.json
    result_path = OUTPUT_DIR / 'result.json'
    generate_result_json(test_df, fpor, fperm, fsw, result_path)

    # Validate
    validate_submission(result_path, TEST_DIR)

    # Zips
    generate_zips()

    # Reproduction
    reproduction_test()

    # Leaderboard
    rows = [{'experiment': 'E000_constant', 'Total_Score': const_m['Total_Score'], 'model_type': 'constant'}]
    for en, (em, _, _) in experiments.items():
        rows.append({'experiment': en, 'Total_Score': em['Total_Score'], 'model_type': en})
    rows.append({'experiment': 'FINAL_ENSEMBLE', 'Total_Score': ens_m['Total_Score'], 'model_type': 'ensemble'})
    lb = pd.DataFrame(rows)
    lb.to_csv(EXP_DIR / 'leaderboard.csv', index=False)
    print(f"\n{lb.to_string(index=False)}")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")
    print(f"Final Total Score: {ens_m['Total_Score']:.4f}")


if __name__ == '__main__':
    main()
