"""
RPPWLC储层参数预测 — PERM MoE + POR直接回归 + SW对数回归

方法概述：
- 特征工程：284维测井曲线工程特征（滚动统计、导数、物理特征等）
- 门控分类器：XGBoost二分类，识别边界值(POR=0.1, PERM=0.01, SW=99.9)
- PERM回归：混合专家模型(MoE)，按渗透率范围训练3个专用XGBoost模型并加权融合
- POR回归：XGBoost直接回归（无变换）
- SW回归：XGBoost对数空间回归

用法：
    python predict.py --data_dir ./data/test --output ./result.json
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BOUNDARIES = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VALID_RANGES = {'POR': (0, 30), 'PERM': (0.001, 500), 'SW': (0, 100)}
BASE_CURVES = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']


def load_wells(data_dir, has_targets=False):
    """加载目录下所有测井txt文件。"""
    data_dir = Path(data_dir)
    wells = {}
    for fp in sorted(data_dir.glob('*.txt')):
        lid = fp.stem
        try:
            df = pd.read_csv(fp, sep=r'\s+', comment='#')
        except Exception:
            continue
        if len(df) == 0:
            continue
        depth = df['DEPTH'].values.astype(np.float32) if 'DEPTH' in df.columns else \
            np.arange(len(df), dtype=np.float32) * 0.1
        channels = {}
        for c in BASE_CURVES:
            if c in df.columns:
                channels[c] = df[c].values.astype(np.float32)
        entry = {'depth': depth, 'channels': channels}
        if has_targets:
            entry['targets'] = {}
            for t in ['POR', 'PERM', 'SW']:
                if t in df.columns:
                    entry['targets'][t] = df[t].values.astype(np.float64)
        wells[lid] = entry
    return wells


def extract_features(channels, depth):
    """从单口井的测井曲线提取工程特征。返回 (N, n_features) 数组。"""
    N = len(depth)
    feat = {}
    for c in BASE_CURVES:
        feat[c] = channels.get(c, np.zeros(N, np.float32))

    dep = depth
    dt = float(np.median(np.diff(dep))) if N > 1 else 0.1
    dt = dt if np.isfinite(dt) and dt > 0 else 0.1

    # 基础派生
    feat['log_RT'] = np.log1p(np.maximum(feat['RT'], 0))
    feat['log_RXO'] = np.log1p(np.maximum(feat['RXO'], 0))
    feat['CAL_minus_BIT'] = feat['CAL'] - feat['BIT']
    feat['DEN_x_CNL'] = feat['DEN'] * feat['CNL']

    # 滚动统计
    for c in ['GR', 'DEN', 'AC', 'CNL', 'RT', 'RXO']:
        s = pd.Series(feat[c])
        for wname, wsize in [('w5', 5), ('w11', 11), ('w21', 21), ('w51', 51), ('w101', 101)]:
            r = s.rolling(wsize, center=True, min_periods=1)
            feat[f'{c}_{wname}_mean'] = r.mean().to_numpy(dtype=np.float32)
            feat[f'{c}_{wname}_std'] = r.std().fillna(0).to_numpy(dtype=np.float32)
            if wsize >= 21:
                feat[f'{c}_{wname}_min'] = r.min().to_numpy(dtype=np.float32)
                feat[f'{c}_{wname}_max'] = r.max().to_numpy(dtype=np.float32)
                feat[f'{c}_{wname}_median'] = r.median().to_numpy(dtype=np.float32)

    # 导数
    for c in ['GR', 'AC', 'DEN', 'CNL', 'SP', 'PE', 'log_RT', 'log_RXO']:
        feat[f'{c}_d1'] = np.gradient(feat[c]).astype(np.float32)
        feat[f'{c}_d2'] = np.gradient(np.gradient(feat[c])).astype(np.float32)

    # 物理特征
    for rho_ma in [2.65, 2.71, 2.87]:
        tag = str(int(rho_ma * 100))
        feat[f'phiD_{tag}'] = ((rho_ma - feat['DEN']) / (rho_ma - 1.0)).astype(np.float32)
    feat['phiS'] = ((feat['AC'] - 182.0) / (620.0 - 182.0)).astype(np.float32)
    feat['phiN'] = (feat['CNL'] / 100.0).astype(np.float32)
    phiD = feat.get('phiD_265', feat['phiS'])
    feat['phiD_minus_phiN'] = (phiD - feat['phiN']).astype(np.float32)
    feat['phiD_abs_minus_phiN'] = np.abs(phiD - feat['phiN']).astype(np.float32)
    feat['phiD_plus_phiN'] = (phiD + feat['phiN']).astype(np.float32)
    for m_val, tag in [(1.5, '15'), (2.0, '20'), (2.5, '25')]:
        feat[f'archie_logRT_m{tag}'] = (feat['log_RT'] + m_val * np.log(np.maximum(np.abs(phiD), 1e-6))).astype(np.float32)
        feat[f'archie_RT_phi{tag}'] = (feat['RT'] * (np.abs(phiD) ** m_val)).astype(np.float32)
    phi = np.clip(np.abs(phiD), 1e-6, 0.99)
    feat['kozeny'] = (phi ** 3 / (1 - phi) ** 2).astype(np.float32)
    feat['phiD2'] = (phi ** 2).astype(np.float32)
    feat['phiD3'] = (phi ** 3).astype(np.float32)

    # 井内归一化
    for c in BASE_CURVES:
        v = feat[c]
        valid = v[np.isfinite(v) & (np.abs(v) < 1e10)]
        if len(valid) > 0:
            mean, std = np.mean(valid), max(np.std(valid), 1e-6)
            feat[f'{c}_wz'] = ((v - mean) / std).astype(np.float32)
        else:
            feat[f'{c}_wz'] = np.zeros(N, np.float32)

    # 组装
    names = sorted(feat.keys())
    return np.stack([feat[c] for c in names], axis=1).astype(np.float32), names


def build_dataset(wells, has_targets=False):
    """为所有井提取特征，返回 (X, lids, depths, [labels])。"""
    Xs, lids, depths = [], [], []
    all_targets = {t: [] for t in ['POR', 'PERM', 'SW']} if has_targets else None

    for lid in sorted(wells):
        d = wells[lid]
        X_well, feat_names = extract_features(d['channels'], d['depth'])
        Xs.append(X_well)
        lids.extend([lid] * len(d['depth']))
        depths.append(d['depth'])
        if has_targets:
            for t in ['POR', 'PERM', 'SW']:
                all_targets[t].append(d['targets'].get(t, np.full(len(d['depth']), np.nan)))

    X = np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0)
    lids = np.array(lids)
    depths_arr = np.concatenate(depths)

    if has_targets:
        labels = {t: np.concatenate(all_targets[t]) for t in ['POR', 'PERM', 'SW']}
        return X, lids, depths_arr, feat_names, labels
    return X, lids, depths_arr, feat_names


def main():
    parser = argparse.ArgumentParser(description='RPPWLC储层参数预测')
    parser.add_argument('--data_dir', type=str, required=True, help='测试数据目录')
    parser.add_argument('--train_dir', type=str, default='', help='训练数据目录')
    parser.add_argument('--output', type=str, default='result.json', help='输出文件路径')
    parser.add_argument('--seed', type=int, default=2026, help='随机种子')
    args = parser.parse_args()

    np.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    train_dir = Path(args.train_dir) if args.train_dir else data_dir.parent / 'train'
    output_path = Path(args.output)

    from xgboost import XGBClassifier, XGBRegressor

    CLS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
               subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
               max_bin=128, tree_method='hist', random_state=args.seed, n_jobs=8)
    REG = dict(n_estimators=800, learning_rate=0.05, max_depth=7, min_child_weight=10,
               subsample=0.8, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=3,
               max_bin=128, tree_method='hist', random_state=args.seed, n_jobs=8)

    # 训练数据
    print(f"加载训练数据: {train_dir}")
    train_wells = load_wells(train_dir, has_targets=True)
    X_train, train_lids, _, feat_names, labels = build_dataset(train_wells, has_targets=True)
    print(f"  训练井: {len(train_wells)}, 样本: {len(X_train)}, 特征: {X_train.shape[1]}")

    # 标签处理
    info = {}
    for t in ['POR', 'PERM', 'SW']:
        y = labels[t]
        vr = VALID_RANGES[t]
        if t == 'PERM':
            valid = np.isfinite(y) & (y > 0) & (y <= vr[1])
        else:
            valid = np.isfinite(y) & (y >= vr[0]) & (y <= vr[1])
        bnd = np.isclose(y, BOUNDARIES[t], atol=1e-6) & valid
        info[t] = {'y': y, 'valid': valid, 'bnd': bnd, 'nb': valid & ~bnd}

    # 测试数据
    print(f"加载测试数据: {data_dir}")
    test_wells = load_wells(data_dir, has_targets=False)
    X_test, test_lids, test_depths, _ = build_dataset(test_wells, has_targets=False)
    print(f"  测试井: {len(test_wells)}, 样本: {len(X_test)}")

    # 特征对齐（确保测试特征与训练一致）
    if X_test.shape[1] != X_train.shape[1]:
        min_cols = min(X_test.shape[1], X_train.shape[1])
        X_train = X_train[:, :min_cols]
        X_test = X_test[:, :min_cols]

    # === PERM: Mixture of Experts ===
    print("训练PERM MoE...")
    t = 'PERM'
    L = info[t]
    clf_perm = XGBClassifier(**CLS)
    clf_perm.fit(X_train[L['valid']], L['bnd'][L['valid']].astype(int))
    perm_gate = clf_perm.predict_proba(X_test)[:, 1]

    log_y = np.log10(np.maximum(L['y'], 1e-6))
    nb = L['nb']
    regime_preds = {}
    for lo, hi, name in [(-6, 0, 'low'), (0, 1.5, 'mid'), (1.5, 6, 'high')]:
        mask = nb & (log_y >= lo) & (log_y < hi)
        if mask.sum() < 50:
            continue
        reg_r = XGBRegressor(**REG)
        reg_r.fit(X_train[mask], np.log10(np.maximum(L['y'][mask], 1e-5)))
        regime_preds[name] = np.clip(10 ** reg_r.predict(X_test), 0.001, 500)

    log_test = np.log10(np.maximum(np.mean(list(regime_preds.values()), axis=0), 1e-6))
    blend = np.zeros(len(X_test))
    total_w = np.zeros(len(X_test))
    for name, pred in regime_preds.items():
        if name == 'low':
            w = np.clip(1 - log_test / 1.5, 0, 1)
        elif name == 'mid':
            w = np.clip(1 - np.abs(log_test - 0.75) / 0.75, 0, 1)
        else:
            w = np.clip((log_test - 0.75) / 1.5, 0, 1)
        blend += w * pred
        total_w += w
    perm_reg = np.clip(blend / np.maximum(total_w, 1e-6), 0.001, 500)

    # === POR: 直接回归 ===
    print("训练POR...")
    t = 'POR'
    L = info[t]
    clf_por = XGBClassifier(**CLS)
    clf_por.fit(X_train[L['valid']], L['bnd'][L['valid']].astype(int))
    por_gate = clf_por.predict_proba(X_test)[:, 1]
    reg_por = XGBRegressor(**REG)
    reg_por.fit(X_train[L['nb']], L['y'][L['nb']])
    por_reg = np.clip(reg_por.predict(X_test), 0, 30)

    # === SW: 对数回归 ===
    print("训练SW...")
    t = 'SW'
    L = info[t]
    clf_sw = XGBClassifier(**CLS)
    clf_sw.fit(X_train[L['valid']], L['bnd'][L['valid']].astype(int))
    sw_gate = clf_sw.predict_proba(X_test)[:, 1]
    reg_sw = XGBRegressor(**REG)
    reg_sw.fit(X_train[L['nb']], np.log(np.maximum(L['y'][L['nb']], 0.0) + 1.0))
    sw_reg = np.clip(np.exp(reg_sw.predict(X_test)) - 1.0, 0, 100)

    # 门控阈值
    thr = {'POR': 0.24, 'PERM': 0.41, 'SW': 0.15}
    gates = {'POR': por_gate, 'PERM': perm_gate, 'SW': sw_gate}
    regs = {'POR': por_reg, 'PERM': perm_reg, 'SW': sw_reg}

    # 生成JSON
    print("生成预测结果...")
    result_data = []
    for lid in sorted(set(test_lids)):
        mask = test_lids == lid
        preds = []
        for i in np.where(mask)[0]:
            p = {'depth': float(test_depths[i])}
            for target in ['POR', 'PERM', 'SW']:
                if gates[target][i] >= thr[target]:
                    p[target] = BOUNDARIES[target]
                else:
                    p[target] = float(regs[target][i])
            preds.append(p)
        result_data.append({'logId': str(lid), 'predictions': preds})

    result = {
        'modelId': '',
        'modelName': 'PERM_MoE_XGBoost',
        'version': '3.0',
        'resultData': result_data
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    total_pts = sum(len(w['predictions']) for w in result_data)
    print(f"完成！输出: {output_path}")
    print(f"  井数: {len(result_data)}, 总点数: {total_pts}")


if __name__ == '__main__':
    main()
