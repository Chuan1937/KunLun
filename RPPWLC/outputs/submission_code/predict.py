"""
RPPWLC储层参数预测 — XGBoost门控回归模型

方法：XGBoost门控分类器 + 条件回归器
- 门控：识别边界值(POR=0.1, PERM=0.01, SW=99.9)
- 回归：非边界样本使用XGBoost回归预测连续值
- 特征：267维测井曲线工程特征

用法：
    python predict.py --data_dir ./data/test --output ./result.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

BOUNDARIES = {'POR': 0.1, 'PERM': 0.01, 'SW': 99.9}
VALID_RANGES = {'POR': [0, 30], 'PERM': [0.001, 500], 'SW': [0, 100]}
TARGETS = ['POR', 'PERM', 'SW']

# E600A GBM参数（与训练完全一致）
CLS_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                  min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                  reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                  random_state=2026, n_jobs=8)
REG_PARAMS = dict(n_estimators=800, learning_rate=0.05, max_depth=7,
                  min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
                  reg_alpha=0.1, reg_lambda=3, max_bin=128, tree_method='hist',
                  random_state=2026, n_jobs=8)


def main():
    parser = argparse.ArgumentParser(description='RPPWLC储层参数预测')
    parser.add_argument('--data_dir', type=str, required=True, help='测试数据目录')
    parser.add_argument('--train_dir', type=str, default='', help='训练数据目录')
    parser.add_argument('--output', type=str, default='result.json', help='输出路径')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()

    np.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    train_dir = Path(args.train_dir) if args.train_dir else data_dir.parent / 'train'
    output_path = Path(args.output)

    from src.preprocessing import prepare_all_wells, load_config, get_feature_channel_names
    from src.metric import compute_metrics
    from xgboost import XGBClassifier, XGBRegressor

    # 加载数据（使用项目预处理管线，确保特征一致）
    config = load_config()
    feat_names = get_feature_channel_names()
    n_feat = len(feat_names)
    print(f"特征数: {n_feat}")

    # 训练数据
    print(f"加载训练数据: {train_dir}")
    train_wells = prepare_all_wells(train_dir, config=config, has_targets=True)

    # 构建训练矩阵
    def build_matrix(wells, feat_names):
        Xs, lids = [], []
        for lid in sorted(wells):
            ch = wells[lid]['channels']
            N = len(wells[lid]['depth'])
            Xs.append(np.stack([ch.get(n, np.zeros(N, dtype=np.float32))
                                for n in feat_names], axis=1))
            lids.extend([lid] * N)
        X = np.nan_to_num(np.concatenate(Xs, 0), nan=-999.0)
        return X, np.array(lids)

    X_train, train_lids = build_matrix(train_wells, feat_names)

    # 标签
    labels = {}
    for t in TARGETS:
        vals = np.concatenate([train_wells[lid]['targets'][t]
                               for lid in sorted(train_wells)]).astype(np.float64)
        labels[t] = vals

    # 有效性
    info = {}
    for t in TARGETS:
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
    test_wells = prepare_all_wells(data_dir, config=config, has_targets=False)
    X_test, test_lids = build_matrix(test_wells, feat_names)

    # 特征对齐
    if X_test.shape[1] != X_train.shape[1]:
        min_c = min(X_test.shape[1], X_train.shape[1])
        X_train, X_test = X_train[:, :min_c], X_test[:, :min_c]
        print(f"  特征对齐: {min_c}")

    # 训练并预测
    test_preds = {}
    for t in TARGETS:
        print(f"训练 {t}...")
        L = info[t]

        # 门控
        clf = XGBClassifier(**CLS_PARAMS)
        clf.fit(X_train[L['valid']], L['bnd'][L['valid']].astype(int))
        gate = clf.predict_proba(X_test)[:, 1]

        # 回归
        if t == 'PERM':
            fwd = lambda z: np.log10(np.maximum(z, 1e-5))
            inv = lambda z: 10 ** z
        elif t == 'POR':
            fwd = lambda z: np.log(np.maximum(z, 0.0) + 0.01)
            inv = lambda z: np.exp(z) - 0.01
        else:
            fwd = lambda z: np.log(np.maximum(z, 0.0) + 1.0)
            inv = lambda z: np.exp(z) - 1.0

        reg = XGBRegressor(**REG_PARAMS)
        reg.fit(X_train[L['nb']], fwd(L['y'][L['nb']]))
        reg_pred = np.clip(inv(reg.predict(X_test)), *VALID_RANGES[t])

        test_preds[t] = {'gate': gate, 'reg': reg_pred}

    # 门控阈值（E600A默认值）
    thr = {'POR': 0.30, 'PERM': 0.42, 'SW': 0.27}

    # 生成JSON
    print("生成结果...")
    result_data = []
    test_depths = []
    for lid in sorted(test_wells):
        test_depths.extend(test_wells[lid]['depth'].tolist())

    offset = 0
    for lid in sorted(test_wells):
        N = len(test_wells[lid]['depth'])
        preds = []
        for i in range(N):
            idx = offset + i
            p = {'depth': float(test_depths[idx])}
            for t in TARGETS:
                if test_preds[t]['gate'][idx] >= thr[t]:
                    p[t] = BOUNDARIES[t]
                else:
                    p[t] = float(test_preds[t]['reg'][idx])
            preds.append(p)
        result_data.append({'logId': str(lid), 'predictions': preds})
        offset += N

    result = {
        'modelId': '',
        'modelName': 'XGBoost_Gated_Regression',
        'version': '1.0',
        'resultData': result_data
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    total = sum(len(w['predictions']) for w in result_data)
    print(f"完成: {output_path} ({len(result_data)}井, {total}点)")


if __name__ == '__main__':
    main()
