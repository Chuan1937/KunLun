# XGBoost门控回归 — 测井曲线储层参数预测

## 算法名称
基于XGBoost门控回归的测井曲线储层参数预测

## 方法简介

采用XGBoost门控分类器+条件回归器框架：

- **特征工程**：267维测井曲线工程特征（滚动统计、物理特征等），由`src/features.py`生成
- **门控分类器**：XGBoost二分类，识别边界值(POR=0.1, PERM=0.01, SW=99.9)
- **回归器**：仅在非边界样本上训练，POR/SW使用对数空间，PERM使用log10空间
- **阈值优化**：POR=0.30, PERM=0.42, SW=0.27

## 运行环境

- Python 3.10+
- 依赖：numpy, pandas, xgboost

```bash
pip install -r requirements.txt
```

## 运行命令

```bash
python predict.py --data_dir ./data/test --output ./result.json
```

参数：
- `--data_dir`：测试数据目录（含10口井txt文件）
- `--train_dir`：训练数据目录（默认：`../train`）
- `--output`：输出路径（默认：`result.json`）
- `--seed`：随机种子（默认：2026）

## 文件说明

| 文件 | 说明 |
|------|------|
| `predict.py` | 主脚本：加载数据→特征工程→训练→推理→输出 |
| `src/` | 预处理和特征工程模块 |
| `requirements.txt` | 依赖列表 |
| `README.md` | 本文档 |
