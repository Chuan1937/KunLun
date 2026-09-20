# 提交 01 — 基线 82.62（XGBoost 门控回归）

- `result.zip` — 线上已验证 82.62 的提交结果（`result.json`，10 井 / 95,948 行）。
- `submission_code.zip` — 独立推理包：读取测试数据 → 特征工程 → 训练 XGBoost 门控+回归 → 输出 `result.json`。

运行：
```bash
python predict.py --data_dir ./data/test --output ./result.json
```
依赖：numpy, pandas, xgboost, scikit-learn。

说明：该基线不可字节级复现（XGBoost hist 多线程非确定性），但线上分数稳定在 82.62。
