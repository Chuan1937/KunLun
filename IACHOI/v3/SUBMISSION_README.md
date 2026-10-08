# Lag-Scan GBDT 提交说明（IACHOI V3）

## 算法名称
注采连通性滞后天数预测：因果 V2 特征 + 双向滞后画像 + XGBoost 三头模型（Lag-Scan GBDT）

## 方法简介
1. **数据读取**：读取官方 `data/`（train + test 全部 CSV）。测试期原始注采观测（2026-03-01~05-31）为赛方随测试集提供，模型将其用于构造目标日前后 45 天的滞后相关画像（不使用任何标签）。
2. **特征工程**：
   - V2 因果特征 132 列：滚动统计、因果互相关、注汽事件（距上次注汽天数、注入段长、压力趋势）、全场活动度、跨指标聚合、跨指标标签状态、历史标签快照（严格 `≤ origin`）；
   - 双向滞后画像：对 46 个候选滞后 k 计算 `corr(x[t-k], y[t])`，覆盖 past/fwd/sym/wide/prev 五种窗口 × 2 个注入通道 + 峰值/熵/短长能量等摘要；
   - 事件特征（注汽活动、未来注汽间隔、产量峰值位置等）与历史标签特征。
3. **模型**：XGBoost（`hist` + `device=cuda`，无 GPU 时可自动回退 CPU）三个头：
   - 二分类 `P(lag≤3)`；短段 L1 回归；长段 L1 回归；3 个随机种子概率/预测平均。
4. **决策**：在 2025-08-29~11-28 校准窗口选择阈值（0.35）与长段常数（4），对每条样本 `p≥thr` 取短段回归值（四舍五入后截断 0–3），否则取长段常数 4。审计窗口（2025-11-29~2026-02-28）仅报告不调参。

## 运行环境
- Python ≥3.9；依赖见 `requirements.txt`（numpy/pandas/scikit-learn/xgboost/joblib）。
- 实测环境：Python 3.9.21、numpy 1.26.4、pandas 2.0.3、scikit-learn 1.6.1、xgboost 2.0.3。
- GPU 可选；无 GPU 时将 `device` 回退为 `cpu` 亦可运行（较慢）。

## 运行命令
```bash
pip install -r requirements.txt
python predict.py --data_dir /path/to/data --output ./test_optimal_lag_days.csv
```
`--data_dir` 指向与赛方一致的数据目录（包含 `train/` 与 `test/` 子目录）。输出 UTF-8 BOM CSV，行序与官方测试模板完全一致，`OPTIMAL_LAG_Days` 为 0–45 整数。

## 文件说明
- `predict.py`：主推理脚本（入口）。
- `v3/scan.py`：画像/事件特征构建与模型封装。
- `v3/scan_final.py`：推理核心（特征对齐、模型加载、决策应用）。
- `v3/data.py`：时序窗口、缺失掩码、滞后画像（因果与双向）。
- `features.py` / `scoring.py`：V2 因果特征与官方评分函数。
- `models/*.ubj`：XGBoost 权重（3 种子 × 3 头）。
- `model_meta.json`：训练起点、特征列序、归一化参数与决策参数。

## 声明
- 未使用测试隐藏标签；测试期原始观测的使用与赛题提供的数据边界一致；
- 本地严格时间回测（92 天审计窗）官方评分 57.64（分段准确率 0.594，短段 MAE 1.44，长段 MAE 25.17），非平台成绩。
