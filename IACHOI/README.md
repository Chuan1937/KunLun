# Steam Lag Forecast Lab / 稠油注采连通性预测实验（IACHOI）

**目标**：预测井组 × 日期 × 注汽指标 × 采出指标对应的 `OPTIMAL_LAG_DAYS`（0–45 整数），
使用赛方评分：`60×分段准确率 + 0.3×max(0,100−30×MAE_short) + 0.1×max(0,100−2×MAE_long)`。

**本地严格时间回测成绩（2026-10-08，非榜单成绩）**

| 窗口 | 分数 | 分段准确率 | 短段 MAE | 长段 MAE |
|------|------|-----------|----------|----------|
| calibration（2025-08-29~11-28，92 天） | 64.11 | 0.664 | 1.17 | 25.77 |
| **audit（2025-11-29~2026-02-28，92 天）** | **55.25** | 0.528 | 1.25 | 25.76 |
| recent46（2026-01-14~02-28，46 天） | ~57.8 | ~0.60 | ~1.5 | ~24 |

榜首 75.9088（A 榜）；我们未达到该分数，详细分析见 `REPORT.md`。

## 快速开始（服务器）

数据不入库：将官方 `data.zip` 放到 `data/` 下后：

```bash
python tools/install_official_data.py data/data.zip --destination ./data
python run.py check --data-dir ./data
python tools/label_baselines.py --data-dir ./data --origin 2025-11-28
python run.py backtest --data-dir ./data --work-dir ./runs --threads 20 --seeds 42 52 62
python run.py train    --data-dir ./data --work-dir ./runs --threads 20 --seeds 42 52 62
python run.py predict  --data-dir ./data --work-dir ./runs
python run.py pack --work-dir ./runs
```

环境：conda base（Python 3.13 / numpy 2.4 / pandas 2.3 / scikit-learn 1.8 / lightgbm 4.7 / joblib）。
`requirements.txt` 保留了版本范围供复现。

## 输出

- `runs/backtest.csv` — 两个时间窗的真实标签前向回测
- `runs/decision.json` — 仅在 calibration 窗口选择的决策参数（threshold / long_value）
- `runs/models/forecast.joblib` — 训练权重（3 种子集成）
- `runs/submission/result.zip` — 平台提交（仅 `test_optimal_lag_days.csv`，11,020 行）
- `runs/submission/submission_code.zip` — 独立复现代码包：
  `python predict.py --data_dir ./data --output ./out.csv`，与 result.zip 逐字节一致

## 方法要点

1. 全部特征因果：日期 t 只使用 ≤ t 的观测；历史标签特征只使用 ≤ origin 的标签。
2. 特征族：基础滚动统计 + 因果互相关 + 注汽事件/周期 + 全场活动度 +
   跨指标聚合 + 跨指标标签状态 + history 快照 + forecast_day（约 140 列）。
3. 模型：LightGBM 三头（短/长分类 + 短段回归 + 长段回归），3 种子概率平均。
4. 决策：`p_short ≥ thr` 时输出短段回归值（0–3），否则输出常数长值；
   `(thr, long_value)` 只在 calibration 窗口网格选择，audit 窗口只报告。
5. 反向工程验证（H0/H1）：标签不是公开注采数据的简单互相关函数（最高命中 17.3%）。
6. 深度学习（序列 CNN）：三个窗口均显著弱于 GBDT，未采用（见 `experiments/README.md`）。

## 实验

`experiments/` 下为全部实验脚本与结果汇总（`leaderboard_local.csv`、`README.md`）。
缓存目录 `experiments/cache/` 不提交。测试：`python -m pytest tests/ -q`（9 项）。

## 与旧版（`runs_v1/`）的差异

- 新增事件/全场/跨指标特征（`features.py: add_event_signals / add_field_signals / add_cross_label_features`）
- 决策层替换为阈值 + 常数长值（`scoring.py: threshold_decision / select_threshold_decision`）
- `predict.py` 与 `run.py` 共享 `build_all_signals`，保证提交包可复现
- 复现校验：独立解压 submission_code.zip 运行，预测与提交 CSV SHA256 一致
