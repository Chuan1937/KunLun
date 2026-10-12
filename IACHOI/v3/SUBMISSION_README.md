# IACHOI 提交说明（自动生成自 model_meta.json）

> 本文件由 `v3.gen_docs` 依据 `model_meta.json` 与验证记录自动生成，请勿手工修改；任何数字冲突以 `model_meta.json` 为准。

## 算法名称
注采连通性滞后天数预测：因果滞后画像（不使用目标日之后的原始观测） + XGBoost 三头模型（Lag-Scan GBDT）

## 元数据（权威值）
- 训练起点 origin：`2026-02-28`，预测跨度 H=92 天
- 特征模式：V2 因果特征 + 滞后画像/事件/历史标签特征，共 316 列
- 原始观测模式：因果滞后画像（不使用目标日之后的原始观测）
- 随机种子：[42, 52, 62]；树数 400；深度 5
- 自训练：α=0.3，轮次=2（仅使用测试期原始特征与当前集成伪标签，无测试标签）
- 状态转移融合：无
- 决策规则：threshold=0.3，长段取值=4（常数）

## 方法简介
1. 读取官方 `data/`（train + test 全部 CSV）；隐藏标签一律不使用；测试期原始观测的使用范围由上面的“原始观测模式”决定。
2. XGBoost（`hist`，GPU 可用时 `device=cuda`，不可用时自动回退 CPU）三个头：二分类 P(lag≤3)；短段 L1 回归；长段 L1 回归；多种子平均。
3. 决策：概率高于阈值取短段回归值（0–3），否则取长段常数；阈值与长段取值仅在内层时间窗选择。

## 运行环境
- Python ≥3.9；依赖见 `requirements.txt`（numpy/pandas/scikit-learn/xgboost/joblib）。
- GPU 可选；无 GPU 时自动回退 CPU。

## 运行命令
```bash
pip install -r requirements.txt
python predict.py --data_dir /path/to/data --output ./test_optimal_lag_days.csv
```
输出 UTF-8 BOM CSV，行序与官方测试模板一致，`OPTIMAL_LAG_DAYS` 为 0–45 整数。

## 本地独立回测声明
- 所有本地分数均为严格时间回测（嵌套滚动，外层窗口互不重叠），不是比赛平台成绩。
- 独立解压复现：`pass=True`，`byte_identical=True`，SHA256=c35ec347d0d637f611509bcb0b9c64c1ce37a637439fecaeff9f4b1c012777c2
- 窗口 F1（2025-05-28 之后 92 天）：score=52.67，acc=0.6162，短段 MAE=2.14，长段 MAE=25.14（配置 a0_r0，选择范围 unselected_default_decision）
- 窗口 F2（2025-08-28 之后 92 天）：score=64.69，acc=0.6684，短段 MAE=1.14，长段 MAE=25.86（配置 a0_r0，选择范围 inner:F1）
- 窗口 F3（2025-11-28 之后 92 天）：score=58.72，acc=0.5841，短段 MAE=1.25，长段 MAE=25.28（配置 a0.3_r2_p0.4，选择范围 inner:F1,F2）

## 声明
- 未使用测试隐藏标签；所有超参数仅在内层历史窗口选择。
