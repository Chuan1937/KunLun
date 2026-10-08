# Steam Lag Forecast Lab / 稠油注采连通性预测实验

**目标**：基于赛事提供的井组信息、注汽/采出日数据以及训练标签，预测
`WELL_GROUP_NAME × PROD_DATE × INJ_INDICATOR × PROD_INDICATOR` 对应的
`OPTIMAL_LAG_DAYS`（0—45 天），使用官方 A/B 榜相同的数学评分规则。

**状态：服务器训练脚手架；尚未用官方训练 CSV 运行，未验证达到 80 分。**
历史 `wy.zip` 文档中的平台成绩约 47.93 / 57.49，截图第一名 75.9088，
均不是这个新实验的成绩。禁止把合成数据实验误认为平台成绩。

## 快速开始（在你的服务器运行）

```bash
git clone https://github.com/Chuan1937/KunLun.git
cd KunLun/competitions/steam_lag_80
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 将平台下发的完整 CSV 分别放进 ./data/train 和 ./data/test
python run.py check --data-dir ./data
python run.py backtest --data-dir ./data --work-dir ./runs --threads 16
python run.py train --data-dir ./data --work-dir ./runs --threads 16
python run.py predict --data-dir ./data --work-dir ./runs
python run.py pack --work-dir ./runs
```

**输出**：`runs/backtest.csv`、`runs/decision.json`、
`runs/models/forecast.joblib`、`runs/submission/result.zip`、
`runs/submission/submission_code.zip`。
赛事要求分别提交预测压缩包与可独立运行代码压缩包。

调参前先检查 `runs/backtest.csv` 中 **audit**（非 calibration）
窗口的 `score`、`segment_accuracy`、`short_mae`、`long_mae`。
只有实际优于旧基线并验证无泄漏才值得上榜提交；
后处理参数只在较早的 calibration 窗口选择，audit 窗口仅报告。
所有模型还应以比赛最终 B 榜结果为准。

## 需要的真实赛事数据（不会自动下载）

```text
data/
  train/
    well_group_info.csv
    well_inj_data.csv
    well_prod_data.csv
    optimal_lag_days.csv
  test/
    well_group_info.csv             # 可选
    well_inj_data.csv
    well_prod_data.csv
    test_optimal_lag_days.csv       # 原始空标签模板
```

请使用赛方官方原始数据；**本仓库当前没有上述真实原始 CSV**。
已上传对话的 `wy.zip` 只包含旧代码、权重、预测结果，
不包含可重新训练的赛事原始日数据。
实际 CSV 不上传 GitHub，以遵守赛事数据许可与保密要求
（已被本目录 `.gitignore` 排除）。
`data/example_schema/` 下的样本是**人工合成演示**，仅供测试格式和运行流程，
**绝对不得用于比赛训练或提交**。

### 与旧版 `wy` 的关键区别

- **真正的前向时间回测**：校准起点为标签末日往前 184 天，
  审计起点为标签末日往前 92 天；训练样本只来自对应起点之前的标签。
- **因果时序特征**：用 `inj.shift(lag).rolling(...).corr(prod)`，
  不使用未来生产日期的观测计算当前样本的相关性。
- **历史标签隔离**：预测起点之后标签严格不可作为模型输入；
  多起点拟合模拟真实 92 天无标签预测。
- **两个回归头 + 分类头**：分别拟合短滞后/长滞后条件数值与短段概率。
- **评分定向决策**：在可解释的候选整数中优化期望效用，
  并在不同时间窗考核跨期迁移表现。
- **严格失败**：若模型缺失、源数据错列、目标行序异常，
  直接报错；禁止静默降级成常数预测。

### 在服务器探索更大模型

```bash
python run.py backtest --data-dir ./data --work-dir ./runs --trees 800 --seeds 42 52 62 --threads 24
python run.py train    --data-dir ./data --work-dir ./runs --trees 800 --seeds 42 52 62 --threads 24
```

请记录每次 `backtest.csv` 并保留对应参数及随机种子，
避免反复对同一验证窗口搜索导致过拟合。
每次新配置最好使用不同的 `--work-dir`。

### 评分

`60 × 分段准确率 + 0.3 × max(0, 100−30×MAE_short)
+ 0.1 × max(0, 100−2×MAE_long)`。
短段 = 真实滞后 0—3，长段 = 4—45；MAE 用真值分段计算。
`scoring.py` 是唯一评分源，包含处理分段不存在的情况。

### 其他

- 这不是声称可保证 80 分的模型；必须依赖官方训练集、时间回测、
  赛题提交系统进行验证。
- 不使用 A 榜逐行试探或隐藏标签恢复；模型只使用赛事许可的输入数据。
- 测试预测 CSV 保留原测试模板行序、列序和样本键；输出整数 0—45，
  `result.zip` 内只含 `test_optimal_lag_days.csv`。
- 提交代码包包含权重、依赖及可运行的 `predict.py`，
  命令：`python predict.py --data_dir ./data --output ./out.csv`。
- 快速合成验收：`python tools/make_demo_data.py --dest ./demo_data`，
  `python run.py check --data-dir ./demo_data`。
