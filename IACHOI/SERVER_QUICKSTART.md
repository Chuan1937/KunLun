# 在服务器运行（IACHOI / 稠油注采连通性）

## 1. 取得代码

```bash
git clone https://github.com/Chuan1937/KunLun.git
cd KunLun/IACHOI
```

（或使用 PR 分支 `feat/iachop-steam-lag-v2`。）

## 2. 环境

服务器 conda base 已包含全部依赖（Python 3.13 / numpy 2.4 / pandas 2.3 /
scikit-learn 1.8 / lightgbm 4.7 / joblib / pytest）。
如需新环境：`python -m venv .venv && pip install -r requirements.txt`。

## 3. 官方数据

`data.zip` 不入库。放到 `data/` 下后导入：

```bash
python tools/install_official_data.py data/data.zip --destination ./data
python run.py check --data-dir ./data
```

应显示训练标签 37,625 行、测试目标 11,020 行。官方 zip 的 SHA256 为
`b996a1062379a16021139aea35128e1db92285ed7abde9dd420e2545a5a5eef8`；
若不同，确认来源后再加 `--allow-other-hash`。

## 4. 完整流程

```bash
python tools/label_baselines.py --data-dir ./data --origin 2025-11-28
python run.py backtest --data-dir ./data --work-dir ./runs --threads 20 --seeds 42 52 62
python run.py train    --data-dir ./data --work-dir ./runs --threads 20 --seeds 42 52 62
python run.py predict  --data-dir ./data --work-dir ./runs
python run.py pack --work-dir ./runs
```

结果解释：
- 以 `runs/backtest.csv` 的 **audit 窗口**（2025-11-29~2026-02-28）为准则；
  calibration 窗口只用于选择决策参数，分数天然偏乐观。
- `runs/submission/result.zip` 与 `runs/submission/submission_code.zip`
  必须成套提交；代码包内 `python predict.py --data_dir ./data --output ./out.csv`
  可独立复现（种子固定、结果确定）。

## 5. 复现校验（提交前必做）

```bash
mkdir /tmp/repro && cd /tmp/repro && unzip -q .../submission_code.zip
python predict.py --data_dir /path/to/KunLun/IACHOI/data --output ./out.csv
# 与 result.zip 中 test_optimal_lag_days.csv 对比：行数 11,020、SHA256 一致
```

## 6. 迭代准则

先在 `experiments/` 目录做实验，用三个时间窗（cal / audit / recent46）评估，
只保留跨窗口稳定的方案；更新 `features.py` 后必须重跑 `tests/` 并重新执行
第 4 节全流程 + 第 5 节复现校验。禁止用 A 榜反馈或测试标签调参。

完整分析见 `README.md`、`REPORT.md`、`experiments/README.md`。
