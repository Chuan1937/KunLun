# 在服务器运行（尚在 PR 分支，未合并到 main）

## 1. 取得代码

```bash
git clone --branch feat/steam-lag-forecast-lab https://github.com/Chuan1937/KunLun.git
cd KunLun/competitions/steam_lag_80
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果已经克隆过 `KunLun`：

```bash
git fetch origin
git switch feat/steam-lag-forecast-lab
git pull --ff-only origin feat/steam-lag-forecast-lab
cd competitions/steam_lag_80
```

## 2. 取得 **官方 data.zip**

从本次 ChatGPT 对话/资料库中下载用户上传的 `data.zip`，
复制到服务器，例如 `~/data.zip`。它不是 GitHub 仓库的一部分，
仓库中只保存 SHA256、官方数据统计和导入脚本；
不要把没有明确授权的赛事原始数据推送到远程仓库。

```bash
python tools/install_official_data.py ~/data.zip --destination ./data
python run.py check --data-dir ./data
python tools/label_baselines.py --data-dir ./data --origin 2025-11-28
```

应显示训练标签 37,625 行、测试目标 11,020 行。
历史末值基线应约为 35.23 分。若数据不一致则不要训练。

## 3. 按赛制前向回测和训练

```bash
python run.py backtest --data-dir ./data --work-dir ./runs --threads 16
cat runs/backtest.csv
python run.py train --data-dir ./data --work-dir ./runs --threads 16
python run.py predict --data-dir ./data --work-dir ./runs
python run.py pack --work-dir ./runs
```

生成：

- `runs/submission/result.zip` — 平台预测结果
- `runs/submission/submission_code.zip` — 可复现代码与模型
- `runs/backtest.csv` — 真实标签的前向时间回测
- `runs/models/forecast.joblib` — 训练权重

## 4. 冲刺 80 分的迭代准则

先确认最新 `audit` 窗口分数、分段准确率及短/长段 MAE，
再进行 LightGBM/CatBoost 集成、物理相关特征、样本权重等消融。
禁止依赖 A 榜反复盲调；对模型做留后窗口复验。
现在仓库提供的是可运行的实验代码，**尚无真实数据上的新模型评分**，
不能据此保证 80 分。

完整说明见 `README.md` 和 `data/OFFICIAL_DATA_GUIDE.md`。
