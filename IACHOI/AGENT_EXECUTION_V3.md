# IACHOI V3：服务器 Agent 完整执行任务书

> **执行状态**：此文件是待执行任务，不代表已完成模型训练或达到目标分数。  
> **唯一工程目录**：`KunLun/IACHOI`；**唯一目标 PR**：[PR #5](https://github.com/Chuan1937/KunLun/pull/5)；**开发分支**：`feat/iachoi-v3-bidirectional-lag`（基于 `main`）。  
> **当前可信基准**：V2 本地严格时间回测 calibration=64.11，audit=55.25，recent46≈57.8；A 榜已知最高 75.9088。**80 分只是目标，所有本地成绩都不能称为平台成绩。**

## 0. Agent 总授权和执行准则

你是具备 PyTorch、时序基础模型、多变量响应建模、油藏工程、时间回测、科研实验复现、GitHub 操作能力的资深算法工程师。**必须真正改代码、运行真实数据实验、保存结果，不得只解释思路或输出计划。**

- 允许：在当前开发分支增改代码、安装依赖、使用 GPU/CPU、下载**经许可证与安全审查批准**的官方预训练权重、修复 CI、持续提交小而明确的 commit、更新 PR #5、保存服务器本地模型权重和结果。
- 不允许：直接修改/合并 `main`；新建重复 PR；删除/覆盖原 V2 成果；擅自向赛事平台提交；使用隐含/隐藏测试标签；为了模拟时间验证泄漏未来标签；把官方原始数据或大型权重新提交到 GitHub；把 A 榜反馈当作无偏训练标签。
- **数据源**：服务器已有的赛方 `data.zip` 或解压后的 `IACHOI/data/{train,test}`。若缺失，明确报告，不得使用合成数据代替真实评估。GitHub 里若已经存在原始 ZIP，先核对赛方转发/再分发许可，不再新增副本。
- 不要为了普通失败中止：自动诊断、修复、增加回归测试、再运行。遇到赛事合法性、额外授权、显著成本或关键环境缺失时记录阻碍，并继续进行不依赖该阻碍的实验。
- **最优模型的标准是跨多个未参与选参的时间窗口的稳定实际官方评分**，不是训练精度、随机拆分 AUC、GPU 参数量或排行榜推测。

## 1. 初始化（必须执行并记入日志）

在已有 KunLun 仓库运行：

```bash
git fetch origin
git switch feat/iachoi-v3-bidirectional-lag || git switch --track origin/feat/iachoi-v3-bidirectional-lag
git pull --ff-only origin feat/iachoi-v3-bidirectional-lag
cd IACHOI
python -m pip install -r requirements-v3.txt
python -m pytest v3/tests -q
python run.py check --data-dir ./data
```

若 `data/train` 和 `data/test` 尚不存在且具有合法可用的官方 `data.zip`：

```bash
python tools/install_official_data.py /path/to/official/data.zip --destination ./data
```

检查实际 SHA256、训练标签 37,625 行、测试模板 11,020 行、训练日期 2025-03-20～2026-02-28、测试日期 2026-03-01～05-31；不满足时报告数据偏差并暂停真实评分。先阅读：

```text
IACHOI/README.md
IACHOI/REPORT.md
IACHOI/TASK_REQUIREMENTS_V3.md
IACHOI/v3/README.md
IACHOI/experiments/README.md
IACHOI/v3/data.py
IACHOI/v3/model.py
IACHOI/v3/train.py
IACHOI/v3/lookahead.py
IACHOI/v3/decoder.py
IACHOI/v3/foundation_probe.py
```

记录 `git rev-parse HEAD`、Python/PyTorch/CUDA 版本、GPU 型号/显存、CPU 核心数、剩余磁盘和可用内存。建立 `IACHOI/runs_v3_agent/`（本地不入 Git）保存日志、checkpoint、消融结果。

## 2. P0：检查时序边界、赛规与训练脚本的正确性（最高优先级）

首先**核实赛规**是否允许预测某日滞后标签时使用已经提供的该日期之后的**原始注采生产观测**。赛方没有明确允许时，默认关闭 `--bidirectional`；只把双向实验作为有条件、不可提交的诊断。任何时间点的**未来真实滞后标签**永远不可使用。

必须检查并修复：

1. `origin`、`target_date`、`origin + horizon` 的观测边界；训练/验证阶段适用相同规则。
2. 训练“伪预测起点”场景中，历史标签作为输入仅限 `<= scene.origin`，目标标签位于 `(scene.origin, scene.origin+H]`，验证标签不能进入训练特征/归一化/模型选择。
3. 训练场景与正式测试都应使用相同的缺失掩码语义（缺失≠真实零值），单井多井组观测不要重复计算。
4. 针对 `IACHOI/v3/data.py` 的量纲、流量 log1p、标准化、拼接通道、46 个 lag correlation、patch 位置偏置开展数值单测。
5. **运行完整的训练→保存→预测→打包→独立解压复现测试**。CI 里合成数据测试只是冒烟检查，不能当作真实数据成绩。
6. 检查 `v3/train.py` 是否复用预测起点之前的原始数据、训练折统计量，排查所有归一化和采样时的边界错误。
7. 逐条扰动 `origin+H` 之后的观测、`origin` 之后的标签，确认指定模式的输入与输出不受影响。
8. 核对官方评分类别定义、分段准确率计算、短长段 MAE 的分母和裁剪值；对全 0、全 3、全 4、全 45 的极端样本增加测试。
9. 记录 V2 的 `audit=55.25` 只是**此前报告结果**；如果重跑复现有偏差，报告造成差异的版本、种子和数据源。
10. 特别核查历史标签是 2025 年前期稀疏月度、后期逐日密集；验证窗口含有明显时间漂移，不能随机行切分。

**通过标准**：全部安全和功能测试通过；没有静默兜底；预测文件精确匹配官方测试模板格式和行序。

## 3. P1：先使用真实数据完成有控制变量的基准消融

以下命令必须在 `IACHOI/` 目录运行；耗时实验用 `tee` 记录日志。

```bash
python -m v3.lookahead --data-dir ./data \
  --work-dir ./runs_v3_agent/lookahead_causal \
  2>&1 | tee ./runs_v3_agent/lookahead_causal.log

python -m v3.train backtest --data-dir ./data \
  --work-dir ./runs_v3_agent/transformer_causal \
  --epochs 12 --batch-size 256 \
  2>&1 | tee ./runs_v3_agent/transformer_causal.log
```

赛规确认允许完整测试期原始观测时，再运行：

```bash
python -m v3.lookahead --data-dir ./data \
  --work-dir ./runs_v3_agent/lookahead_bi --bidirectional \
  2>&1 | tee ./runs_v3_agent/lookahead_bi.log

python -m v3.train backtest --data-dir ./data \
  --work-dir ./runs_v3_agent/transformer_bi \
  --bidirectional --epochs 12 --batch-size 256 \
  2>&1 | tee ./runs_v3_agent/transformer_bi.log
```

如果尚无 `runs_v3_agent`，预先 `mkdir -p runs_v3_agent`。

对比**同一个训练/验证切分**上的 V2-LightGBM、加可见后续观测的 LightGBM、因果双流 Transformer、双向双流 Transformer，保持样本键、预测日历、特征合法边界、决策选择协议一致。

输出：`exact official score`、segment accuracy、short MAE、long MAE、46 类 logloss、分段 AUROC、Brier/ECE、按井组/指标/预测时间跨度的误差。特别核查真实短段错判成长段的失分。

**不要因 12 epoch 的一个结果就宣布深度学习无效**：检查 loss 曲线、训练和验证收敛、校准、内存，给出合理的早停、学习率、随机种子、多尺度窗口消融。

## 4. P2：深度学习建模（必须落实代码和实验）

优先级从高到低：

### E4：升级注采双流时序 Transformer

在现有 `v3/model.py` 基础上实现可配置的多尺度 Patch（7/14/30 天）、明确的 query-target 时间位置、相对时间/滞后位置编码、缺失值 mask-aware cross-attention、注汽脉冲事件编码、5 个生产指标的任务专属 query/head。

输出每行 `P(lag=k), k=0..45`，支持额外 0–3 vs 4–45 辅助分类、序数损失、保序标签平滑（只对训练目标）。不要只依赖全局 mean/max pool，把显式的注采滞后 46 位特征作为可学习结构。保证参数量小模型起步，先明确增益再放大。

### E5：PatchTST / iTransformer

独立实现同样的数据可用性约束及时间验证，控制参数量、训练样本量、正则强度与训练时长，评估单独模型和后验融合。不能用下一步预测的 MSE 替代比赛 lag score。

### E6：MOMENT

以官方兼容实现及许可证为准，先完成冻结 embedding + 46 类线性探针/GBDT，检查输入长度、掩码及通道转换；如改善多窗口 score 再考虑部分微调。

### E7：Time-MoE

优先检查 `Maple728/TimeMoE-50M` 的官方实现及 `trust_remote_code` 的源码安全性。在单独 Python 环境尝试冻结表征或单变量注/采预测残差，再训练下游分类器。Time-MoE **不是直接输出滞后天数的模型**，严禁把时间序列预测结果直接当目标标签。仅当跨窗有效才考虑 LoRA 或更大 checkpoint。

### E8：Chronos 家族

核对具体可用版本，优先通过协变量/多变量预测的残差与表示提取特征，不以它自身的未来曲线预测准确率冒充比赛滞后预测分数。

### E9：自监督时序表示

尝试受测量掩码约束的 Masked Time-Series Modeling、注采跨变量对比、时间顺序恢复、事件—响应对齐。只用赛规允许的无标签原始数据做表示预训练，严禁用未来验证标签。

**阶段停止规则**：若冻结表示和小型模型在至少两个不同的时间验证窗口没有稳定提升，不要继续投入大型 Time-MoE、超长 GPU 时长或多种子盲目集成。准确记录未运行、加载不兼容和负结果，不得把“写了探针”当作“完成模型实证”。

## 5. P3：油藏物理结构与时序状态

- **井—井组异构图**：从 `well_group_info.csv` 建立 injector/producer↔well-group 二部图，保留共用井的拓扑，防止跨井组双重聚合；基于时序单井 Embedding 做 GAT/Graph Transformer 并对照纯井组聚合；单独报告未知井组 G112。
- **时间状态转移**：基于模型输出的 `P(y_t=k)` 建 HMM、HSMM、CRF 或变点模型，捕捉注汽脉冲、关井和压力突变造成的状态跃迁。转移概率训练只使用 `<= origin` 的已知标签；对预测跨度的信心衰减做时间条件化。
- **多尺度流场/事件响应**：对 7～14、30～45、90～180 天的时间窗口做可消融对比，明确指标间共享参数和指标专属参数。
- 任何新增方法必须有独立开关/随机种子/回测对照，不能一次性堆叠使增益无法归因。

## 6. P4：训练目标、概率校准与官方分数

- 对所有 46 类输出计算真正的概率分布和校准误差。
- 比较 0 / 1～3 / 4～45 分层策略，类不均衡损失、序数回归、短段加权、多任务 BCE+CE。
- 通过完整概率后验遍历 `a∈{0,...,45}` 计算近似预期比赛效用，而不是硬编码 long=4 或 long=6。
- **最终官方分数是窗口级非线性函数，有 MAE clip**；候选动作效用只是一种近似。必须在过去的 calibration 窗口比较全局精确分数，再在未参与选择的时间窗口评价。
- 做多窗口类别基率校准、预测跨度校准，但不能用 audit 或测试标签直接调参。
- 一旦 audit 窗口已经被反复用于选择架构，必须说明其受模型选择污染；为下一轮保留额外时间窗口或采用嵌套滚动回测，避免重复报告“完全独立审计”。

## 7. P5：统一实验管理与验收

在服务器本地保存全部运行记录，包括失败试验：

```text
IACHOI/runs_v3_agent/
  experiment_registry.csv
  environment.json
  data_audit.json
  models/
  checkpoints/
  logs/
  reports/
  submission/
```

至少记录：实验 ID、Git commit、原始输入 SHA、赛规信息可用性、数据切分与标签起点、各折日期、模型 ID 和预训练权重 revision、随机种子、配置、耗时、GPU 显存、官方得分、segment accuracy、short/long MAE、ECE、AUC、结论和复现命令。

建议分组：
- A：P0/P1 CPU，尽快确认**后续可见原始观测是否有用**。
- B：单 GPU 小型 Transformer、PatchTST、iTransformer。
- C：冻结 Time-MoE、MOMENT、Chronos 特征及接入。
- D：只对已确认有收益的模型进行图融合、状态转移、微调和集成。

对于每个模型至少报告多个时间窗，包括 46 天及 92 天；当某时间段训练期缺少密集标签时明确说明数据条件差异。**使用未来无标签 raw 观测的可合法性及缺失率**是单独的评估维度。

## 8. P6：训练最佳模型并验收独立提交包

在至少两个时间窗口稳定优于 V2 之后，使用指定策略训练最终模型并导出：

```text
result.zip
submission_code.zip
```

严格验证：

1. 预测文件精确 11,020 行，样本顺序与官方 `test_optimal_lag_days.csv` 完全一致。
2. 每行 OPTIMAL_LAG_DAYS 为有限整数 0～45，无 NaN/重复键/意外额外列。
3. 代码包提供可独立运行的 `predict.py`、权重及依赖；绝不依赖服务器的绝对路径和未打包的临时文件。
4. 在新隔离目录从 `submission_code.zip` 解压，使用同样合法输入重新生成结果 CSV，逐字节 SHA256 相同。
5. 若新模型不能在可比较评估上稳健超过 V2，**保留 V2 作为推荐提交候选**，不可只因模型更复杂而替换。
6. **不要实际向官方平台提交**。用户将自行决定提交和处理 A/B 榜次数限制。

## 9. P7：提交到现有 PR #5 的代码和报告

- 仅在 `feat/iachoi-v3-bidirectional-lag` 上持续提交，不要另起 PR；保持 PR #5 的 base=`main`。
- 每个阶段有真正可运行代码、单元测试、指标，GitHub Actions 通过后更新 PR 描述/评论。
- 不推送赛事原始 CSV、压缩包、大型模型 checkpoint、缓存或含保密数值的无授权数据。
- 更新 `IACHOI/v3/README.md`、`IACHOI/TASK_REQUIREMENTS_V3.md`，并生成 `IACHOI/V3_REPORT.md`（可入 Git 的汇总，不含原始私有数据）。
- 报告必须区分：未运行 / 运行失败 / 本地得分 / 官方 A 榜 / 官方 B 榜，且不能臆测他人获得高分的内部方式。

### 最终向用户回复的验收报告必须包含

1. 最终 PR URL、具体 commit、测试/CI 状态。
2. 官方数据校验和算力/环境信息。
3. V2 和每项 V3 实验的所有时间窗口分数（包含负结果）。
4. 因果模式与双向模式的差异及赛规合法性结论。
5. Dual-Stream、PatchTST、iTransformer、MOMENT、Time-MoE、Chronos 各自“已运行/未运行及原因”。
6. 图神经网络、状态转移和得分解码的消融。
7. 最佳模型得分、分段准确率、短段 MAE、长段 MAE，46 类校准情况。
8. 模型是否真实突破本地 V2（55.25）；是否有**可比较证据**达到 75.9088 / 80。
9. 两个 ZIP 的服务器绝对路径和独立复现 SHA256 证明。
10. 对无法达成的事项明确阻碍、成本与下一轮值得做的实验。

**最终执行命令**：先 P0 → P1，基线可信且合法后再 P2 → P3 → P4 → P5 → P6 → P7；每个阶段真实写代码、跑实验、更新 PR，直到资源限制、合规阻碍或验证收益不足。切勿仅完成清单勾选就声称任务成功。
