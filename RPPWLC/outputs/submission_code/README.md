# PERM Mixture of Experts — 测井曲线储层参数预测

## 算法名称
基于PERM混合专家模型的测井曲线储层参数预测

## 方法简介

本方案采用XGBoost门控回归框架，针对三个储层参数（孔隙度POR、渗透率PERM、含水饱和度SW）分别设计专用模型：

### 特征工程（284维）
- 基础曲线：GR, PE, SP, CAL, AC, DEN, CNL, RXO, RT, DEVI, BIT
- 滚动统计：5/11/21/51/101点窗口的均值、标准差、最小值、最大值、中位数
- 一阶/二阶导数
- 物理特征：密度孔隙度（多种骨架密度）、声波孔隙度、中子孔隙度、Archie方程特征、Kozeny-Carman特征
- 井内归一化

### 门控分类器
- XGBoost二分类器，识别边界值（POR=0.1, PERM=0.01, SW=99.9）
- 约68%的样本为边界值，门控分类器F1≈0.92

### 回归模型
- **PERM：混合专家模型（MoE）** — 按渗透率范围（<1, 1-31.6, >31.6）训练3个专用XGBoost模型，使用regime-weighted加权融合。相比单模型提升+0.059 nb_acc
- **POR：XGBoost直接回归** — 不使用对数变换，直接预测原始值
- **SW：XGBoost对数空间回归** — 在log(y+1)空间训练

### 门控阈值优化
- POR: 0.24, PERM: 0.41, SW: 0.15

## 运行环境

- Python 3.10+
- 依赖包见 `requirements.txt`

安装依赖：
```bash
pip install -r requirements.txt
```

## 运行命令

```bash
python predict.py --data_dir ./data/test --output ./result.json
```

参数说明：
- `--data_dir`：测试数据目录，包含10口测试井的txt文件
- `--train_dir`：训练数据目录（默认：测试目录同级的`train`目录）
- `--output`：预测结果保存路径（默认：`result.json`）
- `--seed`：随机种子（默认：2026）

## 文件说明

| 文件 | 说明 |
|------|------|
| `predict.py` | 主预测脚本：特征提取、模型训练、推理预测 |
| `requirements.txt` | Python依赖包列表 |
| `README.md` | 本文档 |

## 复现说明

1. 确保训练数据在 `--data_dir` 的同级 `train/` 目录下
2. 运行命令即可完成：数据加载 → 特征工程 → 模型训练 → 推理预测 → 结果输出
3. 随机种子固定为2026，确保结果可复现
4. 预计运行时间：约5-10分钟（取决于硬件配置）
