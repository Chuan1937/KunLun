# R10 P0 标签生成机制指纹审计

- 协议：识别 2025-07..09 / 标定 2026-01-01..13 / 评估 2026-01-14..02-28（一次性）；隐藏测试标签从未读取
- 运行耗时：291.4s（纯 CPU）

## 值分布指纹（密集期）

- 死区 4..8 总质量：43；mass6=347 mass44=169 mass45=448
- 同值重复率 0.748，|Δ|≥3 比例 0.2197984436790407
- 停留：mean 11.71 / median 6.0 / max 53 天

## 零假说对比（密集期）

- 同值重复率 obs 0.7529 / cyclic p=0.005 / semi-Markov p=1.0
- |Δ|≥3 obs 0.1213 / cyclic p=1.0
- 短段切换数 obs 509 / cyclic p=1.0

## 日历对齐

- 月初 p=0.005 / 月末 p=0.005 / 1-5日 p=0.035

## 事件对齐（切换 vs 注汽）

- 切换日 ±5d 注汽活动 {'transitions': 1.0, 'all_label_days': 1.0} vs 全标签日 1.0，p=1.0
- 切换日 ±3d |Δlog注汽| {'transitions': 0.1618, 'all_label_days': 0.0971}，p=0.005

## 估计器网格（36 配置，识别窗 top5）

识别/标定/评估（exact/±1/short/score）：

- `inj_cum90|WATER_CUT|ewma7|W90`: ident 0.0784/0.1174/0.5087 | cal 0.0709/0.0933/0.5933 | eval 0.0441/0.0715/0.4893/34.5869
- `inj_cum90|MAX_TUBING_PRES|ewma7|W60`: ident 0.0721/0.1359/0.5118 | cal 0.0187/0.0858/0.5336 | eval 0.0632/0.0852/0.4353/32.2955
- `inj_cum90|WATER_CUT|level|W90`: ident 0.07/0.1044/0.51 | cal 0.0453/0.0528/0.5698 | eval 0.0575/0.0874/0.4882/35.1141
- `inj_level|WATER_CUT|level|W90`: ident 0.0694/0.1568/0.5685 | cal 0.0377/0.2075/0.6981 | eval 0.049/0.1198/0.6607/46.0344
- `inj_cum90|MAX_TUBING_PRES|level|W60`: ident 0.0692/0.1389/0.5196 | cal 0.0112/0.0485/0.5299 | eval 0.0586/0.0753/0.4163/31.1516
- persistence 基线: ident 0.154 | cal 0.341 | eval 0.2381

- 最优配置 cyclic-shift 零假说：{'config': 'inj_cum90|WATER_CUT|ewma7|W90', 'null_exact_mean': 0.0632, 'null_exact_p95': 0.0823, 'draws': 49}

## 居中/前视窗估计器（24 配置，识别窗 top5）

识别/标定/评估（exact/±1/short/score）：

- `C|inj_level|WATER_CUT|level|B60|F30`: ident 0.0712/0.1615/0.5954 | cal 0.0695/0.1776/0.6795 | eval 0.0396/0.0948/0.6465/45.1802
- `C|inj_level|WATER_CUT|level|B60|F45`: ident 0.0685/0.1581/0.5873 | cal 0.0695/0.2046/0.6988 | eval 0.035/0.0971/0.648/45.2746
- `C|inj_level|OIL_PROD_DAILY|level|B60|F30`: ident 0.0674/0.158/0.6108 | cal 0.0112/0.0933/0.6007 | eval 0.0458/0.115/0.5432/39.5708
- `C|inj_level|OIL_PROD_DAILY|level|B60|F45`: ident 0.065/0.1454/0.6119 | cal 0.0224/0.1119/0.5746 | eval 0.0451/0.1134/0.5379/39.1882
- `C|inj_level|OIL_PROD_DAILY|level|B60|F15`: ident 0.0603/0.1624/0.6091 | cal 0.0075/0.0597/0.5896 | eval 0.0541/0.1345/0.5492/40.1384

## 切换 vs 注汽压力/活动（条件 AUC）

- 行数 7840，切换率 0.2557，best=inj_active_t shuffle_p=1.0
  - pres_t: pooled 0.5013 / within-group 0.5183 (n_groups 31)
  - pres_t1: pooled 0.4996 / within-group 0.5066 (n_groups 31)
  - pres_mean3: pooled 0.5003 / within-group 0.5107 (n_groups 31)
  - d_pres_1: pooled 0.5224 / within-group 0.5207 (n_groups 31)
  - inj_active_t: pooled 0.5 / within-group 0.5 (n_groups 31)
  - inj_active_t1: pooled 0.5 / within-group 0.5 (n_groups 31)
  - d_inj_1: pooled 0.4975 / within-group 0.4981 (n_groups 31)
  - d_inj_7: pooled 0.5012 / within-group 0.5064 (n_groups 31)

## Jul-Sep 标签块起始对齐

- 块起始: {'activity': {'mean': 0.8865, 'n': 2480}, 'dlogvol7': {'mean': 0.0703, 'n': 2480}, 'n': 2480}
- 块内: {'activity': {'mean': 0.9316, 'n': 20560}, 'dlogvol7': {'mean': 0.0821, 'n': 20560}, 'n': 20560}

## well 级估计器

- well_inj_level: ident 0.0336 | cal 0.0232 | eval 0.0408
- well_inj_delta7: ident 0.0233 | cal 0.0385 | eval 0.0298

## 标签创新量 vs raw（条件 AUC + 置换检验）

- jul_sep/big_innovation: best=pres_level auc=0.469 p=0.02
- jul_sep/sign_of_eps: best=pres_level auc=0.5216 p=0.38
- jul_sep/switch: best=pres_level auc=0.013 p=0.01
- jan_prefix/big_innovation: best=OIL_PROD_DAILY_band7 auc=0.6208 p=0.01
- jan_prefix/sign_of_eps: best=WATER_CUT_ewma7_d1 auc=0.462 p=0.05
- jan_prefix/switch: best=pres_level auc=0.6763 p=0.17

## 预注册 P1 门槛

- GO = **False**
- trailing: go=False best=inj_level|WATER_CUT|level|W90 cal=0.0377/0.6981 eval=0.049/0.6607/46.0344
- centered: go=False best=C|inj_level|WATER_CUT|level|B60|F45 cal=0.0695/0.6988 eval=0.035/0.648/45.2746
- 理由：['trailing: calibration failed (short=0.6981 exact=0.0377 vs persistence exact=0.341)', 'trailing: evaluation failed (short=0.6607 score=46.0344)', 'centered: calibration failed (short=0.6988 exact=0.0695 vs persistence exact=0.341)', 'centered: evaluation failed (short=0.648 score=45.2746)']

## 结论（STOP）

1. 所有预注册机制族被证伪：36 个尾随窗 + 24 个居中/前视窗相关性 argmax 候选在识别窗 exact ≤8%（处于循环平移零假说带内），标定窗 exact ≤7% vs persistence 34%；well 级聚合同样无效。标签不是「注汽×采出相关性的滚动 argmax」，也不是其回溯（含未来raw）版本。
2. 标签创新量与合法 raw 特征的条件关联微弱（2025-07..09 |AUC−0.5|≤0.05；2026-01 前缀的 0.62 未被复现；切换-压力 AUC 0.013 被证明是汇集伪影，组内 AUC=0.50）。
3. 强指纹存在但不可复现：值分布死区 4..8（4/5/7/8 近零、6 尖峰）、44↔45 封顶值随月份切换、状态 metastable（同值重复率 0.75）、单日同步更新最多 102 条序列（与 R9 共变一致，弱对齐注汽变化 1.7×，p=0.005）。
4. 判定：按 R10 停止线，**不训练 Neural-CRM/IRF-Net**（0 GPU）；最高优先级改为向主办方核实 OPTIMAL_LAG_DAYS 的明确定义与标注流程；final_jointrank 提交包保持不动。
