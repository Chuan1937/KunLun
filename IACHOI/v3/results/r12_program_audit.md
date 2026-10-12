# R12-A 标签生成程序指纹审计

- 协议：识别 07-08 / 选择 09 / 跨时代 01-02（已暴露）
- 运行 23.7s（CPU）

## A1 码本/时代/Simpson

- jul_sep: gap(4/5/7/8)=118 six=771 44=1319 45=96（n=23100）
- dense: gap=43 six=347 44=169 45=448（n=7995）
- 组内 6 尖峰：23/31 组有质量，中位 0.0077
- 同组跨时代 44/45：jul_sep 60/13 → dense 157/442

## A2 转移可预测性（更新日 AUC）

- 行数 30325，更新率 0.2263
| 特征组 | id→09 | id→dense | jul-sep→dense |
|--------|-------|----------|---------------|
| calendar | 0.5828 | 0.4821 | 0.4873 |
| raw | 0.5119 | 0.4982 | 0.4902 |
| state | 0.6216 | 0.5705 | 0.5705 |
| calendar_raw | 0.5978 | 0.4922 | 0.4861 |
| all | 0.6547 | 0.5705 | 0.5688 |

- 置换零假说：{'calendar': {'null_mean': 0.4812, 'null_p95': 0.5339}, 'raw': {'null_mean': 0.4936, 'null_p95': 0.509}, 'state': {'null_mean': 0.6216, 'null_p95': 0.6216}, 'calendar_raw': {'null_mean': 0.4972, 'null_p95': 0.5366}, 'all': {'null_mean': 0.5751, 'null_p95': 0.5973}}

## A2b 更新后数值（短段一致性）

| 特征组 | n | short | persistence short |
|---|---|---|---|
| calendar | 1502 | 0.6511 | 0.7636 |
| raw | 1502 | 0.6059 | 0.7636 |
| state | 1502 | 0.6997 | 0.7636 |
| calendar_raw | 1502 | 0.6025 | 0.7636 |
| all | 1502 | 0.7091 | 0.7636 |

## A3 同步日

- jul_sep: 更新事件 5525，日均 62.0787，top 日 {'2025-08-31': 321, '2025-09-30': 260, '2025-07-31': 247, '2025-07-25': 195, '2025-09-01': 164, '2025-08-01': 155, '2025-08-20': 144, '2025-07-26': 141}
  - 同步日 Δy（按指标）：{'LIQ_PROD_DAILY': {'n': 198, 'top_dy': 1, 'top_share': 0.3232, 'share_plus1': 0.3232, 'share_minus1': 0.2677}, 'OIL_PROD_DAILY': {'n': 247, 'top_dy': 1, 'top_share': 0.3117, 'share_plus1': 0.3117, 'share_minus1': 0.3036}, 'WATER_CUT': {'n': 247, 'top_dy': 1, 'top_share': 0.3158, 'share_plus1': 0.3158, 'share_minus1': 0.2065}, 'WH_TEMP': {'n': 213, 'top_dy': 1, 'top_share': 0.2488, 'share_plus1': 0.2488, 'share_minus1': 0.1972}, 'MAX_TUBING_PRES': {'n': 201, 'top_dy': 1, 'top_share': 0.2687, 'share_plus1': 0.2687, 'share_minus1': 0.2637}}
- dense: 更新事件 2005，日均 38.5577，top 日 {'2026-02-09': 102, '2026-02-11': 86, '2026-02-01': 83, '2026-01-31': 82, '2026-01-06': 75, '2026-01-25': 59, '2026-01-07': 46, '2026-02-10': 45}
  - 同步日 Δy（按指标）：{'LIQ_PROD_DAILY': {'n': 69, 'top_dy': 1, 'top_share': 0.2174, 'share_plus1': 0.2174, 'share_minus1': 0.1304}, 'OIL_PROD_DAILY': {'n': 81, 'top_dy': 1, 'top_share': 0.1728, 'share_plus1': 0.1728, 'share_minus1': 0.1235}, 'WATER_CUT': {'n': 73, 'top_dy': 1, 'top_share': 0.274, 'share_plus1': 0.274, 'share_minus1': 0.137}, 'WH_TEMP': {'n': 63, 'top_dy': -1, 'top_share': 0.1905, 'share_plus1': 0.1429, 'share_minus1': 0.1905}, 'MAX_TUBING_PRES': {'n': 67, 'top_dy': -1, 'top_share': 0.2836, 'share_plus1': 0.2687, 'share_minus1': 0.2836}}

- 密集期同步日事先可预测性（2 月滚动）：{'n_days': 59, 'sync_days': 5, 'rolling_auc_feb': 0.2, 'note': 'features use only dates and past sync days; the February evaluation is confirmatory (exposed), not a fresh holdout'}
