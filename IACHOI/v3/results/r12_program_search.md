# R12-B 受限程序搜索（量化状态机，无泄漏重训）

- 运行 225.9s（CPU）

- 门控特征系数：{'dom': -0.5419, 'dow': 0.0274, 'is_month_start': 2.1714, 'is_month_end': 1.5009, 'days_since_month_start': 0.5663, 'state': 0.0145, 'dwell_pred': -0.0789, 'dlogvol1': -0.0173, 'dlogvol7': -0.0102, 'active': 0.2044, 'dprod7': 0.003}
- 门控 AUC：09=0.7308 alike=0.6521
- Δy 众数表：{'LIQ_PROD_DAILY|short=True': -1, 'LIQ_PROD_DAILY|short=False': 1, 'OIL_PROD_DAILY|short=True': 1, 'OIL_PROD_DAILY|short=False': 1, 'WATER_CUT|short=True': -1, 'WATER_CUT|short=False': 1, 'WH_TEMP|short=True': -1, 'WH_TEMP|short=False': 1, 'MAX_TUBING_PRES|short=True': 1, 'MAX_TUBING_PRES|short=False': -1}
- 阈值选择：{'tau': 0.8, 'sep_score': 48.7196}

## selection_2025_09

- 程序：score 48.7196 / acc 0.6903 / 15-46d 0.591
- persistence：score 48.7196 / acc 0.6903
- teacher-forced oracle 诊断：89.2366
- 门控开启率（按 lead）：{'1-7d': 0.0, '8-14d': 0.0, '15-21d': 0.0, '22-30d': 0.0, '15-46d': 0.0}
- 状态漂移：{'predicted_state_changes': 0, 'state_change_rate': 0.0, 'gate_open_rate': 0.0, 'no_history_rows': 0}
- 程序 − persistence：-0.0

## confirmatory_alike

- 程序：score 46.7856 / acc 0.661 / 15-46d 0.5996
- persistence：score 46.5224 / acc 0.6566
- teacher-forced oracle 诊断：89.544
- 门控开启率（按 lead）：{'1-7d': 0.0, '8-14d': 0.0, '15-21d': 0.0, '22-30d': 0.0, '31-46d': 0.0, '15-46d': 0.0}
- 状态漂移：{'predicted_state_changes': 0, 'state_change_rate': 0.0, 'gate_open_rate': 0.0, 'no_history_rows': 85}
- 程序 − persistence：0.2632

- 同 6655 行基线（full window 6655 行，缺失键 0）：GBDT 62.2727 / TM 62.4822 / Mantis 62.883 / jointrank 61.2717

- 负控制（打乱日历）：score 44.9091 / acc 0.6341
