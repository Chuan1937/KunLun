# R12-B 受限程序搜索（量化状态机）

- 运行 360.7s（CPU）

- 门控特征系数：{'dom': 0.2906, 'dow': 0.006, 'is_month_start': 0.5743, 'is_month_end': 0.4826, 'days_since_month_start': -0.275, 'state': 0.0046, 'dwell_pred': -10.6701, 'dlogvol1': -0.0969, 'dlogvol7': -0.013, 'active': -0.07, 'dprod7': 0.0024}
- Δy 众数表：{'LIQ_PROD_DAILY|short=True': -1, 'LIQ_PROD_DAILY|short=False': 1, 'OIL_PROD_DAILY|short=True': 1, 'OIL_PROD_DAILY|short=False': 1, 'WATER_CUT|short=True': -1, 'WATER_CUT|short=False': 1, 'WH_TEMP|short=True': -1, 'WH_TEMP|short=False': 1, 'MAX_TUBING_PRES|short=True': 1, 'MAX_TUBING_PRES|short=False': -1}
- 阈值选择：{'tau': 0.1, 'sep_score': 48.7196}

## selection_2025_09

- 程序：score 48.7196 / acc 0.6903 / 15-46d 0.591
- persistence：score 48.7196 / acc 0.6903
- oracle 更新上界：{'score': 89.2366, 'segment_accuracy': 0.8991, 'update_rows': 1831, 'update_rate': 0.2483, 'best_constants': {'LIQ_PROD_DAILY': 2, 'MAX_TUBING_PRES': 1, 'OIL_PROD_DAILY': 4, 'WATER_CUT': 4, 'WH_TEMP': 4}}
- 程序 − persistence：-0.0

## confirmatory_alike

- 程序：score 46.5224 / acc 0.6566 / 15-46d 0.5925
- persistence：score 46.5224 / acc 0.6566
- oracle 更新上界：{'score': 89.544, 'segment_accuracy': 0.9218, 'update_rows': 1650, 'update_rate': 0.2511, 'best_constants': {'LIQ_PROD_DAILY': 4, 'MAX_TUBING_PRES': 4, 'OIL_PROD_DAILY': 4, 'WATER_CUT': 4, 'WH_TEMP': 4}}
- 程序 − persistence：-0.0

- 负控制（打乱日历）：score 46.1131 / acc 0.6499
