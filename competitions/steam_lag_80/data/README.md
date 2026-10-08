# Data / 数据清单

The original competition CSV files are **not available in this repository**.
The user-provided archive `wy.zip` contains legacy code and predictions,
not raw training/test CSV. No leaderboard labels are included.

Place authorized originals under `data/train/` and `data/test/` as documented
in the parent README. This directory's gitignore prevents accidental commits.

## Expected file keys

- `well_group_info.csv`: WELL_GROUP_NAME, WELL_NAME, WELL_PURPOSE,
  plus optional geological/organizational metadata
- `well_inj_data.csv`: WELL_NAME, WELL_GROUP_NAME, PROD_DATE,
  INJ_VOL_DAILY, INJ_LIQ_DAILY, WH_TEMP, STEAM_INJ_PRES
- `well_prod_data.csv`: WELL_NAME, WELL_GROUP_NAME, PROD_DATE,
  LIQ_PROD_DAILY, OIL_PROD_DAILY, WATER_CUT, WH_TEMP, MAX_TUBING_PRES
- `optimal_lag_days.csv`: WELL_GROUP_NAME, PROD_DATE, INJ_INDICATOR,
  PROD_INDICATOR, OPTIMAL_LAG_DAYS (train)
- `test_optimal_lag_days.csv`: same columns but target empty/absent (test)

Train cutoff according to competition: 2026-02-28; test dates 2026-03-01
to 2026-05-31. Verify with `python run.py check` before training.

## Only schema demonstrations

`tools/make_demo_data.py` creates synthetic CSV fixtures, intentionally
isolated from original competition data; do not submit their outputs.
