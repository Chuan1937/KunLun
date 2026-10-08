# Official competition data import (2026-10-08)

The user's uploaded `data.zip` has now been verified and has **all eight required CSV files**.
The original ZIP is available in the user's ChatGPT file library, not in this Git branch.

**We deliberately do not commit source observations** to the repository until the
competition's data redistribution rules are checked. This is especially important
because a private repository still makes copies on a third-party hosted service.
Only the schema, checksums, counts, and installation utility live in Git.

## Install on a private computation server

1. Download the exact `data.zip` from your ChatGPT files.
2. Copy it to the server (e.g. using scp) and run:

```bash
cd KunLun/competitions/steam_lag_80
python tools/install_official_data.py ~/data.zip --destination ./data
python run.py check --data-dir ./data
python run.py backtest --data-dir ./data --work-dir ./runs --threads 16
python run.py train --data-dir ./data --work-dir ./runs --threads 16
python run.py predict --data-dir ./data --work-dir ./runs
python run.py pack --work-dir ./runs
```

Expected SHA256: `b996a1062379a16021139aea35128e1db92285ed7abde9dd420e2545a5a5eef8`.

## Verified reality check

Train: 37,625 target rows (108 labeled groups, 2025-03-20..2026-02-28).
Test: 11,020 target rows (33 groups, 2026-03-01..2026-05-31).
Training labels 0–3: 47.36%.
32 of the 33 test group names are in training labels.

**Important**: a fixed-range validation period is necessary; the train data
changes dramatically over time (monthly labels early on; dense daily labels
from November). Do not use a random row split to claim true prospective
performance. A last-label baseline scores just 35.23 on the latest
92-day blocked window (2025-11-29..2026-02-28) using historical labels only.
These are offline results, not the leaderboard or the new LightGBM model.

## Confirmation

The user-provided ZIP and its hash were inspected in ChatGPT working storage.
Run this installer on the private server instead of uploading to GitHub.
Do not upload or publish private data unless permitted by competition terms.
