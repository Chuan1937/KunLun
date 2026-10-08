"""Diagnostic: how much information do the data features carry about the
short/long segment, under (a) random split (optimistic ceiling), (b) temporal
transfer (train on old dense period, test on the newest period), and
(c) leave-group-out split.

No label-history features are used here on purpose: this measures the pure
observational-data signal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402

sig = pd.read_parquet(lib.CACHE_DIR / "signals_extra.parquet")
ds = lib.load_dataset()
labels = ds["labels"].copy()
df = labels.merge(sig, on=lib.KEYS, how="left", validate="many_to_one")
df["short"] = (df.OPTIMAL_LAG_DAYS <= 3).astype(int)
df["ind_code"] = df.PROD_INDICATOR.astype("category").cat.codes

drop = set(lib.KEYS + ["OPTIMAL_LAG_DAYS", "short", "PROD_INDICATOR"]) | {"group", "prod", "date"}
feats = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
print(f"features: {len(feats)}, rows with signals: {df[feats[0]].notna().sum()}/{len(df)}")

dense = df[df.PROD_DATE >= "2025-07-01"].copy()
print(f"dense rows: {len(dense)}, groups: {dense.WELL_GROUP_NAME.nunique()}, "
      f"short share: {dense.short.mean():.4f}")

params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
              min_child_samples=40, colsample_bytree=0.8, subsample=0.8,
              subsample_freq=1, reg_lambda=5.0, verbosity=-1, n_jobs=16)

# (a) random split
rng = np.random.default_rng(7)
mask = rng.random(len(dense)) < 0.75
clf = LGBMClassifier(objective="binary", random_state=42, **params)
clf.fit(dense.loc[mask, feats], dense.loc[mask, "short"])
p = clf.predict_proba(dense.loc[~mask, feats])[:, 1]
acc = ((p >= 0.5) == dense.loc[~mask, "short"]).mean()
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(dense.loc[~mask, "short"], p)
print(f"(a) random split:    acc={acc:.4f} auc={auc:.4f}")

# (b) temporal transfer: train Jul..Oct, test Nov..Feb
tr = dense[dense.PROD_DATE <= "2025-10-31"]
te = dense[dense.PROD_DATE >= "2025-11-01"]
clf = LGBMClassifier(objective="binary", random_state=42, **params)
clf.fit(tr[feats], tr["short"])
p = clf.predict_proba(te[feats])[:, 1]
acc = ((p >= 0.5) == te["short"]).mean()
auc = roc_auc_score(te["short"], p)
print(f"(b) temporal Jul-Oct -> Nov-Feb: acc={acc:.4f} auc={auc:.4f}")

# (c) leave-group-out quick (5 folds)
gkf = GroupKFold(n_splits=5)
accs, aucs = [], []
for tr_idx, te_idx in gkf.split(dense, dense.short, groups=dense.WELL_GROUP_NAME):
    clf = LGBMClassifier(objective="binary", random_state=42, **params)
    clf.fit(dense.iloc[tr_idx][feats], dense.iloc[tr_idx]["short"])
    p = clf.predict_proba(dense.iloc[te_idx][feats])[:, 1]
    aucs.append(roc_auc_score(dense.iloc[te_idx]["short"], p))
    accs.append(((p >= 0.5) == dense.iloc[te_idx]["short"]).mean())
print(f"(c) leave-group-out: acc={np.mean(accs):.4f} auc={np.mean(aucs):.4f}")

# feature importance for the temporal model
imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
print("\ntop 25 features (last fold):")
print(imp.head(25).to_string())
