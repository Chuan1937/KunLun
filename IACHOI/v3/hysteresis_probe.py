"""Probe: hysteresis (base-segment-aware) decision rule vs single threshold."""
import numpy as np
import pandas as pd

from scoring import official_score
from features import read_dataset

ds = read_dataset("./data", need_test=False)
labels = ds["labels"]


def base_of(z, origin):
    last = (labels[labels.PROD_DATE <= pd.Timestamp(origin)]
            .sort_values("PROD_DATE")
            .groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]).OPTIMAL_LAG_DAYS.last())
    g = z["group"].astype(str)
    ind = z["indicator"].astype(str)
    return np.array([last.get((gi, ii), 4) for gi, ii in zip(g, ind)])


def load(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def hyst(p, s, base, t_keep_short, t_flip_long):
    s = np.rint(s).clip(0, 3).astype(int)
    short = np.where(base <= 3, p >= t_keep_short, p >= t_flip_long)
    return np.where(short, s, 4).astype(int)


sources = []
for wd, origin, nm in (("scanv2_causal", "2025-08-28", "calA"),
                       ("scanv2_causal_h46", "2025-11-28", "calB")):
    z = load(f"runs_v3_agent/{wd}/scan_preds_calibration.npz")
    b = base_of(z, origin)
    y = z["y"].astype(int)
    p, s = z["p_short"], z["pred_short"]
    sources.append((nm, y, p, s, b))
    best = (-1, None)
    for t in np.arange(0.15, 0.71, 0.025):
        sc = official_score(y, np.where(p >= t,
                                        np.rint(s).clip(0, 3).astype(int),
                                        4))["score"]
        if sc > best[0]:
            best = (sc, t)
    print(f"{nm}: single-thr best {best[0]:.2f} @ {best[1]:.3f}")

grid_keep = np.arange(0.10, 0.51, 0.05)
grid_flip = np.arange(0.30, 0.81, 0.05)
best = (None, None, None)
for tk in grid_keep:
    for tf in grid_flip:
        scores = [official_score(y, hyst(p, s, b, tk, tf))["score"]
                  for _, y, p, s, b in sources]
        mean, worst = float(np.mean(scores)), float(np.min(scores))
        if best[0] is None or (mean, worst) > best[0]:
            best = ((mean, worst), (float(tk), float(tf)), scores)
print("hysteresis joint best:", best[1],
      f"mean={best[0][0]:.2f} worst={best[0][1]:.2f}",
      [round(x, 2) for x in best[2]])
tk, tf = best[1]
for wd, origin in (("scanv2_causal", "2025-11-28"),
                   ("scanv2_causal_h46", "2026-01-13"),
                   ("scanv2_bi_h46", "2026-01-13")):
    z = load(f"runs_v3_agent/{wd}/scan_preds_audit.npz")
    b = base_of(z, origin)
    m = official_score(z["y"].astype(int),
                       hyst(z["p_short"], z["pred_short"], b, tk, tf))
    print(f"  audit {wd:22s}: {m['score']:.2f} acc={m['segment_accuracy']:.4f} "
          f"mae=({m['short_mae']:.2f},{m['long_mae']:.2f})")
