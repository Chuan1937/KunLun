"""Head-to-head comparison of the candidate detectors.

Reports the quantity that actually decides the submission: Recall at a fixed
FPR budget, and the resulting official score under every plausible ``tau``.
Also reports the unconstrained best score, because the FPR-budget grid used
during model selection can clip the real optimum.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from awrpsi.cv import _auc, lead_weights, run_lodo  # noqa: E402
from awrpsi.metrics import TAU_GRID, score  # noqa: E402
from awrpsi.model import make_gbm, make_logreg  # noqa: E402
from awrpsi.nested import run_nested_disturbance  # noqa: E402

BUDGETS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20)


def recall_at_budget(y: np.ndarray, scores: np.ndarray, budget: float) -> tuple[float, float, float]:
    """Best recall achievable while keeping FPR <= budget."""
    order = np.argsort(-scores, kind="mergesort")
    ys = y[order].astype(bool)
    ss = scores[order]
    n_pos = int(ys.sum())
    n_neg = int((~ys).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0, -np.inf
    # candidate cut points: after each prefix
    tp = np.cumsum(ys)
    fp = np.cumsum(~ys)
    fpr = fp / n_neg
    recall = tp / n_pos
    ok = fpr <= budget
    if not ok.any():
        return 0.0, 0.0, -np.inf
    idx = np.flatnonzero(ok)[-1]
    return float(recall[idx]), float(fpr[idx]), float(ss[idx])


def report(tag: str, y: np.ndarray, scores: np.ndarray, per_device: dict | None = None) -> dict:
    n_pos = int(np.asarray(y).astype(bool).sum())
    per = np.array(list(per_device.values())) if per_device else np.array([np.nan])
    print(f"\n### {tag}")
    print(f"    pooled AUC {np.asarray(y).astype(bool).size and _auc(y, scores):.4f} | "
          f"per-boiler AUC mean {np.nanmean(per):.3f} worst {np.nanmin(per):.3f} | positives {n_pos}")
    print(f"    {'FPR<=':>7s} {'recall':>7s} {'FPR':>7s} {'thr':>8s} " +
          " ".join(f"{'S@' + format(t, 'g'):>7s}" for t in TAU_GRID) + f" {'worst':>7s}")
    best = (-1.0, None)
    for budget in BUDGETS:
        r, f, thr = recall_at_budget(y, scores, budget)
        preds = (scores >= thr).astype(int) if np.isfinite(thr) else np.zeros(len(y), dtype=int)
        per_tau = {t: score(y, preds, t) for t in TAU_GRID}
        worst = min(per_tau.values())
        print(f"    {budget:7.2f} {r:7.3f} {f:7.4f} {thr:8.5f} " +
              " ".join(f"{per_tau[t]:7.2f}" for t in TAU_GRID) + f" {worst:7.2f}")
        if worst > best[0]:
            best = (worst, budget, thr, r, f)
    print(f"    -> best worst-tau {best[0]:.2f} at FPR budget {best[1]} "
          f"(recall {best[3]:.3f}, FPR {best[4]:.4f})")
    return {"tag": tag, "scores": scores, "best": best}


def main() -> int:
    blob = np.load(Path("cache") / "train_windows.npz", allow_pickle=True)
    x, y = blob["X"], blob["y"]
    devices = np.asarray([str(d) for d in blob["devices"]], dtype=object)
    names = [str(n) for n in blob["feature_names"]]
    weights = lead_weights(blob["fault_distance_rows"], y)
    print(f"X={x.shape} positives={int(y.sum())}")

    results = []
    for tag, kwargs in [
        ("logreg k=15 w=0.0", dict(builders={"logreg": lambda: make_logreg()}, top_k=15,
                                   sample_weight=weights, worst_weight=0.0)),
        ("logreg k=20 w=0.0", dict(builders={"logreg": lambda: make_logreg()}, top_k=20,
                                   sample_weight=None, worst_weight=0.0)),
        ("gbm+logreg k=15 w=0.0", dict(builders={"gbm": lambda: make_gbm(), "logreg": lambda: make_logreg()},
                                       top_k=15, sample_weight=weights, worst_weight=0.0)),
    ]:
        res = run_lodo(x, y, devices, names, seed=20260926, verbose=False, **kwargs)
        results.append(report(tag, y, res.scores, {k: v["fold_auc"] for k, v in res.per_fold.items()}))

    for nc, wt in [(None, False), (None, True)]:
        res = run_nested_disturbance(x, y, devices, names, n_channels=nc, weighted=wt, verbose=False)
        tag = f"disturbance channels={'all' if nc is None else nc} weighted={wt}"
        results.append(report(tag, y, res["scores"], {k: v["fold_auc"] for k, v in res["per_fold"].items()}))

    # blends of the disturbance score with the strongest supervised ranker
    from scipy.stats import rankdata

    def rk(v):
        return (rankdata(v) - 0.5) / len(v)

    sup = results[0]["scores"]
    dis = results[-1]["scores"]
    for w in (0.25, 0.5, 0.75):
        blend = (1 - w) * rk(sup) + w * rk(dis)
        results.append(report(f"blend supervised/disturbance w={w}", y, blend))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
