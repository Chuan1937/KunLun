"""R85: TimesFM rolling novelty + within-well rank/z features + GPU CatBoost fusion.

Well-level GroupKFold OOF (D6). Official compute_metrics.
Features: longctx X + per-well rank/z of GR/DEN/CNL + TimesFM GR-forecast novelty.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from oof_common import BOUND, TARGETS, TW, off_acc, search_threshold, valid_official  # noqa: E402


def extract_tsfm_features(X, wids, feats, cache_path: Path):
    if cache_path.exists():
        z = np.load(cache_path)
        return z["R"], z["extra"]
    from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

    model = TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(
        ForecastConfig(
            max_context=1024,
            max_horizon=64,
            normalize_inputs=True,
            per_core_batch_size=32,
        )
    )
    cGR, DEN, CNL = feats.index("GR"), feats.index("DEN"), feats.index("CNL")
    N = len(X)
    R = np.zeros((N, 7), np.float32)
    extra = np.zeros((N, 5), np.float32)  # novelty, resid, d1, d4, qwidth
    H = 32
    for wid in np.unique(wids):
        idx = np.where(wids == wid)[0]
        n = len(idx)
        for j, c in enumerate([cGR, DEN, CNL]):
            v = X[idx, c]
            med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
            v = np.nan_to_num(v, nan=med)
            R[idx, j] = rankdata(v, method="average") / n
            s = np.std(v) + 1e-6
            R[idx, 3 + j] = (v - np.mean(v)) / s
        R[idx, 6] = np.arange(n) / max(1, n - 1)
        ctx = np.nan_to_num(X[idx, cGR], nan=float(np.nanmedian(X[idx, cGR])))
        tsfm = np.full(n, np.nan, np.float32)
        qwd = np.full(n, np.nan, np.float32)
        if n >= 100:
            starts = list(range(128, n, H))
            batch_inps, batch_meta = [], []
            for t in starts:
                inp = ctx[max(0, t - 256) : t].astype(np.float64).tolist()
                batch_inps.append(inp)
                batch_meta.append(t)
                if len(batch_inps) >= 32 or t == starts[-1]:
                    mean_fc, q_fc = model.forecast(horizon=H, inputs=batch_inps)
                    mean_fc = np.asarray(mean_fc)  # (B, H)
                    q_fc = np.asarray(q_fc)  # (B, H, Q)
                    for bi, t0 in enumerate(batch_meta):
                        end = min(t0 + H, n)
                        h = end - t0
                        tsfm[t0:end] = mean_fc[bi, :h]
                        if q_fc.ndim == 3:
                            qwd[t0:end] = (q_fc[bi, :h, -1] - q_fc[bi, :h, 0])
                    batch_inps, batch_meta = [], []
            valid = np.isfinite(tsfm)
            extra[idx, 0] = np.where(valid, np.abs(tsfm - ctx), 0)
            extra[idx, 1] = np.where(valid, tsfm - ctx, 0)
            extra[idx, 4] = np.where(valid, qwd, 0)
            if valid.any() and not valid.all():
                xs = np.where(valid)[0]
                for col in (0, 4):
                    extra[idx, col] = np.interp(
                        np.arange(n),
                        xs,
                        extra[idx, col][xs],
                        left=extra[idx, col][xs][0],
                        right=extra[idx, col][xs][-1],
                    )
        s = pd.Series(ctx)
        extra[idx, 2] = s.diff().fillna(0).values
        extra[idx, 3] = s.diff(4).fillna(0).values
        if wid % 20 == 0:
            print("well", wid, "n", n, flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, R=R, extra=extra, gid=wids)
    return R, extra


def main():
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.model_selection import GroupKFold

    npz = np.load(ROOT / "cache/longctx_v1.npz", allow_pickle=True)
    X = npz["X"].astype(np.float32)
    y_por = npz["y_por"].astype(np.float32)
    y_perm = npz["y_perm"].astype(np.float32)
    y_sw = npz["y_sw"].astype(np.float32)
    feats = list(npz["feat_cols"])
    uniq = pd.unique(npz["wids"])
    wid_map = {w: i for i, w in enumerate(uniq)}
    g = np.array([wid_map[w] for w in npz["wids"]], np.int32)

    R, extra = extract_tsfm_features(X, g, feats, ROOT / "cache/wellfeat_timesfm.npz")
    # physics from cache if present
    phys_path = ROOT / "cache/physfeat.npz"
    if phys_path.exists():
        phys = np.load(phys_path)["P"].astype(np.float32)
    else:
        DEN = X[:, feats.index("DEN")]
        CNL = X[:, feats.index("CNL")]
        RT = X[:, feats.index("RT")]
        phiD = np.clip((2.65 - DEN) / (2.65 - 1.0), 0.02, 0.45)
        phiN = np.clip(CNL, 0.02, 0.45)
        phi = (phiD + phiN) / 2
        logRT = np.log10(np.clip(RT, 0.1, 2000))
        phys = np.stack(
            [phiD, phiN, phi, logRT, phi**2 * RT / 100.0, phiD - phiN], 1
        ).astype(np.float32)
        np.savez_compressed(phys_path, P=phys)

    Xd = np.concatenate([X, R, extra, phys], 1).astype(np.float32)
    Xd = np.nan_to_num(Xd, nan=0.0, posinf=0.0, neginf=0.0)
    yd = {"POR": y_por, "PERM": y_perm, "SW": y_sw}

    out = {t: np.full(len(X), np.nan, np.float32) for t in yd}
    out_g = {t: np.zeros(len(X), np.float32) for t in yd}
    gkf = GroupKFold(5)
    folds = list(gkf.split(Xd, groups=g))
    for fi, (tr, va) in enumerate(folds):
        for t, yt in yd.items():
            tr_ok = tr[np.isfinite(yt[tr])]
            tgt = np.log10(np.clip(yt[tr_ok], 1e-5, None)) if t == "PERM" else yt[tr_ok]
            m = CatBoostRegressor(
                iterations=1200,
                depth=8,
                learning_rate=0.04,
                loss_function="MAE",
                task_type="GPU",
                devices="0",
                verbose=False,
                random_seed=42 + fi,
            )
            m.fit(Xd[tr_ok], tgt)
            pr = m.predict(Xd[va])
            if t == "PERM":
                pr = 10**pr
            out[t][va] = pr
            b = BOUND[t]
            if t == "PERM":
                dev = np.abs(np.log10(np.clip(pr, 1e-5, None)) - np.log10(b))
            else:
                dev = np.abs(pr - b)
            gm = CatBoostClassifier(
                iterations=600,
                depth=6,
                learning_rate=0.05,
                loss_function="Logloss",
                task_type="GPU",
                devices="0",
                verbose=False,
                random_seed=7 + fi,
            )
            ptr = m.predict(Xd[tr_ok])
            if t == "PERM":
                dtr = np.abs(np.log10(np.clip(ptr, 1e-5, None)) - np.log10(b))
                isb_tr = (np.abs(np.log10(np.clip(yt[tr_ok], 1e-5, None)) - np.log10(b)) < 1e-6).astype(int)
            else:
                dtr = np.abs(ptr - b)
                isb_tr = (np.abs(yt[tr_ok] - b) < 1e-6).astype(int)
            gfeat_tr = np.column_stack([Xd[tr_ok], dtr])
            gfeat_va = np.column_stack([Xd[va], dev])
            gm.fit(gfeat_tr, isb_tr)
            out_g[t][va] = gm.predict_proba(gfeat_va)[:, 1]
        print("fold", fi, "done", flush=True)

    def eval_preds(gates, regs, tag):
        rows = {}
        for t in TARGETS:
            yt = yd[t]
            ok = np.isfinite(regs[t]) & np.isfinite(yt)
            thr, acc_search = search_threshold(gates[t][ok], regs[t][ok], yt[ok], t)
            pred = regs[t].copy()
            pred[gates[t] >= thr] = BOUND[t]
            v = valid_official(yt, t) & np.isfinite(pred)
            ap = float(off_acc(yt[v], pred[v], t).mean())
            rows[t] = {"thr": float(thr), "acc": ap}
            print(f"{tag} {t}: thr={thr:.4g} acc={ap:.4f}", flush=True)
        tot = 100 * sum(TW[t] * rows[t]["acc"] for t in TARGETS)
        print(f"{tag} Total={tot:.2f}  {rows}", flush=True)
        return tot, rows

    t1, r1 = eval_preds(out_g, out, "gate")
    # fixed snap at several gate probabilities
    best = (t1, r1, "gate")
    for thr_g in (0.3, 0.5, 0.7):
        p = {t: out[t].copy() for t in yd}
        for t in yd:
            p[t][out_g[t] > thr_g] = BOUND[t]
        gg = {t: (out_g[t] > thr_g).astype(np.float32) for t in yd}
        tot, rows = eval_preds(gg, p, f"snap{thr_g}")
        if tot > best[0]:
            best = (tot, rows, f"snap{thr_g}")

    outdir = ROOT / "experiments/R85_tsfm_fusion"
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / "oof.npz",
        **{f"{t}_reg": out[t] for t in yd},
        **{f"{t}_gate": out_g[t] for t in yd},
        **{f"{t}_y": yd[t] for t in yd},
        folds=g,
    )
    metrics = {
        "total_gate_search": t1,
        "acc_gate_search": r1,
        "best_total": best[0],
        "best_acc": best[1],
        "best_tag": best[2],
        "note": "R85 TimesFM novelty + well-rank + CatBoost GPU fusion; D6 GroupKFold",
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
