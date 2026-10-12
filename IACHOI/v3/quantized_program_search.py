"""R12 B: one-shot constrained program search (quantized state machine).

The program family is deliberately tiny and interpretable:
    state_{t} = state_{t-1} if the update gate stays closed
              = clip(state_{t-1} + mode(dy | indicator, state<=3), 0, 45)
                if the gate opens
    yhat_t = state_t
Gate features are strictly causal: calendar of t, the rollout state, dwell
since the last predicted update, and raw covariates observed up to t.
The gate is fit on the identification era (2025-07..08); its decision
threshold is tuned once on the selection month (2025-09); the A-like window
(2026-01-14..02-28, exposed in R7-R11) is a confirmatory check only.
An oracle-update ceiling quantifies the best possible score of *any*
update-gated persistence program (perfect update detection, best constant
value on update rows).

Usage:
    .venv/bin/python -m v3.quantized_program_search --data-dir ./data \\
        --out v3/results/r12_program_search.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scoring import official_score
from v3.label_program_audit import (INDICATORS, _lookup, _r,
                                    build_raw_causal, load_labels, strict,
                                    _transition_frame)

ID_ERA = ("2025-07-01", "2025-08-31")
SEL_ERA = ("2025-09-01", "2025-09-30")
A_LIKE_ORIGIN = "2026-01-13"
A_LIKE = ("2026-01-14", "2026-02-28")
GATE_FEATURES = ["dom", "dow", "is_month_start", "is_month_end",
                 "days_since_month_start", "state", "dwell_pred",
                 "dlogvol1", "dlogvol7", "active", "dprod7"]


def _log(msg):
    print(msg, flush=True)


def gate_frame_from_pairs(df):
    """Training rows for the gate from adjacent label-day pairs."""
    out = df.copy()
    out["state"] = out.y_prev
    out["dwell_pred"] = out.dwell_since_update.clip(upper=60)
    return out


def _global_modes(labels, origin):
    """Per-indicator mode of labels <= origin (fallback for cold series)."""
    hist = labels[labels.PROD_DATE <= pd.Timestamp(origin)]
    out = {}
    for m, part in hist.groupby("PROD_INDICATOR"):
        if len(part):
            vc = part.OPTIMAL_LAG_DAYS.value_counts()
            out[str(m)] = int(vc.index[0])
    return out


def fit_gate(labels, ds):
    raw = build_raw_causal(labels, ds)
    df = _transition_frame(labels, raw)
    tr = gate_frame_from_pairs(df[(df.date >= ID_ERA[0])
                                  & (df.date <= ID_ERA[1])]
                               ).dropna(subset=GATE_FEATURES)
    if len(tr) < 100 or tr.is_update.nunique() < 2:
        return None, None, df
    lr = LogisticRegression(max_iter=600, C=1.0)
    lr.fit(tr[GATE_FEATURES], tr.is_update)
    impute = {f: float(tr[f].median()) for f in GATE_FEATURES}
    # mode(dy | indicator, short/long) on the identification era
    upd = df[(df.date >= ID_ERA[0]) & (df.date <= ID_ERA[1])]
    upd = upd[upd.is_update == 1]
    modes = {}
    for m in INDICATORS:
        for short in (True, False):
            sub = upd[(upd.m == m) & ((upd.y_prev <= 3) == short)]
            if len(sub):
                vc = sub.dy.value_counts()
                modes[(m, short)] = int(vc.index[0])
    return lr, modes, df, impute


def rollout(labels, raw, origin, window_end, gate, modes, tau, impute=None,
            gate_features=GATE_FEATURES, shuffle_calendar=False, rng=None,
            global_modes=None):
    """Forward rollout of the state machine (no future labels are read).

    ``dwell_pred`` counts calendar days since the last *predicted* state
    change (or 999 with no past update), matching the training semantics of
    ``dwell_since_update``.  Series without history use the per-indicator
    global mode from labels <= origin (no_history flag).
    """
    rows = []
    origin = pd.Timestamp(origin)
    end = pd.Timestamp(window_end)
    for (g, m), part in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        hist = part[part.PROD_DATE <= origin]
        no_history = 0
        last_update_date = None
        if len(hist):
            state = int(hist.OPTIMAL_LAG_DAYS.iloc[-1])
            # last *observed* update <= origin initialises the dwell counter
            # exactly like the training pairs do
            hv = hist.OPTIMAL_LAG_DAYS.to_numpy()
            hd = pd.DatetimeIndex(hist.PROD_DATE)
            chg = np.flatnonzero(hv[1:] != hv[:-1])
            if len(chg):
                last_update_date = hd[chg[-1] + 1]
        elif global_modes is not None and str(m) in global_modes:
            state = int(global_modes[str(m)])
            no_history = 1
        else:
            continue
        feats = raw.get((str(g), str(m)), {})
        win = part[(part.PROD_DATE > origin) & (part.PROD_DATE <= end)]
        for _, r in win.iterrows():
            t = pd.Timestamp(r.PROD_DATE)
            dwell = ((t - last_update_date).days
                     if last_update_date is not None else 999)
            row = dict(
                dom=t.day, dow=t.dayofweek, is_month_start=int(t.day == 1),
                is_month_end=int(t.is_month_end),
                days_since_month_start=t.day - 1,
                state=state, dwell_pred=min(dwell, 60),
                **{k: _lookup(feats.get(k), t) for k in
                   ("dlogvol1", "dlogvol7", "active", "dprod7")})
            if shuffle_calendar:
                row["dom"] = int(rng.integers(1, 29))
                row["dow"] = int(rng.integers(0, 7))
                row["is_month_start"] = int(rng.random() < 0.05)
                row["is_month_end"] = int(rng.random() < 0.05)
                row["days_since_month_start"] = int(rng.integers(0, 29))
            arr = np.asarray([row[f] for f in gate_features], dtype=float)
            if impute:
                imp = np.asarray([impute[f] for f in gate_features], float)
                arr = np.where(np.isfinite(arr), arr, imp)
            p = float(gate.predict_proba(arr.reshape(1, -1))[:, 1][0])
            opened = int(p >= tau)
            prev_state = state
            if opened:
                short = state <= 3
                state = int(np.clip(state + modes.get((str(m), short), 0),
                                    0, 45))
                if state != prev_state:
                    last_update_date = t
            rows.append(dict(g=str(g), m=str(m), date=t,
                             y=int(r.OPTIMAL_LAG_DAYS), yhat=state, p=p,
                             opened=opened,
                             state_changed=int(state != prev_state),
                             no_history=no_history))
    return pd.DataFrame(rows)


def evaluate(y, yhat, dates, inds, origin):
    met = official_score(np.asarray(y, int), np.asarray(yhat, int))
    leads = (pd.Series(pd.to_datetime(np.asarray(dates)))
             - pd.Timestamp(origin)).dt.days.to_numpy()
    per_lead = {}
    for lo, hi in ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46), (15, 46)):
        m = (leads >= lo) & (leads <= hi)
        if m.any():
            per_lead[f"{lo}-{hi}d"] = _r(np.mean(
                (np.asarray(yhat)[m] <= 3) == (np.asarray(y)[m] <= 3)))
    return dict(rows=int(len(y)), score=_r(met["score"]),
                segment_accuracy=_r(met["segment_accuracy"]),
                short_mae=_r(met["short_mae"]),
                long_mae=_r(met["long_mae"]), per_lead_acc=per_lead)


def teacher_forced_oracle_diagnostic(labels, origin, window_end):
    """Teacher-forced, answer-aware diagnostic (NOT a deployable rollout).

    Every future date uses the *true* previous future label to define
    ``prev`` and the true ``changed`` flag; the per-indicator constant is
    optimised on the same evaluated window.  It only quantifies how much of
    the score sits in the (unpredictable) post-update values, and must never
    be reported as achievable forward performance.
    """
    origin = pd.Timestamp(origin)
    end = pd.Timestamp(window_end)
    rows = []
    for (g, m), part in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        hist = part[part.PROD_DATE <= origin]
        if not len(hist):
            continue
        prev = int(hist.OPTIMAL_LAG_DAYS.iloc[-1])
        win = part[(part.PROD_DATE > origin) & (part.PROD_DATE <= end)]
        for _, r in win.iterrows():
            y = int(r.OPTIMAL_LAG_DAYS)
            rows.append(dict(m=str(m), y=y, prev=prev,
                             changed=int(y != prev)))
            prev = y
    df = pd.DataFrame(rows)
    # best constant per indicator on the *changed* rows (oracle values)
    best = {}
    for m, sub in df.groupby("m"):
        upd = sub[sub.changed == 1]
        if not len(upd):
            continue
        grid = range(0, 46)
        scores = []
        for v in grid:
            yv = sub.copy()
            yv.loc[yv.changed == 1, "yhat"] = v
            yv["yhat"] = yv["yhat"].fillna(yv.prev)
            scores.append((official_score(yv.y.astype(int),
                                          yv.yhat.astype(int))["score"], v))
        best[m] = max(scores)[1]
    yv = df.copy()
    yv["yhat"] = yv.prev
    for m, v in best.items():
        yv.loc[(yv.m == m) & (yv.changed == 1), "yhat"] = v
    met = official_score(yv.y.astype(int), yv.yhat.astype(int))
    return dict(score=_r(met["score"]),
                segment_accuracy=_r(met["segment_accuracy"]),
                update_rows=int(df.changed.sum()),
                update_rate=_r(df.changed.mean()),
                best_constants={str(k): int(v) for k, v in best.items()},
                diagnostic=("teacher_forced_oracle_diagnostic: true future "
                            "labels set prev/changed and the constants are "
                            "window-optimised; not deployable"))


def load_same_row_baselines(labels, dense_dir, origin, end, keys):
    """GBDT/TM/Mantis/jointrank official scores on exactly ``keys`` rows."""
    from scoring import threshold_decision
    from v3.global_factor_diagnostics import load_window_ckpts, window_frame
    w = window_frame(labels, origin, end)
    ck = load_window_ckpts(dense_dir, origin)
    if "gbdt" not in ck:
        return dict(error="gbdt checkpoint missing")
    y_ck = np.asarray(ck["gbdt"]["y"], int)
    if not np.array_equal(w.OPTIMAL_LAG_DAYS.to_numpy(int), y_ck):
        return dict(error="window/ckpt row-order mismatch")
    idx = {(str(g), str(m), pd.Timestamp(d)): i
           for i, (g, m, d) in enumerate(zip(w.WELL_GROUP_NAME,
                                             w.PROD_INDICATOR,
                                             w.PROD_DATE))}
    sel, missing = [], 0
    for k in keys:
        i = idx.get(k)
        if i is None:
            missing += 1
        else:
            sel.append(i)
    sel = np.asarray(sel)
    y = y_ck[sel]
    s = np.asarray(ck["gbdt"]["s"], float)[sel]

    def _score(p):
        vals = threshold_decision(p, s, 0.40, 4)
        met = official_score(y, vals)
        return dict(score=_r(met["score"]),
                    segment_accuracy=_r(met["segment_accuracy"]),
                    short_mae=_r(met["short_mae"]),
                    long_mae=_r(met["long_mae"]))

    out = dict(rows=int(len(sel)), missing_keys=int(missing),
               full_window_rows=int(len(w)))
    out["gbdt"] = _score(np.asarray(ck["gbdt"]["p"], float)[sel])
    if "tm" in ck:
        out["tm"] = _score(np.asarray(ck["tm"], float)[sel])
    if "mantis" in ck:
        out["mantis"] = _score(np.asarray(ck["mantis"], float)[sel])
    if "tm" in ck and "mantis" in ck:
        from v3.scan_final import rank_blend_multi
        p_joint = rank_blend_multi([np.asarray(ck["gbdt"]["p"], float),
                                    np.asarray(ck["tm"], float),
                                    np.asarray(ck["mantis"], float)],
                                   [0.5, 0.25, 0.25])
        out["jointrank"] = _score(p_joint[sel])
    return out


def persistence_scores(labels, origin, window_end):
    origin = pd.Timestamp(origin)
    end = pd.Timestamp(window_end)
    rows = []
    for (g, m), part in labels.groupby(["WELL_GROUP_NAME", "PROD_INDICATOR"]):
        part = part.sort_values("PROD_DATE")
        hist = part[part.PROD_DATE <= origin]
        if not len(hist):
            continue
        last = int(hist.OPTIMAL_LAG_DAYS.iloc[-1])
        win = part[(part.PROD_DATE > origin) & (part.PROD_DATE <= end)]
        for _, r in win.iterrows():
            rows.append(dict(y=int(r.OPTIMAL_LAG_DAYS), yhat=last,
                             date=r.PROD_DATE, m=str(m)))
    df = pd.DataFrame(rows)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="v3/results/r12_program_search.json")
    args = ap.parse_args()
    t0 = time.time()
    ds, labels = load_labels(args.data_dir)
    report = dict(date=pd.Timestamp.now().strftime("%F %T"), args=vars(args),
                  protocol=dict(
                      identification=list(ID_ERA), selection=list(SEL_ERA),
                      confirmatory=[A_LIKE_ORIGIN, A_LIKE[1]],
                      note=("threshold tuned on 2025-09; A-like exposed in "
                            "R7-R11 and used as confirmatory only")))
    _log("[B1] fitting the update gate on 2025-07..08 (leak-free) ...")
    gate, modes, df, impute = fit_gate(labels, ds)
    if gate is None:
        report["error"] = "gate fit failed"
    else:
        raw = build_raw_causal(labels, ds)
        report["gate"] = dict(
            n_train=int(len(df[(df.date >= ID_ERA[0])
                               & (df.date <= ID_ERA[1])])),
            coef={f: _r(c) for f, c in zip(GATE_FEATURES, gate.coef_[0])},
            modes={f"{k[0]}|short={k[1]}": v for k, v in modes.items()},
            note=("leak-free: dwell_since_update uses strictly past updates; "
                  "raw features as of the target day (provided covariates)"))
        # gate AUC on the selection month and on the A-like pairs
        def _gate_auc(lo, hi):
            te = gate_frame_from_pairs(
                df[(df.date >= lo) & (df.date <= hi)].copy())
            x = te[GATE_FEATURES].fillna(impute)
            if te.is_update.nunique() < 2 or len(te) < 30:
                return None
            from sklearn.metrics import roc_auc_score
            return _r(roc_auc_score(te.is_update,
                                    gate.predict_proba(x)[:, 1]))
        report["gate"]["auc_selection_2025_09"] = _gate_auc(*SEL_ERA)
        report["gate"]["auc_confirmatory_alike"] = _gate_auc(*A_LIKE)
        _log(f"[B1] gate AUC: 09={report['gate']['auc_selection_2025_09']} "
             f"alike={report['gate']['auc_confirmatory_alike']}")
        # threshold tuned on the selection month
        best = None
        for tau in np.arange(0.05, 0.96, 0.05):
            gmodes = _global_modes(labels, "2025-08-31")
            sep = rollout(labels, raw, "2025-08-31", SEL_ERA[1], gate,
                          modes, float(tau), impute=impute,
                          global_modes=gmodes)
            met = official_score(sep.y.to_numpy(int), sep.yhat.to_numpy(int))
            if best is None or met["score"] > best[0]:
                best = (met["score"], float(tau))
        report["threshold_selection"] = dict(tau=best[1], sep_score=_r(best[0]))
        _log(f"[B1] tau={best[1]:.2f} (sep score {best[0]:.2f})")
        # evaluate on the selection month and the confirmatory window
        for name, origin, end in (("selection_2025_09", "2025-08-31",
                                   SEL_ERA[1]),
                                  ("confirmatory_alike", A_LIKE_ORIGIN,
                                   A_LIKE[1])):
            gmodes = _global_modes(labels, origin)
            prog = rollout(labels, raw, origin, end, gate, modes, best[1],
                           impute=impute, global_modes=gmodes)
            met = evaluate(prog.y, prog.yhat, prog.date, prog.m, origin)
            pers = persistence_scores(labels, origin, end)
            pers_met = official_score(pers.y.to_numpy(int),
                                      pers.yhat.to_numpy(int))
            diag = teacher_forced_oracle_diagnostic(labels, origin, end)
            leads = (pd.to_datetime(prog.date) - pd.Timestamp(origin)).dt.days
            opened_by_lead = {}
            for lo, hi in ((1, 7), (8, 14), (15, 21), (22, 30), (31, 46),
                           (15, 46)):
                m = (leads >= lo) & (leads <= hi)
                if m.any():
                    opened_by_lead[f"{lo}-{hi}d"] = _r(prog.opened[m].mean())
            drift = dict(
                predicted_state_changes=int(prog.state_changed.sum()),
                state_change_rate=_r(prog.state_changed.mean()),
                gate_open_rate=_r(prog.opened.mean()),
                no_history_rows=int(prog.no_history.sum()))
            entry = dict(
                program=met,
                persistence=dict(score=_r(pers_met["score"]),
                                 segment_accuracy=_r(
                                     pers_met["segment_accuracy"]),
                                 short_mae=_r(pers_met["short_mae"]),
                                 long_mae=_r(pers_met["long_mae"])),
                teacher_forced_oracle_diagnostic=diag,
                gate_open_by_lead=opened_by_lead,
                state_drift=drift,
                program_vs_persistence=_r(met["score"]
                                          - pers_met["score"]))
            if name == "confirmatory_alike":
                keys = list(zip(prog.g, prog.m, prog.date))
                entry["same_row_baselines"] = load_same_row_baselines(
                    labels, "./runs_v3_nested/dense", origin, end, keys)
                entry["rollout_rows"] = int(len(prog))
            report[name] = entry
            _log(f"[B1] {name}: program {met['score']} vs persistence "
                 f"{pers_met['score']:.2f} (diag {diag['score']}); "
                 f"gate open {drift['gate_open_rate']}")
        # tau curves (selection-month protocol record + A-like diagnostic)
        tau_curve = {}
        for tau in np.arange(0.05, 0.81, 0.05):
            sep = rollout(labels, raw, "2025-08-31", SEL_ERA[1], gate,
                          modes, float(tau), impute=impute,
                          global_modes=_global_modes(labels, "2025-08-31"))
            met = official_score(sep.y.to_numpy(int), sep.yhat.to_numpy(int))
            tau_curve[f"{tau:.2f}"] = dict(
                score=_r(met["score"]), open_rate=_r(sep.opened.mean()),
                state_change_rate=_r(sep.state_changed.mean()))
        report["tau_curve_selection_month"] = tau_curve
        tau_curve_a = {}
        for tau in (0.05, 0.1, 0.2, 0.4, 0.8):
            gmodes = _global_modes(labels, A_LIKE_ORIGIN)
            prog = rollout(labels, raw, A_LIKE_ORIGIN, A_LIKE[1], gate,
                           modes, float(tau), impute=impute,
                           global_modes=gmodes)
            met = evaluate(prog.y, prog.yhat, prog.date, prog.m,
                           A_LIKE_ORIGIN)
            tau_curve_a[f"{tau:.2f}"] = dict(
                score=met["score"], acc=met["segment_accuracy"],
                open_rate=_r(prog.opened.mean()),
                state_change_rate=_r(prog.state_changed.mean()))
        report["tau_curve_alike_diagnostic"] = dict(
            note=("tau is selected on 2025-09; this A-like curve is "
                  "diagnostic only (window already exposed)"),
            curve=tau_curve_a)
        # negative control: shuffled calendar features in the gate
        rng = np.random.default_rng(11)
        gmodes = _global_modes(labels, A_LIKE_ORIGIN)
        ctrl = rollout(labels, raw, A_LIKE_ORIGIN, A_LIKE[1], gate, modes,
                       best[1], impute=impute, shuffle_calendar=True,
                       rng=rng, global_modes=gmodes)
        ctrl_met = evaluate(ctrl.y, ctrl.yhat, ctrl.date, ctrl.m,
                            A_LIKE_ORIGIN)
        report["negative_control_shuffled_calendar"] = ctrl_met
        _log(f"[B1] control (shuffled calendar): {ctrl_met['score']}")
    report["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(strict(report), indent=2, ensure_ascii=False,
                      allow_nan=False)
    out.write_text(text, encoding="utf8")
    json.loads(text)
    _log(f"[r12-b] wrote {args.out} ({report['runtime_s']}s)")
    _render_md(report, out.with_suffix(".md"))


def _render_md(report, path):
    lines = ["# R12-B 受限程序搜索（量化状态机，无泄漏重训）", "",
             f"- 运行 {report['runtime_s']}s（CPU）", ""]
    if "gate" in report:
        lines += [f"- 门控特征系数：{report['gate']['coef']}",
                  f"- 门控 AUC：09={report['gate'].get('auc_selection_2025_09')}"
                  f" alike={report['gate'].get('auc_confirmatory_alike')}",
                  f"- Δy 众数表：{report['gate']['modes']}",
                  f"- 阈值选择：{report['threshold_selection']}", ""]
    for name in ("selection_2025_09", "confirmatory_alike"):
        if name not in report:
            continue
        r = report[name]
        lines += [f"## {name}", "",
                  f"- 程序：score {r['program']['score']} / acc "
                  f"{r['program']['segment_accuracy']} / 15-46d "
                  f"{r['program']['per_lead_acc'].get('15-46d')}",
                  f"- persistence：score {r['persistence']['score']} / acc "
                  f"{r['persistence']['segment_accuracy']}",
                  f"- teacher-forced oracle 诊断："
                  f"{r['teacher_forced_oracle_diagnostic']['score']}",
                  f"- 门控开启率（按 lead）：{r.get('gate_open_by_lead')}",
                  f"- 状态漂移：{r.get('state_drift')}",
                  f"- 程序 − persistence：{r['program_vs_persistence']}", ""]
        if "same_row_baselines" in r:
            sr = r["same_row_baselines"]
            lines += [f"- 同 {sr.get('rows')} 行基线（full window "
                      f"{sr.get('full_window_rows')} 行，缺失键 "
                      f"{sr.get('missing_keys')}）：GBDT "
                      f"{(sr.get('gbdt') or {}).get('score')} / TM "
                      f"{(sr.get('tm') or {}).get('score')} / Mantis "
                      f"{(sr.get('mantis') or {}).get('score')} / jointrank "
                      f"{(sr.get('jointrank') or {}).get('score')}", ""]
    if "negative_control_shuffled_calendar" in report:
        c = report["negative_control_shuffled_calendar"]
        lines += [f"- 负控制（打乱日历）：score {c['score']} / acc "
                  f"{c['segment_accuracy']}", ""]
    path.write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
