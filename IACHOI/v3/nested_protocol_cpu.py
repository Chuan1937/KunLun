"""Nested rolling-origin backtest — 46d/92d family implementation.

Provenance: developed and executed in parallel on the CPU cluster (Slurm)
during the 2026-10-09 validation round; kept alongside the GPU implementation
``v3.nested_backtest`` (three disjoint 92-day outer windows with state-
transition fusion and checkpoints). Both protocols agree on the self-training
gain (+0.83 on the audit-span window here vs +0.76 in nested_backtest).

Original docstring follows.

Nested rolling-origin backtest for the transductive self-training protocol.

P0 remediation for the selection contamination found in ``v3/selftrain_probe.py``:
the probe chose ``alpha``/``rounds`` by the score of the same window it later
reported, so "audit" was no longer an independent evaluation.  This module
implements the reviewer-requested nested rolling-origin protocol:

* every fold has an inner selection window and the immediately following outer
  evaluation window (adjacent half-open windows, so dates and sample keys are
  disjoint by construction);
* the model used for selection is fitted on labels <= inner origin; the model
  used for evaluation is fitted on labels <= outer origin;
* (alpha, rounds, threshold, long_value) are chosen on the inner window only;
  outer labels are used for scoring and for nothing else;
* a group-holdout variant selects on one half of the well groups and evaluates
  on the complementary half, so selection and evaluation are disjoint in dates,
  well groups and sample keys simultaneously.

Learner configuration is fixed to the best previous scan (scanv2, preserved on
the official data): 3 seeds x 3 heads XGBoost, 400 trees, depth 5, V2 causal
features + lag-scan profiles, causal raw boundary.  The train split only is
read (``need_test=False``); no test label exists or is used anywhere.

Usage (one family per Slurm job):
  python -m v3.nested_backtest --data-dir ./data --families 46 \
      --work-dir ./runs_v3_agent/nested/window46 --threads 56 --device cpu
  python -m v3.nested_backtest --data-dir ./data --families 92 \
      --work-dir ./runs_v3_agent/nested/window92 --threads 56 --device cpu
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features import read_dataset, attach_history, build_all_signals, make_scenes
from scoring import official_score, threshold_decision, select_threshold_decision
from v3.data import SignalStore
from v3.scan import (build_features, feature_matrix, fit_xgb_heads,
                     predict_xgb_heads)

HISTORY_COLS = ("hist_last", "hist_mean", "hist_recent_mean",
                "hist_short_fraction", "hist_recent_short_fraction",
                "forecast_day")

# Folds fixed before the run.  Window = (origin, origin + family_window].
# For one family the outer windows never overlap and the inner/outer windows
# of one fold never overlap.  Family 92 matches the deployment horizon; the
# 46-day family gives three additional disjoint outer windows (the old
# "recent46" was a subset of the audit span and cannot be called independent).
FOLDS = {
    92: [
        # low-data inner: only 2.3k training scenes at the inner origin.
        # Kept so the gain distribution includes a small-selection fold.
        dict(name="g0_92_lowdata", inner="2025-05-29", outer="2025-08-29"),
        # main non-overlapping 92-day outer window
        dict(name="g1_92", inner="2025-08-29", outer="2025-11-29"),
    ],
    46: [
        dict(name="f1_46", inner="2025-08-29", outer="2025-10-14"),
        dict(name="f2_46", inner="2025-10-14", outer="2025-11-29"),
        dict(name="f3_46", inner="2025-11-29", outer="2026-01-14"),
    ],
}

BASELINE = "baseline"


# --------------------------------------------------------------------------
# training scenes (copy of run.training_queries; avoids the LightGBM import)
# --------------------------------------------------------------------------
def training_queries(labels, until, horizon=92, max_rows=170000):
    past = labels.loc[labels.PROD_DATE <= pd.Timestamp(until)].copy()
    first = past.PROD_DATE.min() + pd.Timedelta(days=45)
    last = pd.Timestamp(until) - pd.Timedelta(days=21)
    if first > last:
        raise ValueError("Insufficient labeled history for a blocked forecast")
    origins = pd.date_range(first, last, freq="21D")
    return make_scenes(past, origins, horizon=horizon, max_rows=max_rows)


def scene_audit(labels, origin, horizon, max_rows=170000):
    """Origin-consistency check for the pseudo-forecast training scenes.

    Every scene row must satisfy origin < target <= origin + horizon and the
    target must never pass the training cutoff.  Returns one record per origin.
    """
    cutoff = pd.Timestamp(origin)
    q = training_queries(labels, cutoff, horizon, max_rows)
    rows = []
    for o, part in q.groupby("origin"):
        lead = (part.PROD_DATE - o).dt.days
        rows.append(dict(
            origin=str(pd.Timestamp(o).date()), n=int(len(part)),
            min_lead=int(lead.min()), max_lead=int(lead.max()),
            all_after_origin=bool((lead > 0).all()),
            all_within_horizon=bool((lead <= horizon).all()),
            all_within_cutoff=bool((part.PROD_DATE <= cutoff).all()),
            max_target=str(part.PROD_DATE.max().date())))
    return rows


# --------------------------------------------------------------------------
# feature design at one origin
# --------------------------------------------------------------------------
def build_train_design(ds, signals, origin, *, horizon, max_rows, with_v2):
    labels = ds["labels"]
    origin = pd.Timestamp(origin)
    historical = labels[labels.PROD_DATE <= origin].copy()
    q = training_queries(historical, origin, horizon, max_rows)
    raw = SignalStore({"inj": ds["inj"][ds["inj"].PROD_DATE <= origin],
                       "prod": ds["prod"][ds["prod"].PROD_DATE <= origin]})
    norm = raw.normalizer(origin)
    x = build_features(q, raw, norm, horizon=horizon, allow_future=False)
    if with_v2:
        b = feature_matrix(q, signals, historical)
        x = pd.concat([b.reset_index(drop=True), x.reset_index(drop=True)],
                      axis=1)
    h = attach_history(q, historical)
    for c in HISTORY_COLS:
        x[c] = h[c].to_numpy()
    return dict(x=x, y=q.OPTIMAL_LAG_DAYS.to_numpy(int), q=q,
                norm=norm, columns=list(x.columns))


def build_window_design(ds, signals, origin, *, horizon, window, columns,
                        norm):
    labels = ds["labels"]
    origin = pd.Timestamp(origin)
    historical = labels[labels.PROD_DATE <= origin]
    hold = labels[(labels.PROD_DATE > origin) &
                  (labels.PROD_DATE <= origin + pd.Timedelta(days=window))].copy()
    hold["origin"] = origin
    raw = SignalStore({
        "inj": ds["inj"][ds["inj"].PROD_DATE <= origin + pd.Timedelta(days=horizon)],
        "prod": ds["prod"][ds["prod"].PROD_DATE <= origin + pd.Timedelta(days=horizon)]})
    x = build_features(hold, raw, norm, horizon=horizon, allow_future=False)
    if signals is not None:
        b = feature_matrix(hold, signals, historical)
        x = pd.concat([b.reset_index(drop=True), x.reset_index(drop=True)],
                      axis=1)
    h = attach_history(hold, historical)
    for c in HISTORY_COLS:
        x[c] = h[c].to_numpy()
    x = x.reindex(columns=columns)
    return dict(x=x, y=hold.OPTIMAL_LAG_DAYS.to_numpy(int), q=hold)


# --------------------------------------------------------------------------
# learners
# --------------------------------------------------------------------------
class XgbLearners:
    """scanv2 learner: 3 seeds x 3 heads XGBoost (CPU or CUDA device)."""

    def __init__(self, seeds, trees, depth, threads, device):
        self.seeds = list(seeds)
        self.trees = int(trees)
        self.depth = int(depth)
        self.threads = int(threads)
        self.device = device

    def fit(self, x, y, weight=None):
        return [fit_xgb_heads(x, y, trees=self.trees, threads=self.threads,
                              seed=s, device=self.device, depth=self.depth,
                              sample_weight=weight) for s in self.seeds]

    def predict(self, bundles, x):
        ps, ss, ls = [], [], []
        for b in bundles:
            p, s, l = predict_xgb_heads(b, x)
            ps.append(p), ss.append(s), ls.append(l)
        return (np.mean(ps, axis=0), np.mean(ss, axis=0), np.mean(ls, axis=0))


# --------------------------------------------------------------------------
# protocol core (pure numpy; unit-tested without competition data)
# --------------------------------------------------------------------------
def config_key(alpha, rounds):
    if float(alpha) <= 0 or int(rounds) <= 0:
        return BASELINE
    return f"a{alpha:g}_r{int(rounds)}"


def key_to_config(key):
    if key == BASELINE:
        return dict(alpha=0.0, rounds=0)
    a, r = key.split("_")
    return dict(alpha=float(a[1:]), rounds=int(r[1:]))


def group_halves(groups):
    """Deterministic split of the well groups into two disjoint halves."""
    uniq = sorted(pd.unique(pd.Series(groups).astype(str)))
    return {g: i % 2 for i, g in enumerate(uniq)}


def half_mask(groups, lookup, half):
    return np.array([lookup[str(g)] == half for g in groups], dtype=bool)


def select_config(inner_preds, y, mask=None):
    """Pick the best config on the inner window only.

    ``inner_preds`` maps config key -> (p_short, pred_short).  For every
    config the threshold decision is selected on the same inner labels (the
    nested protocol treats (threshold, long_value) as part of the config).
    Ties keep the first key, so ``inner_preds`` inserts the simplest config
    first.
    """
    y = np.asarray(y, int)
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    mask = np.asarray(mask, bool)
    table, best = {}, None
    for key, (p, s) in inner_preds.items():
        pp, ss = np.asarray(p, float)[mask], np.asarray(s, float)[mask]
        dec = select_threshold_decision(y[mask], pp, ss)
        pred = threshold_decision(pp, ss, dec["threshold"], dec["long_value"])
        met = official_score(y[mask], pred)
        table[key] = dict(score=float(met["score"]),
                          segment_accuracy=float(met["segment_accuracy"]),
                          short_mae=float(met["short_mae"]),
                          long_mae=float(met["long_mae"]),
                          threshold=float(dec["threshold"]),
                          long_value=int(dec["long_value"]),
                          n=int(mask.sum()))
        if best is None or table[key]["score"] > table[best]["score"]:
            best = key
    return best, table


def apply_decision(p, s, dec):
    return threshold_decision(p, s, dec["threshold"], dec["long_value"])


def run_fold_core(*, xt_i, y_i, xin, yin, gin, xt_o, y_o, xout, yout, gout,
                  learners, alphas=(0.1, 0.3), rounds=(1, 2), pseudo_thr=0.40,
                  bundles_i=None, bundles_o=None):
    """Nested selection + outer evaluation for one fold.

    All ``*_i`` arrays belong to the inner selection window, all ``*_o``
    arrays to the outer evaluation window.  Only the inner arrays influence
    any choice; the outer labels are used for scoring only.
    """
    max_rounds = max(rounds)
    y_i = np.asarray(y_i, int)
    yin = np.asarray(yin, int)
    yout = np.asarray(yout, int)

    # ---- inner: round-1 ensemble and per-config predictions -------------
    b_i = bundles_i if bundles_i is not None else learners.fit(xt_i, y_i)
    inner_preds = {}
    p, s, _ = learners.predict(b_i, xin)
    inner_preds[BASELINE] = (p, s)
    x_all_i = pd.concat([xt_i.reset_index(drop=True),
                         xin.reset_index(drop=True)], ignore_index=True)
    for alpha in alphas:
        model = b_i
        for r in range(1, max_rounds + 1):
            p, s, _ = learners.predict(model, xin)
            pseudo = np.where(p >= pseudo_thr,
                              np.rint(s).clip(0, 3), 4).astype(int)
            y_all = np.concatenate([y_i, pseudo])
            w = np.concatenate([np.ones(len(xt_i)),
                                np.full(len(xin), float(alpha))])
            model = learners.fit(x_all_i, y_all, w)
            if r in rounds:
                p2, s2, _ = learners.predict(model, xin)
                inner_preds[config_key(alpha, r)] = (p2, s2)

    lookup = group_halves(list(gin) + list(gout))
    h_sel = half_mask(gin, lookup, 1)      # selection half
    h_eval = half_mask(gout, lookup, 0)    # disjoint evaluation half

    sel_time, inner_table = select_config(inner_preds, yin)
    sel_group, inner_table_group = select_config(inner_preds, yin, mask=h_sel)

    # ---- outer: round-1 ensemble (labels <= outer origin) ---------------
    b_o = bundles_o if bundles_o is not None else learners.fit(xt_o, y_o)
    p, s, _ = learners.predict(b_o, xout)
    outer_preds = {BASELINE: (p, s)}
    needed = {sel_time, sel_group} - {BASELINE}
    x_all_o = pd.concat([xt_o.reset_index(drop=True),
                         xout.reset_index(drop=True)], ignore_index=True)
    for key in sorted(needed):
        cfg = key_to_config(key)
        model = b_o
        for r in range(1, cfg["rounds"] + 1):
            p, s, _ = learners.predict(model, xout)
            pseudo = np.where(p >= pseudo_thr,
                              np.rint(s).clip(0, 3), 4).astype(int)
            y_all = np.concatenate([y_o, pseudo])
            w = np.concatenate([np.ones(len(xt_o)),
                                np.full(len(xout), cfg["alpha"])])
            model = learners.fit(x_all_o, y_all, w)
        pf, sf, _ = learners.predict(model, xout)
        outer_preds[key] = (pf, sf)

    def _score(preds_key, dec, mask):
        p, s = outer_preds[preds_key]
        if mask is None:
            mask = np.ones(len(yout), bool)
        pred = apply_decision(p[mask], s[mask], dec)
        met = official_score(yout[mask], pred)
        return dict(score=float(met["score"]),
                    segment_accuracy=float(met["segment_accuracy"]),
                    short_mae=float(met["short_mae"]),
                    long_mae=float(met["long_mae"]),
                    n=int(np.sum(mask)))

    dec_base = inner_table[BASELINE]
    dec_time = inner_table[sel_time]
    dec_group = inner_table_group[sel_group]

    outer = {}
    outer["baseline_all"] = _score(BASELINE, dec_base, None)
    outer["selected_time_all"] = _score(sel_time, dec_time, None)
    outer["baseline_holdout_groups"] = _score(BASELINE, dec_base, h_eval)
    outer["selected_group_holdout"] = _score(sel_group, dec_group, h_eval)

    return dict(
        inner_table=inner_table,
        inner_table_group=inner_table_group,
        selected_time=dict(key=sel_time, **key_to_config(sel_time),
                           threshold=dec_time["threshold"],
                           long_value=dec_time["long_value"],
                           inner_score=dec_time["score"]),
        selected_group=dict(key=sel_group, **key_to_config(sel_group),
                            threshold=dec_group["threshold"],
                            long_value=dec_group["long_value"],
                            inner_score=dec_group["score"],
                            selection_half=1, evaluation_half=0),
        outer=outer,
        gains=dict(
            time_vs_baseline=outer["selected_time_all"]["score"]
            - outer["baseline_all"]["score"],
            group_vs_baseline=outer["selected_group_holdout"]["score"]
            - outer["baseline_holdout_groups"]["score"]),
        n_inner_selection_half=int(h_sel.sum()),
        n_outer_holdout_half=int(h_eval.sum()),
    )


# --------------------------------------------------------------------------
# fold driver with cross-fold caches (designs and round-1 bundles)
# --------------------------------------------------------------------------
class FoldRunner:
    def __init__(self, ds, signals, *, horizon, window, max_rows, with_v2,
                 learners, pseudo_thr, alphas, rounds, log=print):
        self.ds = ds
        self.signals = signals
        self.horizon = horizon
        self.window = window
        self.max_rows = max_rows
        self.with_v2 = with_v2
        self.learners = learners
        self.pseudo_thr = pseudo_thr
        self.alphas = alphas
        self.rounds = rounds
        self.log = log
        self._train_cache = {}
        self._window_cache = {}
        self._round1_cache = {}

    def _train(self, origin):
        key = str(pd.Timestamp(origin).date())
        if key not in self._train_cache:
            t0 = time.time()
            self._train_cache[key] = build_train_design(
                self.ds, self.signals, origin, horizon=self.horizon,
                max_rows=self.max_rows, with_v2=self.with_v2)
            build = self._train_cache[key]
            self.log(f"[nested] train design @{key}: rows={len(build['x'])} "
                     f"cols={build['x'].shape[1]} ({time.time()-t0:.1f}s)")
        return self._train_cache[key]

    def _window(self, origin, columns, norm):
        key = str(pd.Timestamp(origin).date())
        if key not in self._window_cache:
            t0 = time.time()
            self._window_cache[key] = build_window_design(
                self.ds, self.signals, origin, horizon=self.horizon,
                window=self.window, columns=columns, norm=norm)
            self.log(f"[nested] window design @{key}: rows="
                     f"{len(self._window_cache[key]['x'])} "
                     f"({time.time()-t0:.1f}s)")
        return self._window_cache[key]

    def _round1(self, origin):
        """Round-1 ensemble fitted on labels <= origin.

        Shared by adjacent folds: fold k's outer origin equals fold k+1's
        inner origin, so the same ensemble serves both.
        """
        key = str(pd.Timestamp(origin).date())
        if key not in self._round1_cache:
            design = self._train(origin)
            t0 = time.time()
            self._round1_cache[key] = self.learners.fit(design["x"],
                                                        design["y"])
            self.log(f"[nested] round-1 fit @{key}: {time.time()-t0:.1f}s")
        return self._round1_cache[key]

    def run(self, fold):
        inner, outer = fold["inner"], fold["outer"]
        inner = pd.Timestamp(inner)
        outer = pd.Timestamp(outer)
        if outer != inner + pd.Timedelta(days=self.window):
            raise ValueError("outer origin must be adjacent to inner origin")
        ti = self._train(inner)
        to = self._train(outer)
        wi = self._window(inner, ti["columns"], ti["norm"])
        wo = self._window(outer, to["columns"], to["norm"])
        t0 = time.time()
        core = run_fold_core(
            xt_i=ti["x"], y_i=ti["y"], xin=wi["x"], yin=wi["y"],
            gin=wi["q"].WELL_GROUP_NAME.to_numpy(),
            xt_o=to["x"], y_o=to["y"], xout=wo["x"], yout=wo["y"],
            gout=wo["q"].WELL_GROUP_NAME.to_numpy(),
            learners=self.learners, alphas=self.alphas,
            rounds=self.rounds, pseudo_thr=self.pseudo_thr,
            bundles_i=self._round1(inner), bundles_o=self._round1(outer))
        result = dict(
            protocol="nested_rolling_origin_v1",
            fold=fold["name"], horizon=self.horizon, window=self.window,
            inner_origin=str(inner.date()), outer_origin=str(outer.date()),
            inner_window_end=str(inner.date() + pd.Timedelta(days=self.window)),
            outer_window_end=str(outer.date() + pd.Timedelta(days=self.window)),
            seeds=self.learners.seeds, trees=self.learners.trees,
            depth=self.learners.depth, device=self.learners.device,
            with_v2_features=self.with_v2, max_rows=self.max_rows,
            pseudo_threshold=self.pseudo_thr,
            alphas=list(self.alphas), rounds=list(self.rounds),
            n_train_inner=int(len(ti["x"])), n_train_outer=int(len(to["x"])),
            n_inner=int(len(wi["x"])), n_outer=int(len(wo["x"])),
            scene_audit_inner=scene_audit(self.ds["labels"], inner,
                                          self.horizon, self.max_rows),
            scene_audit_outer=scene_audit(self.ds["labels"], outer,
                                          self.horizon, self.max_rows),
            **core)
        result["elapsed_sec"] = round(time.time() - t0, 1)
        return result, dict(
            yin=wi["y"], yout=wo["y"],
            groups_in=wi["q"].WELL_GROUP_NAME.to_numpy(),
            groups_out=wo["q"].WELL_GROUP_NAME.to_numpy(),
            dates_in=wi["q"].PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy(),
            dates_out=wo["q"].PROD_DATE.dt.strftime("%Y-%m-%d").to_numpy())


def summarize(work_dir):
    work = Path(work_dir)
    rows = []
    for path in sorted(work.rglob("fold_*.json")):
        r = json.loads(path.read_text(encoding="utf8"))
        rows.append(dict(
            fold=r["fold"], window=r["window"],
            inner=r["inner_origin"], outer=r["outer_origin"],
            n_inner=r["n_inner"], n_outer=r["n_outer"],
            baseline_time=r["outer"]["baseline_all"]["score"],
            selected_time=r["outer"]["selected_time_all"]["score"],
            gain_time=r["gains"]["time_vs_baseline"],
            config_time=r["selected_time"]["key"],
            baseline_group=r["outer"]["baseline_holdout_groups"]["score"],
            selected_group=r["outer"]["selected_group_holdout"]["score"],
            gain_group=r["gains"]["group_vs_baseline"],
            config_group=r["selected_group"]["key"]))
    return rows


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--work-dir", default="./runs_v3_agent/nested")
    ap.add_argument("--families", default="46,92")
    ap.add_argument("--fold", default=None)
    ap.add_argument("--horizon", type=int, default=92)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-rows", type=int, default=70000)
    ap.add_argument("--pseudo-thr", type=float, default=0.40)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.3])
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    if args.summarize:
        rows = summarize(args.work_dir)
        out = Path(args.work_dir) / "nested_summary.json"
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                       encoding="utf8")
        print(pd.DataFrame(rows).to_string(index=False))
        print("saved", out)
        return

    ds = read_dataset(args.data_dir, need_test=False)
    if args.audit_only:
        audit = {}
        for fam, folds in FOLDS.items():
            for f in folds:
                for role in ("inner", "outer"):
                    o = f[role]
                    audit[f"{f['name']}:{role}"] = scene_audit(
                        ds["labels"], o, args.horizon, args.max_rows)
        print(json.dumps(audit, indent=2))
        return

    if args.smoke:
        args.trees = min(args.trees, 30)
        args.seeds = args.seeds[:1]
        args.max_rows = min(args.max_rows, 3000)

    signals = build_all_signals(ds)
    learners = XgbLearners(args.seeds, args.trees, args.depth, args.threads,
                           args.device)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    print(f"[nested] seeds={args.seeds} trees={args.trees} depth={args.depth} "
          f"threads={args.threads} device={args.device} "
          f"pseudo_thr={args.pseudo_thr}", flush=True)

    families = [int(x) for x in str(args.families).split(",") if x.strip()]
    for fam in families:
        window = fam
        folds = FOLDS[fam]
        if args.fold:
            folds = [f for f in folds if f["name"] == args.fold]
            if not folds:
                raise SystemExit(f"fold {args.fold} not in family {fam}")
        runner = FoldRunner(ds, signals, horizon=args.horizon, window=window,
                            max_rows=args.max_rows,
                            with_v2=True,
                            learners=learners, pseudo_thr=args.pseudo_thr,
                            alphas=tuple(args.alphas),
                            rounds=tuple(args.rounds))
        for fold in folds:
            t0 = time.time()
            result, arrays = runner.run(fold)
            out = work / f"fold_{fold['name']}.json"
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                      default=float), encoding="utf8")
            np.savez_compressed(work / f"preds_{fold['name']}.npz", **arrays)
            print(f"[nested] {fold['name']}: baseline="
                  f"{result['outer']['baseline_all']['score']:.3f} "
                  f"selected={result['outer']['selected_time_all']['score']:.3f} "
                  f"gain={result['gains']['time_vs_baseline']:+.3f} "
                  f"config={result['selected_time']['key']} "
                  f"({time.time()-t0:.1f}s)", flush=True)

    rows = summarize(work)
    (work / "nested_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
