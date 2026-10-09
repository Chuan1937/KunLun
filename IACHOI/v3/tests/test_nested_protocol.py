"""Tests for the nested rolling-origin protocol, state transition model,
submission portability and generated docs (P0 fixes of the V3 review)."""
from __future__ import annotations
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------
# nested fold protocol
# --------------------------------------------------------------------------
def test_outer_folds_are_pairwise_disjoint():
    from v3.nested_backtest import DEFAULT_FOLDS, HORIZON
    spans = [(name, pd.Timestamp(origin),
              pd.Timestamp(origin) + pd.Timedelta(days=HORIZON))
             for name, origin in DEFAULT_FOLDS]
    assert len(spans) >= 3
    for (n1, s1, e1), (n2, s2, e2) in zip(spans, spans[1:]):
        # evaluation windows sit on disjoint day ranges
        assert e1 <= s2, f"{n1} and {n2} evaluation windows overlap"
    # no window is a subset of another
    for i, (n1, s1, e1) in enumerate(spans):
        for n2, s2, e2 in spans[i + 1:]:
            assert not (s2 <= s1 and e1 <= e2)
            assert not (s1 <= s2 and e2 <= e1)


def test_config_grid_covers_requested_ablation():
    from v3.nested_backtest import CONFIGS, config_key
    alphas = {c["alpha"] for c in CONFIGS}
    rounds = {c["rounds"] for c in CONFIGS}
    assert {0.0, 0.1, 0.3} <= alphas
    assert {0, 1, 2} <= rounds
    keys = {config_key(c) for c in CONFIGS}
    assert "a0_r0" in keys
    # every key is unique
    assert len(keys) == len(CONFIGS)
    ah = [c for c in CONFIGS if c["alpha"] > 0]
    sh_r2 = [c for c in ah if c["rounds"] == 2]
    sh_r1 = [c for c in ah if c["rounds"] == 1]
    assert all(config_key(c) in keys for c in sh_r1 + sh_r2)
    assert any(c["alpha"] == 0.1 for c in ah) and any(c["alpha"] == 0.3
                                                      for c in ah)


def test_selection_tie_prefers_parsimony():
    from v3.nested_backtest import variant_rank
    assert variant_rank("(1.0, 0.0)") < variant_rank("(3.0, 0.0)")
    assert variant_rank("(3.0, 0.0)") < variant_rank("(3.0, 0.03)")


# --------------------------------------------------------------------------
# state transition model
# --------------------------------------------------------------------------
def _synthetic_dataset(days=170, groups=("G1", "G2"), seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    inj_rows, prod_rows, label_rows = [], [], []
    for g in groups:
        vol = rng.gamma(2.0, 12.0, size=days)
        for d, v in zip(dates, vol):
            inj_rows.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}-I1",
                                 PROD_DATE=d, INJ_VOL_DAILY=v,
                                 INJ_LIQ_DAILY=v * 0.9,
                                 STEAM_INJ_PRES=1.0 + 0.1 * (d.day % 5),
                                 WH_TEMP=200 + 5 * (d.day % 3)))
            prod_rows.append(dict(WELL_GROUP_NAME=g, WELL_NAME=f"{g}-P1",
                                  PROD_DATE=d, LIQ_PROD_DAILY=20 + v * 0.2,
                                  OIL_PROD_DAILY=5 + v * 0.05,
                                  WATER_CUT=0.5, WH_TEMP=60.0,
                                  MAX_TUBING_PRES=8.0))
    # label series: alternating short/long runs, observed every 2 days
    for g in groups:
        for ind in ("LIQ_PROD_DAILY", "WATER_CUT"):
            seg = "short"
            left = rng.integers(4, 9)
            for i, d in enumerate(dates):
                if i % 2 == 1:
                    continue
                if left <= 0:
                    seg = "long" if seg == "short" else "short"
                    left = int(rng.integers(4, 12))
                left -= 1
                val = int(rng.integers(0, 4)) if seg == "short" \
                    else int(rng.integers(4, 46))
                label_rows.append(dict(WELL_GROUP_NAME=g, PROD_DATE=d,
                                       PROD_INDICATOR=ind,
                                       INJ_INDICATOR="INJ_VOL_DAILY",
                                       OPTIMAL_LAG_DAYS=val))
    ds = dict(inj=pd.DataFrame(inj_rows), prod=pd.DataFrame(prod_rows),
              labels=pd.DataFrame(label_rows).sort_values("PROD_DATE")
              .reset_index(drop=True))
    return ds


def test_hazard_only_reads_labels_at_or_before_origin():
    from v3.state_transition import HazardModel, build_raw_store
    ds = _synthetic_dataset()
    origin = ds["labels"].PROD_DATE.max() - pd.Timedelta(days=40)
    queries = ds["labels"][(ds["labels"].PROD_DATE > origin) &
                           (ds["labels"].PROD_DATE <=
                            origin + pd.Timedelta(days=40))].copy()
    queries["origin"] = origin
    hist = ds["labels"][ds["labels"].PROD_DATE <= origin]
    raw = build_raw_store(ds, origin + pd.Timedelta(days=40))
    model = HazardModel()
    model.fit(hist, raw, origin, device="cpu", trees=20, seed=1)
    p_hist = model.predict_rows(hist, raw, origin, queries)
    # passing the full label table (with future rows) must not change anything
    p_full = model.predict_rows(ds["labels"], raw, origin, queries)
    np.testing.assert_allclose(p_hist, p_full)


def test_hazard_ignores_raw_after_horizon():
    from v3.state_transition import HazardModel, build_raw_store
    ds = _synthetic_dataset()
    origin = ds["labels"].PROD_DATE.max() - pd.Timedelta(days=40)
    hist = ds["labels"][ds["labels"].PROD_DATE <= origin]
    queries = ds["labels"][(ds["labels"].PROD_DATE > origin) &
                           (ds["labels"].PROD_DATE <=
                            origin + pd.Timedelta(days=40))].copy()
    queries["origin"] = origin
    raw = build_raw_store(ds, origin + pd.Timedelta(days=40))
    model = HazardModel()
    model.fit(hist, raw, origin, device="cpu", trees=20, seed=1)
    p_a = model.predict_rows(hist, raw, origin, queries)
    # perturb raw rows after origin+horizon; backward-looking features must
    # leave the predictions unchanged.
    ds2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ds.items()}
    late = ds2["inj"].PROD_DATE > origin + pd.Timedelta(days=40)
    for col in ("INJ_VOL_DAILY", "INJ_LIQ_DAILY", "STEAM_INJ_PRES", "WH_TEMP"):
        ds2["inj"].loc[late, col] = ds2["inj"].loc[late, col] * 50 + 123.0
    raw2 = build_raw_store(ds2, origin + pd.Timedelta(days=40))
    p_b = model.predict_rows(hist, raw2, origin, queries)
    np.testing.assert_allclose(p_a, p_b)


def test_hazard_save_load_roundtrip(tmp_path):
    from v3.state_transition import HazardModel, build_raw_store
    ds = _synthetic_dataset()
    origin = ds["labels"].PROD_DATE.max() - pd.Timedelta(days=30)
    hist = ds["labels"][ds["labels"].PROD_DATE <= origin]
    queries = ds["labels"][(ds["labels"].PROD_DATE > origin) &
                           (ds["labels"].PROD_DATE <=
                            origin + pd.Timedelta(days=30))].copy()
    queries["origin"] = origin
    raw = build_raw_store(ds, origin + pd.Timedelta(days=30))
    model = HazardModel()
    model.fit(hist, raw, origin, device="cpu", trees=20, seed=1)
    p1 = model.predict_rows(hist, raw, origin, queries)
    model.save(tmp_path / "models")
    loaded = HazardModel.load(tmp_path / "models")
    p2 = loaded.predict_rows(hist, raw, origin, queries)
    np.testing.assert_allclose(p1, p2)


# --------------------------------------------------------------------------
# docs generated from meta
# --------------------------------------------------------------------------
def _meta(**over):
    meta = dict(origin="2026-02-28", horizon=92, bidirectional=False,
                with_v2_features=True, seeds=[42, 52, 62], trees=400,
                depth=5, features=["a", "b"], self_train_alpha=0.0,
                self_train_rounds=0, decision={"threshold": 0.4,
                                               "long_value": 4,
                                               "use_long_head": False})
    meta.update(over)
    return meta


def test_generated_readme_follows_meta_causal_threshold():
    from v3.gen_docs import render_readme
    text = render_readme(_meta())
    assert "因果" in text
    assert "threshold=0.4" in text
    assert "长段取值=4" in text
    assert "双向模型" not in text


def test_generated_readme_follows_meta_bidirectional_and_fusion():
    from v3.gen_docs import render_readme
    text = render_readme(_meta(
        bidirectional=True, self_train_alpha=0.3, self_train_rounds=2,
        state_fusion=dict(weight=0.25, scale=3.0, floor=0.03,
                          trees=200)))
    assert "双向" in text
    assert "α=0.3" in text
    assert "w=0.25" in text


def test_generated_readme_unwraps_nested_decision_record():
    from v3.gen_docs import render_readme
    nested_decision = dict(
        fold="F3", config="a0.3_r2_p0.4", fusion_w=0.25,
        decision=dict(threshold=0.3, long_value=5, use_long_head=False),
        selection_scope="inner:F1,F2")
    text = render_readme(_meta(decision=nested_decision))
    assert "threshold=0.3" in text
    assert "长段取值=5" in text


# --------------------------------------------------------------------------
# portable submission verification
# --------------------------------------------------------------------------
def _write_fake_package(sub_root: Path, data_dir: Path, rows=6):
    sub_root.mkdir(parents=True, exist_ok=True)
    (data_dir / "test").mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(dict(
        WELL_GROUP_NAME=["G1"] * rows,
        PROD_DATE=pd.date_range("2026-03-01", periods=rows).strftime("%Y/%m/%d"),
        INJ_INDICATOR=["INJ_VOL_DAILY"] * rows,
        PROD_INDICATOR=["LIQ_PROD_DAILY"] * rows))
    template.to_csv(data_dir / "test" / "test_optimal_lag_days.csv",
                    index=False, encoding="utf-8-sig", lineterminator="\r\n")
    predict_py = (
        "import argparse\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data_dir', '--data-dir', required=True)\n"
        "ap.add_argument('--output', required=True)\n"
        "a = ap.parse_args()\n"
        "t = pd.read_csv(Path(a.data_dir) / 'test' /"
        " 'test_optimal_lag_days.csv', encoding='utf-8-sig')\n"
        "t['OPTIMAL_LAG_DAYS'] = 1\n"
        "t.to_csv(a.output, index=False, encoding='utf-8-sig',"
        " lineterminator='\\r\\n')\n")
    (sub_root / "predict.py").write_text(predict_py, encoding="utf8")
    result = template.copy()
    result["OPTIMAL_LAG_DAYS"] = 1
    csv_path = sub_root / "generated.csv"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig",
                  lineterminator="\r\n")
    with zipfile.ZipFile(sub_root / "result.zip", "w") as z:
        z.write(csv_path, arcname="test_optimal_lag_days.csv")
    with zipfile.ZipFile(sub_root / "submission_code.zip", "w") as z:
        z.write(sub_root / "predict.py", arcname="predict.py")
    return sub_root


def test_training_scene_origins_and_targets_are_consistent():
    """Pseudo-forecast scenes: targets strictly after origin, inside horizon,
    never past the fold cutoff; origins on the 21-day stride grid."""
    from run import training_queries
    ds = _synthetic_dataset()
    labels = ds["labels"]
    until = labels.PROD_DATE.max() - pd.Timedelta(days=40)
    q = training_queries(labels, until, horizon=92, max_rows=100000)
    origins = pd.to_datetime(q["origin"]).unique()
    origins = np.sort(origins)
    # stride grid: consecutive origins differ by exactly 21 days
    if len(origins) > 1:
        deltas = np.diff(origins).astype("timedelta64[D]").astype(int)
        assert set(np.unique(deltas)) <= {21}
    # every target after its own origin and inside the horizon
    gap = (pd.to_datetime(q.PROD_DATE) - pd.to_datetime(q["origin"])).dt.days
    assert (gap > 0).all()
    assert (gap <= 92).all()
    # training scene targets never reach past the fold cutoff
    assert (pd.to_datetime(q.PROD_DATE) <= until).all()
    # and no label after the cutoff leaks into the scenes
    assert (q.merge(labels, on=["WELL_GROUP_NAME", "PROD_INDICATOR",
                                "PROD_DATE"], how="left")
            .OPTIMAL_LAG_DAYS_y.notna().all())


def test_checkpoint_roundtrip(tmp_path):
    import argparse
    from v3 import nested_backtest as nb

    class Fold:
        pass

    fold = Fold()
    fold.name = "X"
    fold.origin = pd.Timestamp("2025-06-01")
    fold.xt = np.zeros((10, 3))
    fold.xw = np.zeros((4, 3))
    fold.runtime_s = 1.5
    fold.gpu_peak_mib = 123
    args = argparse.Namespace(seeds=[42], trees=5, depth=2, max_bin=16,
                              with_v2=True, horizon=92, state_fusion=True)
    n = 4
    preds = {"y": np.arange(n), "persistence": np.ones(n),
             "meta": dict(group=np.array(["G1"] * n),
                          indicator=np.array(["I1"] * n),
                          date=np.array(["2025-06-02"] * n))}
    for cfg in nb.CONFIGS:
        ckey = nb.config_key(cfg)
        preds[ckey] = dict(p=np.full(n, 0.2), s=np.full(n, 1.0),
                           l=np.full(n, 9.0))
    probs = {v: np.full(n, 0.3) for v in nb.STATE_VARIANTS}
    ckpt = tmp_path / "ckpt_X"
    nb.save_checkpoint(ckpt.with_suffix(".npz"),
                       ckpt.with_suffix(".json"), fold, preds, probs,
                       {"rows": 1}, args)
    loaded = nb.load_checkpoint(ckpt.with_suffix(".npz"),
                                ckpt.with_suffix(".json"), fold, args)
    assert loaded is not None
    loaded_preds, loaded_probs, loaded_info = loaded
    np.testing.assert_allclose(loaded_preds["y"], preds["y"])
    np.testing.assert_allclose(
        loaded_preds[nb.config_key(nb.CONFIGS[-1])]["p"],
        preds[nb.config_key(nb.CONFIGS[-1])]["p"])
    assert loaded_preds["meta"]["group"].tolist() == ["G1"] * n
    np.testing.assert_allclose(loaded_probs[(1.0, 0.0)],
                               probs[(1.0, 0.0)])
    assert loaded_info == {"rows": 1}
    # parameter mismatch refuses to load
    args2 = argparse.Namespace(**{**vars(args), "trees": 6})
    assert nb.load_checkpoint(ckpt.with_suffix(".npz"),
                              ckpt.with_suffix(".json"), fold, args2) is None


def test_verify_submission_default_tmpdir_and_cpu_fallback(tmp_path):
    data_dir = tmp_path / "data"
    sub_root = _write_fake_package(tmp_path / "sub", data_dir)
    report_path = sub_root / "verification.json"
    proc = subprocess.run(
        [sys.executable, "-m", "v3.verify_submission",
         "--submission-dir", str(sub_root), "--data-dir", str(data_dir),
         "--out", str(report_path), "--expected-rows", "6", "--force-cpu"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(report_path.read_text(encoding="utf8"))
    assert report["pass"] is True
    assert report["byte_identical"] is True
    assert report["force_cpu"] is True
    assert not report["work_dir"].startswith("/tmp/opencode")
    assert Path(report["work_dir"]).exists() is False  # cleaned up
