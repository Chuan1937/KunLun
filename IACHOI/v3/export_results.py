"""Export nested-backtest results into tracked, raw-data-free tables.

Reads the local (gitignored) work dir and writes:
  v3/results/nested_summary.csv
  v3/results/selection_table.csv
  v3/results/ablation_table.csv
  v3/results/nested_results_public.json   (strata reduced to per-indicator)
  v3/experiments.csv                      (registry rows, incl. failures)

Usage: python -m v3.export_results --work-dir runs_v3_nested/full
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "v3" / "results"
REGISTRY = ROOT / "v3" / "experiments.csv"


def _git_commit():
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=ROOT.parent, capture_output=True, text=True,
                             check=True).stdout.strip()
        branch = subprocess.run(["git", "branch", "--show-current"],
                                cwd=ROOT.parent, capture_output=True,
                                text=True, check=True).stdout.strip()
        return out, branch
    except Exception:
        return "", ""


def _trim_strata(strata):
    out = {}
    for key in ("indicator",):
        if key in strata:
            out[key] = strata[key]
    return out


def export(work_dir):
    work = Path(work_dir)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = work / "nested_summary.csv"
    selection = work / "selection_table.csv"
    ablation = work / "ablation_table.csv"
    for src, dst in ((summary, RESULTS / "nested_summary.csv"),
                     (selection, RESULTS / "selection_table.csv"),
                     (ablation, RESULTS / "ablation_table.csv")):
        if src.exists():
            (RESULTS / dst.name).write_text(src.read_text(encoding="utf8"),
                                            encoding="utf8")
    nested = json.loads((work / "nested_results.json").read_text(
        encoding="utf8"))
    public = dict(protocol=nested["protocol"], environment=nested["environment"],
                  state_info=nested.get("state_info", {}))
    public["results"] = []
    for r in nested["results"]:
        row = {k: v for k, v in r.items() if k != "strata"}
        row["indicator_strata"] = _trim_strata(r.get("strata", {})).get(
            "indicator", {})
        public["results"].append(row)
    (RESULTS / "nested_results_public.json").write_text(
        json.dumps(public, indent=2, ensure_ascii=False, default=float),
        encoding="utf8")
    commit, branch = _git_commit()
    from v3.experiment_registry import append_record
    for r in nested["results"]:
        append_record(dict(
            experiment_id=f"nested-{r['fold']}",
            git_commit=commit, branch=branch,
            date=nested["environment"].get("at", ""), model="scanv2_causal",
            feature_mode="v2+scan profiles", outer_window=r["fold"],
            inner_selection=r.get("selection_scope", ""),
            horizon=92, seeds="42,52,63", train_rows="",
            config=r["config"], fusion_w=r["fusion_w"],
            state_variant=r.get("state_variant", ""),
            score=round(r["score"], 4),
            segment_accuracy=round(r["segment_accuracy"], 4),
            short_mae=round(r["short_mae"], 4) if r["short_mae"] is not None
            else "",
            long_mae=round(r["long_mae"], 4) if r["long_mae"] is not None
            else "",
            persistence_score=round(r["persistence_score"], 4),
            gpu_peak_mib=r.get("gpu_peak_mib", ""),
            runtime_s=round(r.get("runtime_s", 0), 1),
            status="ok", notes="nested rolling-origin; inner-selected "
                               "hyperparameters; audit never used for selection"),
            path=str(REGISTRY))
    return public


def export_dl(work_dir):
    """Export the small-DL probe results (dl_eval.json) into tracked tables.

    The probe dir is ``<nested work dir>/../dl`` when the nested work dir is
    ``runs_v3_nested/full``; pass it explicitly if it differs.
    """
    work = Path(work_dir)
    eval_path = work / "dl_eval.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"no DL evaluation at {eval_path}")
    data = json.loads(eval_path.read_text(encoding="utf8"))
    meta_path = work / "dl_meta.json"
    meta = (json.loads(meta_path.read_text(encoding="utf8"))
            if meta_path.exists() else [])
    RESULTS.mkdir(parents=True, exist_ok=True)
    import csv
    rows = []
    for r in data["results"]:
        rows.append(dict(
            fold=r["fold"], scope="outer",
            model=r["model"], xgb_config=r["xgb_config"],
            fusion_w=r["fusion_w"], decision_thr=r["threshold"],
            decision_long=r["long_value"], score=round(r["score"], 4),
            segment_accuracy=round(r["segment_accuracy"], 4),
            short_mae=(round(r["short_mae"], 4)
                       if r["short_mae"] is not None else ""),
            long_mae=(round(r["long_mae"], 4)
                      if r["long_mae"] is not None else ""),
            inner=",".join(r.get("inner", [])),
            protocol="inner-selected decision; outer labels read once"))
    for s in data.get("summary", []):
        rows.append(dict(
            fold=s["fold"], scope=s["scope"],
            model=s["model"], xgb_config=s["xgb_config"],
            fusion_w=s["fusion_w"], decision_thr=s["threshold"],
            decision_long=s["long_value"], score=round(s["score"], 4),
            segment_accuracy=round(s["segment_accuracy"], 4),
            short_mae=(round(s["short_mae"], 4)
                       if s["short_mae"] is not None else ""),
            long_mae=(round(s["long_mae"], 4)
                      if s["long_mae"] is not None else ""),
            inner=",".join(s.get("inner", [])),
            protocol="candidate assessed with inner-only decisions"))
    with (RESULTS / "dl_eval.csv").open("w", encoding="utf8",
                                        newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    commit, branch = _git_commit()
    from v3.experiment_registry import append_record
    for s in data.get("summary", []):
        m = next((x for x in meta if x["name"] == s["fold"]), {})
        append_record(dict(
            experiment_id=f"dl-{s['fold']}",
            git_commit=commit, branch=branch,
            date=data.get("date", ""),
            model=("small_patch_dualstream_transformer"
                   if s["model"] == "dl" else "dl+xgb_prob_fusion"),
            feature_mode="causal 96d sequences, v2 norm",
            outer_window=s["fold"],
            inner_selection=s["scope"] + "," + ",".join(s.get("inner", [])),
            horizon=92, seeds=str(m.get("seed", 42)),
            train_rows=str(m.get("n_train", "")),
            config=s["xgb_config"], fusion_w=s["fusion_w"],
            state_variant="", score=round(s["score"], 4),
            segment_accuracy=round(s["segment_accuracy"], 4),
            short_mae=(round(s["short_mae"], 4)
                       if s["short_mae"] is not None else ""),
            long_mae=(round(s["long_mae"], 4)
                      if s["long_mae"] is not None else ""),
            persistence_score="", gpu_peak_mib=m.get("gpu_peak_torch_mib", ""),
            runtime_s=round(m.get("runtime_s", 0), 1),
            status="negative", notes="small DL probe; below GBDT baseline on "
                                     "F2/F3 alone and in fusion; AMP+accum, "
                                     "single model per GPU, <=0.6GB torch "
                                     "peak; detailed rows in "
                                     "v3/results/dl_eval.csv"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="runs_v3_nested/full")
    ap.add_argument("--dl-only", action="store_true",
                    help="export only the DL probe results "
                         "(work-dir points at the DL probe dir)")
    args = ap.parse_args()
    if args.dl_only:
        rows = export_dl(args.work_dir)
        print(json.dumps({"dl_rows": len(rows)}, indent=2))
        return
    public = export(args.work_dir)
    print(json.dumps({"folds": [r["fold"] + ":" + str(round(r["score"], 2))
                                for r in public["results"]]}, indent=2))


if __name__ == "__main__":
    main()
