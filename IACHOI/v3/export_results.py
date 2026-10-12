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


def export_dl(work_dir, out_name="dl_eval.csv", run_label="dl",
              model_name="small_patch_dualstream_transformer"):
    """Export a small-DL probe (dl_eval.json) into tracked tables.

    ``work_dir`` is the DL probe work dir; ``out_name``/``run_label``/
    ``model_name`` let the same routine export other architectures.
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
    with (RESULTS / out_name).open("w", encoding="utf8",
                                   newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    commit, branch = _git_commit()
    from v3.experiment_registry import append_record
    for s in data.get("summary", []):
        m = next((x for x in meta if x["name"] == s["fold"]), {})
        append_record(dict(
            experiment_id=f"{run_label}-{s['fold']}",
            git_commit=commit, branch=branch,
            date=data.get("date", ""),
            model=(model_name if s["model"] == "dl"
                   else f"{run_label}+xgb_prob_fusion"),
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
                                     f"v3/results/{out_name}"))
    return rows


def export_timemoe(work_dir, append_registry=True, out_name="timemoe_eval.csv",
                   id_prefix="timemoe", model_prefix="timemoe",
                   feature_mode="TimeMoE-50M hidden states + PCA256 "
                                "(+v2 tabular)",
                   eval_file="timemoe_eval.json"):
    """Export the Time-MoE joint candidate evaluation into tracked tables."""
    work = Path(work_dir)
    eval_path = work / eval_file
    if not eval_path.exists():
        raise FileNotFoundError(f"no evaluation at {eval_path}")
    data = json.loads(eval_path.read_text(encoding="utf8"))
    meta_path = work / "timemoe_ckpt_meta.json"
    meta = (json.loads(meta_path.read_text(encoding="utf8"))
            if meta_path.exists() else [])
    RESULTS.mkdir(parents=True, exist_ok=True)
    import csv
    ref = {}
    abl = RESULTS / "ablation_table.csv"
    if abl.exists():
        with abl.open(encoding="utf8", newline="") as fh:
            for row in csv.DictReader(fh):
                score = float(row["score"])
                if score > ref.get(row["fold"], ("", -1e9))[1]:
                    ref[row["fold"]] = (row["config"], score)
    columns = ["fold", "scope", "candidate", "decision_thr", "decision_long",
               "score", "segment_accuracy", "short_as_long_rate",
               "long_as_short_rate", "short_mae", "long_mae", "inner",
               "gbdt_reference_config", "gbdt_reference_score", "protocol"]
    rows = []
    for r in data["rows"]:
        cfg, best = ref.get(r["fold"], ("", ""))
        rows.append(dict(
            fold=r["fold"], scope="outer", candidate=r["candidate"],
            decision_thr=r["threshold"], decision_long=r["long_value"],
            score=r["score"], segment_accuracy=r["segment_accuracy"],
            short_as_long_rate=r.get("short_as_long_rate", ""),
            long_as_short_rate=r.get("long_as_short_rate", ""),
            short_mae=r["short_mae"] if r["short_mae"] is not None else "",
            long_mae=r["long_mae"] if r["long_mae"] is not None else "",
            inner=r["inner"], gbdt_reference_config=cfg,
            gbdt_reference_score=(round(best, 4) if best != "" else ""),
            protocol="inner-selected decision; outer labels read once"))
    for s in data["summary"]:
        cfg, best = ref.get(s["fold"], ("", ""))
        rows.append(dict(
            fold=s["fold"], scope=s["scope"], candidate=s["candidate"],
            decision_thr=s["threshold"], decision_long=s["long_value"],
            score=s["score"], segment_accuracy=s["segment_accuracy"],
            short_as_long_rate=s.get("short_as_long_rate", ""),
            long_as_short_rate=s.get("long_as_short_rate", ""),
            short_mae=s["short_mae"] if s["short_mae"] is not None else "",
            long_mae=s["long_mae"] if s["long_mae"] is not None else "",
            inner=s["inner"], gbdt_reference_config=cfg,
            gbdt_reference_score=(round(best, 4) if best != "" else ""),
            protocol="candidates ranked by leave-one-inner-out mean; "
                     "outer scored once"))
    with (RESULTS / out_name).open("w", encoding="utf8",
                                   newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if not append_registry:
        return rows
    commit, branch = _git_commit()
    from v3.experiment_registry import append_record
    for s in data["summary"]:
        if s["scope"] != "selected":
            continue
        cfg, best = ref.get(s["fold"], ("", None))
        gain = None if best in (None, "") else s["score"] - best
        m = next((x for x in meta if x["name"] == s["fold"]), {})
        append_record(dict(
            experiment_id=f"{id_prefix}-{s['fold']}",
            git_commit=commit, branch=branch,
            date=data.get("date", ""),
            model=f"{model_prefix}_frozen_features->{s['candidate']}",
            feature_mode=feature_mode,
            outer_window=s["fold"],
            inner_selection="selected," + s["inner"],
            horizon=92, seeds="42,52,62",
            train_rows=str(m.get("n_train", "")),
            config="a0_r0", fusion_w="", state_variant="",
            score=s["score"], segment_accuracy=s["segment_accuracy"],
            short_mae=s["short_mae"] if s["short_mae"] is not None else "",
            long_mae=s["long_mae"] if s["long_mae"] is not None else "",
            persistence_score="",
            gpu_peak_mib=m.get("gpu_peak_torch_mib", ""),
            runtime_s=m.get("runtime_s", ""),
            status=("ok" if gain is not None and gain > 0 else "negative"),
            notes=f"inner-selected outer score {s['score']:.2f} vs best "
                  f"same-protocol GBDT {best if best else 'n/a'} "
                  f"({cfg}); detailed rows in v3/results/{out_name}"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="runs_v3_nested/full")
    ap.add_argument("--dl-only", action="store_true",
                    help="export only the DL probe results "
                         "(work-dir points at the DL probe dir)")
    ap.add_argument("--timemoe-only", action="store_true",
                    help="export only the Time-MoE joint evaluation "
                         "(work-dir points at the Time-MoE probe dir)")
    ap.add_argument("--no-registry", action="store_true",
                    help="skip appending registry rows")
    ap.add_argument("--out-name", default="dl_eval.csv")
    ap.add_argument("--run-label", default="dl")
    ap.add_argument("--model-name",
                    default="small_patch_dualstream_transformer")
    ap.add_argument("--feature-mode", default=None,
                    help="override feature_mode for registry rows")
    ap.add_argument("--eval-file", default="timemoe_eval.json")
    args = ap.parse_args()
    if args.timemoe_only:
        kwargs = dict(out_name=args.out_name, id_prefix=args.run_label,
                      model_prefix=args.model_name,
                      eval_file=args.eval_file)
        if args.feature_mode:
            kwargs["feature_mode"] = args.feature_mode
        rows = export_timemoe(args.work_dir,
                              append_registry=not args.no_registry, **kwargs)
        print(json.dumps({"timemoe_rows": len(rows)}, indent=2))
        return
    if args.dl_only:
        rows = export_dl(args.work_dir, args.out_name, args.run_label,
                         args.model_name)
        print(json.dumps({"dl_rows": len(rows)}, indent=2))
        return
    public = export(args.work_dir)
    print(json.dumps({"folds": [r["fold"] + ":" + str(round(r["score"], 2))
                                for r in public["results"]]}, indent=2))


if __name__ == "__main__":
    main()
