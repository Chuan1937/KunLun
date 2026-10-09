"""Build the final submission package from the nested-selected configuration.

Reads ``<nested-work>/decisions/final_decision.json`` (the most recent outer
fold's *inner-only* selection), trains the final model on all labels up to the
official origin, applies the selected self-training / state-fusion settings,
packs the portable bundle and runs the independent reproduction check twice
(default tempdir and CPU fallback).

Usage:
    python -m v3.submit_from_nested --nested-work runs_v3_nested/full \
        --work-dir runs_v3_nested/final --data-dir ./data
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.run(list(map(str, cmd)), cwd=str(ROOT), text=True,
                          **kw)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd[0]}")
    return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--nested-work", default="runs_v3_nested/full")
    ap.add_argument("--work-dir", default="runs_v3_nested/final")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62])
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--max-bin", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nested-results", default=None)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    nested = Path(args.nested_work)
    decision = json.loads((nested / "decisions" / "final_decision.json")
                          .read_text(encoding="utf8"))
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    decision_copy = work / "nested_decision.json"
    decision_copy.write_text(json.dumps(decision, indent=2, ensure_ascii=False),
                             encoding="utf8")
    nested_results = args.nested_results or str(
        Path(args.nested_work) / "nested_results.json")
    cmd = [args.python, "-m", "v3.scan_final", "train",
           "--data-dir", args.data_dir, "--work-dir", str(work),
           "--decision-json", str(decision_copy),
           "--seeds", *map(str, args.seeds), "--trees", str(args.trees),
           "--depth", str(args.depth), "--max-bin", str(args.max_bin),
           "--threads", str(args.threads), "--device", args.device,
           "--with-v2-features",
           "--selftrain-alpha", str(decision["alpha"]),
           "--selftrain-rounds", str(max(1, decision["rounds"]))
           if decision["alpha"] else "0"]
    fusion_w = float(decision.get("fusion_w") or 0.0)
    if fusion_w > 0:
        variant = decision.get("state_variant", "(1.0, 0.0)")
        scale, floor = (float(x) for x in
                        variant.strip("()").split(","))
        cmd += ["--state-fusion-weight", str(fusion_w),
                "--hazard-scale", str(scale), "--hazard-floor", str(floor)]
    run(cmd)
    run([args.python, "-m", "v3.scan_final", "predict",
         "--data-dir", args.data_dir, "--work-dir", str(work)])
    run([args.python, "-m", "v3.scan_final", "pack", "--work-dir", str(work),
         "--nested-results", str(nested_results)])
    sub = work / "submission"
    run([args.python, "-m", "v3.verify_submission",
         "--submission-dir", str(sub), "--data-dir", args.data_dir,
         "--out", str(sub / "verification.json")])
    run([args.python, "-m", "v3.verify_submission",
         "--submission-dir", str(sub), "--data-dir", args.data_dir,
         "--force-cpu", "--out", str(sub / "verification_cpu.json")])
    print("\n[final] decision used:", json.dumps(decision, ensure_ascii=False))
    print("[final] packages:", sub / "result.zip", sub / "submission_code.zip")


if __name__ == "__main__":
    main()
