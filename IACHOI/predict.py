"""Reproducible contest entry point for submission_code.zip.

Usage: python predict.py --data_dir /path/to/data --output /path/to/output.csv
This deliberately fails on missing/corrupt models; it does not silently emit
fallback results.
"""
import argparse
import shutil
from pathlib import Path

from features import read_dataset, build_all_signals
from run import predict as run_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", "--data-dir", default="./data")
    ap.add_argument("--output", default="./test_optimal_lag_days.csv")
    ap.add_argument("--model_dir", "--model-dir", default=None)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    model_dir = Path(args.model_dir).resolve() if args.model_dir else root / "models"
    work = model_dir.parent
    ds = read_dataset(args.data_dir, need_test=True)
    signals = build_all_signals(ds)
    run_predict(argparse.Namespace(work_dir=str(work)), ds, signals)
    src = work / "submission" / "test_optimal_lag_days.csv"
    dst = Path(args.output).resolve()
    if dst.exists() and dst.is_dir():
        dst = dst / "test_optimal_lag_days.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst != src.resolve():
        shutil.copyfile(src, dst)
    result_zip = work / "submission" / "result.zip"
    if result_zip.parent != dst.parent:
        shutil.copyfile(result_zip, dst.parent / "result.zip")
    print(f"[predict] produced {dst}")


if __name__ == "__main__":
    main()
