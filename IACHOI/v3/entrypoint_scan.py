"""Standalone entry point for the lag-scan submission code package.

python predict.py --data_dir ./data --output ./result.csv

Reads model_meta.json and models/*.ubj from this directory (or --model-dir).
Generates test_optimal_lag_days.csv with 11,020 integer predictions in the
official template order.
"""
import argparse
from pathlib import Path

from v3.scan_final import predict_to_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", "--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-dir", default=None)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    model_dir = Path(args.model_dir) if args.model_dir else root
    predict_to_file(args.data_dir, model_dir, args.output)


if __name__ == "__main__":
    main()
