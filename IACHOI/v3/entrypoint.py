"""Standalone model reproduction entry point for submission_code.zip.

python predict.py --data_dir ./data --output ./pred.csv --model models/v3.pt

Expected archive tree: predict.py, features.py, scoring.py, v3/*.py,
models/v3.pt, requirements-v3.txt. Do not modify old IACHOI/predict.py.
"""
import argparse
from pathlib import Path

from v3.train import predict_with_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", "--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    model = Path(args.model) if args.model else root / "models" / "v3.pt"
    predict_with_checkpoint(args.data_dir, model, args.output,
                            args.batch_size, args.workers, args.cpu)


if __name__ == "__main__":
    main()
