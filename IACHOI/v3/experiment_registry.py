"""Append experiment records to ``IACHOI/v3/experiments.csv``.

Every trial must be tracked, including failures and rejected candidates.
Rows are plain dicts; unknown columns are added on first use.

Usage:
    python -m v3.experiment_registry --json record.json
    python -m v3.experiment_registry --kv id=R1 nested.backtest status=ok ...
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "v3" / "experiments.csv"
COLUMNS = [
    "experiment_id", "git_commit", "branch", "date",
    "model", "feature_mode", "outer_window", "inner_selection", "horizon",
    "seeds", "train_rows", "config", "fusion_w", "state_variant",
    "score", "segment_accuracy", "short_mae", "long_mae",
    "persistence_score", "gpu_peak_mib", "runtime_s", "status", "notes",
]


def append_record(record, path=DEFAULT_PATH):
    path = Path(path)
    existing = []
    columns = list(COLUMNS)
    if path.exists():
        with path.open("r", encoding="utf8", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or COLUMNS)
            existing = list(reader)
    for key in record:
        if key not in columns:
            columns.append(key)
    with path.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in existing:
            writer.writerow({k: row.get(k, "") for k in columns})
        writer.writerow({k: record.get(k, "") for k in columns})
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="JSON file with one record")
    ap.add_argument("--kv", nargs="*", default=[],
                    help="key=value pairs; values parsed as JSON when possible")
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    args = ap.parse_args()
    if args.json:
        record = json.loads(Path(args.json).read_text(encoding="utf8"))
    else:
        record = {}
        for pair in args.kv:
            key, _, value = pair.partition("=")
            try:
                record[key] = json.loads(value)
            except json.JSONDecodeError:
                record[key] = value
    path = append_record(record, args.path)
    print("appended to", path)


if __name__ == "__main__":
    main()
