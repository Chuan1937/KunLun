"""Independent reproduction check for a submission package.

Extracts submission_code.zip into a fresh directory, runs its predict.py on the
real official data, and compares the regenerated CSV byte-for-byte with the
CSV inside result.zip. Also validates row count, template order and value
range. Writes a JSON verification report.

python -m v3.verify_submission --submission-dir runs_final/submission \
    --data-dir ./data --out runs_final/submission/verification.json
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--tmp-dir", default=None,
                    help="Parent directory for the isolated reproduction "
                         "workspace (default: the system temporary directory; "
                         "no hard-coded server path)")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="Seconds allowed for the packaged predict.py")
    ap.add_argument("--expected-rows", type=int, default=11020,
                    help="Official template row count (11020); configurable "
                         "only for tests with synthetic templates")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    sub = Path(args.submission_dir)
    result_zip = sub / "result.zip"
    code_zip = sub / "submission_code.zip"
    for p in (result_zip, code_zip):
        if not p.exists():
            raise FileNotFoundError(p)

    parent = Path(args.tmp_dir) if args.tmp_dir else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="v3_repro_", dir=str(parent) if parent
                                 else None))
    report = dict(work_dir=str(work), result_zip=str(result_zip),
                  code_zip=str(code_zip))
    try:
        with zipfile.ZipFile(result_zip) as z:
            names = z.namelist()
            if names != ["test_optimal_lag_days.csv"]:
                raise ValueError(f"result.zip must contain exactly the CSV, got {names}")
            z.extractall(work / "result")
        with zipfile.ZipFile(code_zip) as z:
            z.extractall(work / "code")
        report["code_zip_contents"] = sorted(
            str(p.relative_to(work / "code")) for p in (work / "code").rglob("*")
            if p.is_file())
        out_csv = work / "reproduced.csv"
        cmd = [args.python, "predict.py", "--data_dir",
               str(Path(args.data_dir).resolve()), "--output", str(out_csv)]
        proc = subprocess.run(cmd, cwd=work / "code", capture_output=True,
                              text=True, timeout=args.timeout)
        report["predict_returncode"] = proc.returncode
        report["predict_stdout_tail"] = proc.stdout[-1500:]
        report["predict_stderr_tail"] = proc.stderr[-1500:]
        if proc.returncode != 0:
            raise RuntimeError("independent predict.py failed")

        original = work / "result" / "test_optimal_lag_days.csv"
        sha_orig = sha256(original)
        sha_repro = sha256(out_csv)
        report["sha256_result_csv"] = sha_orig
        report["sha256_reproduced_csv"] = sha_repro
        report["byte_identical"] = bool(sha_orig == sha_repro)

        template = pd.read_csv(Path(args.data_dir) / "test" /
                               "test_optimal_lag_days.csv", encoding="utf-8-sig")
        pred = pd.read_csv(out_csv, encoding="utf-8-sig")
        report["rows"] = int(len(pred))
        report["columns"] = list(pred.columns)
        keys = ["WELL_GROUP_NAME", "PROD_DATE", "INJ_INDICATOR", "PROD_INDICATOR"]
        report["order_matches_template"] = bool(
            len(pred) == len(template) and
            all((pred[k].astype(str) == template[k].astype(str)).all() for k in keys))
        v = pd.to_numeric(pred["OPTIMAL_LAG_DAYS"], errors="coerce")
        report["no_nan"] = bool(v.notna().all())
        report["integer_0_45"] = bool(((v >= 0) & (v <= 45) &
                                       (v == v.round())).all())
        report["pass"] = all([report["byte_identical"],
                              report["order_matches_template"],
                              report["no_nan"], report["integer_0_45"],
                              report["rows"] == args.expected_rows])
    finally:
        if args.keep:
            report["kept_work_dir"] = str(work)
        else:
            shutil.rmtree(work, ignore_errors=True)

    out = Path(args.out) if args.out else sub / "verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf8")
    print(json.dumps({k: report[k] for k in
                      ("pass", "byte_identical", "rows",
                       "order_matches_template", "no_nan", "integer_0_45")},
                     indent=2))
    print("report saved to", out)
    if not report["pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
