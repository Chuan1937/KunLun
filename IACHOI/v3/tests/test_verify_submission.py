"""Portability tests for v3.verify_submission (no competition data).

Covers the 2026-10-09 review item: the reproduction workspace must not be
hard-coded to a single server path, must respect ``--tmp-dir``, and must be
cleaned up unless ``--keep`` is given.
"""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _make_fake_submission(tmp_path: Path):
    data_dir = tmp_path / "data"
    (data_dir / "test").mkdir(parents=True)
    template = pd.DataFrame({
        "WELL_GROUP_NAME": ["A", "A", "B", "B"],
        "PROD_DATE": ["2026-03-01", "2026-03-02", "2026-03-01", "2026-03-02"],
        "INJ_INDICATOR": ["INJ_VOL_DAILY"] * 4,
        "PROD_INDICATOR": ["OIL_PROD_DAILY"] * 4,
    })
    template.to_csv(data_dir / "test" / "test_optimal_lag_days.csv",
                    index=False, encoding="utf-8-sig")

    sub = tmp_path / "submission"
    sub.mkdir()
    result = template.copy()
    result["OPTIMAL_LAG_DAYS"] = [1, 2, 3, 4]
    result.to_csv(tmp_path / "result.csv", index=False,
                  encoding="utf-8-sig", lineterminator="\r\n")
    with zipfile.ZipFile(sub / "result.zip", "w") as z:
        z.writestr("test_optimal_lag_days.csv",
                   (tmp_path / "result.csv").read_bytes())

    predict_py = (
        "import argparse\n"
        "import pandas as pd\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data_dir', required=True)\n"
        "ap.add_argument('--output', required=True)\n"
        "a = ap.parse_args()\n"
        "t = pd.read_csv(a.data_dir + '/test/test_optimal_lag_days.csv',"
        " encoding='utf-8-sig')\n"
        "t['OPTIMAL_LAG_DAYS'] = list(range(1, len(t) + 1))\n"
        "t.to_csv(a.output, index=False, encoding='utf-8-sig',"
        " lineterminator='\\r\\n')\n")
    with zipfile.ZipFile(sub / "submission_code.zip", "w") as z:
        z.writestr("predict.py", predict_py)
    return data_dir, sub


def _run(tmp_path, data_dir, sub, *extra):
    out = tmp_path / "verification.json"
    cmd = [sys.executable, "-m", "v3.verify_submission",
           "--submission-dir", str(sub), "--data-dir", str(data_dir),
           "--out", str(out), *extra]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    report = json.loads(out.read_text(encoding="utf8")) if out.exists() else None
    return proc, report


def test_tmp_dir_is_reproducible_and_cleaned(tmp_path):
    data_dir, sub = _make_fake_submission(tmp_path)
    work_parent = tmp_path / "work"
    proc, report = _run(tmp_path, data_dir, sub, "--tmp-dir", str(work_parent),
                        "--expected-rows", "4")
    assert proc.returncode == 0, proc.stderr
    assert report["pass"] is True
    assert report["byte_identical"] is True
    assert report["rows"] == 4
    assert report["order_matches_template"] and report["no_nan"]
    assert Path(report["work_dir"]).parent == work_parent
    # cleaned up unless --keep
    assert not Path(report["work_dir"]).exists()
    assert "kept_work_dir" not in report


def test_default_tmp_is_system_temp_not_hardcoded(tmp_path):
    data_dir, sub = _make_fake_submission(tmp_path)
    proc, report = _run(tmp_path, data_dir, sub, "--expected-rows", "4")
    assert proc.returncode == 0, proc.stderr
    assert report["pass"] is True
    assert Path(report["work_dir"]).parent == Path(tempfile.gettempdir())
    assert "/tmp/opencode" not in report["work_dir"]


def test_keep_leaves_workspace(tmp_path):
    data_dir, sub = _make_fake_submission(tmp_path)
    work_parent = tmp_path / "work"
    proc, report = _run(tmp_path, data_dir, sub, "--tmp-dir", str(work_parent),
                        "--keep", "--expected-rows", "4")
    assert proc.returncode == 0, proc.stderr
    kept = Path(report["kept_work_dir"])
    assert kept.exists() and kept.parent == work_parent
