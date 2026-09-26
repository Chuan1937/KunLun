"""Lead-time precursor study: how early does each fault become visible?

For every annotated fault the script reports, per sensor channel, the robust
z-score of the channel median over the last ``L`` hours, for a ladder of lead
times ``L``, against a baseline window taken from 30 to 8 days before the fault.

Only data strictly *before* the fault is touched, matching the compliance rule
that no post-fault observation may enter model building.

    python scripts/lead_time_study.py --out reports/lead_time_study.md
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Channels are entirely absent on some boilers, so all-NaN slices are expected.
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from awrpsi.data import FEATURES, load_device_series, load_faults  # noqa: E402

LEADS = [96, 72, 48, 36, 24, 18, 12, 8, 6, 4, 3, 2, 1]
BASELINE_DAYS = (30, 8)


def build_table(data_dir: Path) -> pd.DataFrame:
    faults = load_faults(str(data_dir / "train"))
    series = load_device_series(str(data_dir / "train"))
    rows: list[dict] = []
    for device, group in faults.groupby("device"):
        fault = group["fault_time"].min()
        frame = series[device]
        pre = frame[frame["time"] < fault]  # compliant: pre-fault only
        if len(pre) < 4000:
            continue
        base = pre[
            (pre["time"] > fault - pd.Timedelta(days=BASELINE_DAYS[0]))
            & (pre["time"] < fault - pd.Timedelta(days=BASELINE_DAYS[1]))
        ]
        for lead in LEADS:
            window = pre[
                (pre["time"] > fault - pd.Timedelta(hours=lead))
                & (pre["time"] <= fault)
            ]
            record = {"device": device, "lead_h": lead, "n_rows": len(window)}
            for channel in FEATURES:
                reference = base[channel].median()
                spread = base[channel].std()
                record[channel] = (window[channel].median() - reference) / (
                    spread if spread and spread > 1e-9 else 1.0
                )
            rows.append(record)
    return pd.DataFrame(rows)


def render(table: pd.DataFrame) -> str:
    lines = [
        "# Lead-time precursor study",
        "",
        "Robust z-score of each channel's median over the trailing `lead_h` hours,",
        f"against a baseline window from {BASELINE_DAYS[0]} to {BASELINE_DAYS[1]} days",
        "before the fault. Only pre-fault observations are used.",
        "",
        "Read this as: how many hours of warning does each event actually give?",
        "",
    ]
    for device in sorted(table["device"].unique()):
        block = table[table["device"] == device]
        lines += [
            f"## {device}",
            "",
            "```",
            block.set_index("lead_h")[FEATURES].round(2).to_string(),
            "```",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", default="data/data")
    parser.add_argument("--out", default="reports/lead_time_study.md")
    parser.add_argument("--csv_out", default="reports/lead_time_study.csv")
    args = parser.parse_args()

    table = build_table(Path(args.data_dir))
    Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.csv_out, index=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render(table), encoding="utf-8")
    print(f"wrote {args.out} and {args.csv_out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
