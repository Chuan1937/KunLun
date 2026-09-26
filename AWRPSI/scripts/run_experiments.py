"""Cross-validation experiment driver.

Sweeps the modelling choices that actually matter for this task and writes a
markdown report to ``reports/``.  Every number printed here is leave-one-device-out
out-of-fold, i.e. the held-out boiler contributed nothing - not even its feature
selection - to the model that scores it.

    python scripts/run_experiments.py --cache_dir cache --out reports/exp1.md
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from awrpsi.cv import lead_weights, run_lodo, run_temporal_holdout, summarise  # noqa: E402
from awrpsi.model import default_builders, make_gbm, make_logreg, make_mlp  # noqa: E402


def load_cache(cache_dir: Path):
    blob = np.load(cache_dir / "train_windows.npz", allow_pickle=True)
    lengths = {str(d): int(n) for d, n in blob["series_lengths"]}
    return (
        blob["X"],
        blob["y"],
        np.asarray([str(d) for d in blob["devices"]], dtype=object),
        blob["end_index"],
        lengths,
        [str(n) for n in blob["feature_names"]],
    )


def variant_builders(name: str, seed: int) -> dict:
    if name == "gbm":
        return {"gbm": lambda: make_gbm(seed=seed)}
    if name == "logreg":
        return {"logreg": lambda: make_logreg(seed=seed)}
    if name == "gbm+logreg":
        return {"gbm": lambda: make_gbm(seed=seed), "logreg": lambda: make_logreg(seed=seed)}
    if name == "gbm+logreg+mlp":
        return default_builders(seed)
    if name == "logreg+mlp":
        return {"logreg": lambda: make_logreg(seed=seed), "mlp": lambda: make_mlp(seed=seed)}
    raise ValueError(f"unknown variant {name!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--out", default="reports/experiments.md")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["gbm", "logreg", "gbm+logreg", "gbm+logreg+mlp"],
    )
    parser.add_argument("--top_k", nargs="+", type=int, default=[60])
    parser.add_argument("--temporal", action="store_true", help="also run the temporal holdout")
    parser.add_argument("--no_weights", action="store_true", help="disable lead-time weights")
    parser.add_argument("--seed", type=int, default=20260926)
    args = parser.parse_args()

    x, y, devices, end_index, lengths, names = load_cache(Path(args.cache_dir))
    dist = np.load(Path(args.cache_dir) / "train_windows.npz", allow_pickle=True)[
        "fault_distance_rows"
    ]
    weights = lead_weights(dist, y)
    print(
        f"dataset X={x.shape} positives={int(y.sum())} devices={len(set(devices))} "
        f"lead-weight range [{weights.min():.2f}, {weights.max():.2f}]",
        flush=True,
    )

    lines: list[str] = [
        "# AWRPSI experiment log",
        "",
        f"Dataset: {x.shape[0]} windows, {x.shape[1]} raw features, "
        f"{int(y.sum())} positive windows on {len({d for d, l in zip(devices, y) if l == 1})} boilers.",
        "",
        "All figures are leave-one-device-out (LODO) out-of-fold. The held-out boiler",
        "contributes neither rows nor its feature selection to the scoring model.",
        "",
        "Score is the organiser's `100 * min(1, Recall * exp(3 * (tau - FPR)))`; the",
        "statement does not publish `tau`, so `score_worst` is the minimum over",
        "tau in {0.01, 0.02, 0.03, 0.05, 0.10} and is the number to trust.",
        "",
    ]

    for variant in args.variants:
        for top_k in args.top_k:
            tag = f"{variant} / top_k={top_k}"
            print(f"\n########## {tag} ##########", flush=True)
            started = time.time()
            result = run_lodo(
                x, y, devices, names, seed=args.seed,
                builders=variant_builders(variant, args.seed), top_k=top_k,
                sample_weight=None if args.no_weights else weights,
            )
            elapsed = time.time() - started
            print(summarise(result, tag), flush=True)
            lines += [f"## {tag}", "", f"Wall clock: {elapsed:.0f}s", "",
                      "```", summarise(result, tag), "```", ""]

            if args.temporal:
                try:
                    temporal = run_temporal_holdout(
                        x, y, devices, end_index, lengths, names, seed=args.seed,
                        builders=variant_builders(variant, args.seed), top_k=top_k,
                        sample_weight=None if args.no_weights else weights,
                    )
                    print(summarise(temporal, f"temporal holdout / {tag}"), flush=True)
                    lines += [f"### temporal holdout / {tag}", "",
                              "```", summarise(temporal, "temporal"), "```", ""]
                except ValueError as exc:
                    print(f"  temporal holdout skipped: {exc}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
