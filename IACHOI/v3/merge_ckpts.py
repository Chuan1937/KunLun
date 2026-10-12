"""Merge per-fold prediction checkpoints from several probes into one dir.

Used to run a single joint candidate evaluation over every model family
(GBDT configs, Time-MoE heads, Mantis heads, TabM, dualstream/iTransformer/
lag-attention probes). Output format: ``timemoe_ckpt_{fold}.npz`` with
``cfg|<name>|<tag>`` arrays plus ``y`` and window metadata.

Usage:
    python -m v3.merge_ckpts --out runs_v3_nested/joint \\
        --sources runs_v3_nested/full runs_v3_nested/timemoe \\
                  runs_v3_nested/mantis runs_v3_nested/tabm \\
                  runs_v3_nested/dl runs_v3_nested/dl_itrans \\
                  runs_v3_nested/dl_lagattn runs_v3_nested/dl_lagattn_v2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FOLDS = ("F1", "F2", "F3")
# (source dir, stem, label) -> dl probes store dl_{fold}.npz with p/s/l/y
DL_STEMS = {"dl": "dualstream", "dl_itrans": "itransformer",
            "dl_lagattn": "lagattn-v1", "dl_lagattn_v2": "lagattn-v2"}


def load_source(src: Path, fold: str):
    """Return (arrays_by_cfg, y, meta) from one source dir and fold."""
    tm_path = src / f"timemoe_ckpt_{fold}.npz"
    out, y, meta = {}, None, {}
    if tm_path.exists():
        data = np.load(tm_path, allow_pickle=True)
        for key in data.files:
            if key.startswith("cfg|") and key.endswith("|p"):
                cfg = key.split("|")[1]
                tags = {t: data.get(f"cfg|{cfg}|{t}") for t in ("p", "s", "l")}
                if all(v is not None for v in tags.values()):
                    out[cfg] = tags
        y = data["y"] if "y" in data.files else None
        for k in ("meta_indicator", "meta_group", "meta_date"):
            if k in data.files:
                meta[k] = data[k]
    dl_path = src / f"dl_{fold}.npz"
    if dl_path.exists():
        label = DL_STEMS.get(src.name, src.name)
        data = np.load(dl_path, allow_pickle=True)
        out[label] = {t: data[t] for t in ("p", "s", "l")}
        y = data["y"] if y is None else y
    return out, y, meta


def merge_fold(sources, fold):
    """Merge one fold with strict cross-source row-alignment checks.

    Every source must carry the same label rows in the same order; sources
    that also carry (group, date, indicator) metadata must agree element-wise.
    A mismatch raises instead of producing a silently misaligned joint file
    (R7 engineering audit: row order from different data sources must never
    create fake fusion gains).
    """
    merged, y, meta = {}, None, {}
    y_src = None
    for src in sources:
        src_path = Path(src)
        if not src_path.exists():
            continue
        part, y_part, meta_part = load_source(src_path, fold)
        if y_part is None:
            if part:
                raise ValueError(
                    f"{src_path}/{fold}: candidate predictions without labels")
            continue
        if y is None:
            y, y_src = y_part, str(src_path)
        elif len(y_part) != len(y) or not np.array_equal(y_part, y):
            raise ValueError(
                f"{src_path}/{fold}: label rows differ from {y_src}; "
                "refusing to merge misaligned predictions")
        for key, arr in meta_part.items():
            cur = np.asarray(arr)
            if key in meta:
                prev = np.asarray(meta[key])
                if prev.shape != cur.shape or not np.array_equal(prev, cur):
                    raise ValueError(
                        f"{src_path}/{fold}: {key} rows differ from "
                        f"{y_src}; refusing to merge misaligned predictions")
            else:
                meta[key] = arr
        for cfg, tags in part.items():
            for t, arr in tags.items():
                if len(arr) != len(y):
                    raise ValueError(
                        f"{src_path}/{fold}: cfg|{cfg}|{t} length {len(arr)} "
                        f"!= label rows {len(y)}")
        merged.update(part)
    return merged, y, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_v3_nested/joint")
    ap.add_argument("--sources", nargs="+", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        merged, y, meta = merge_fold(args.sources, fold)
        if y is None:
            print(f"[merge] {fold}: no source found, skipped")
            continue
        arrays = {"y": y, **meta}
        for cfg, tags in merged.items():
            for t, arr in tags.items():
                arrays[f"cfg|{cfg}|{t}"] = arr
        np.savez_compressed(out_dir / f"timemoe_ckpt_{fold}.npz", **arrays)
        print(f"[merge] {fold}: {len(merged)} candidates -> "
              f"{out_dir / f'timemoe_ckpt_{fold}.npz'}")
    print("[merge] candidates per fold:",
          sorted(load_source(Path(args.sources[0]), "F2")[0].keys())[:4], "...")


if __name__ == "__main__":
    main()
