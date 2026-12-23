#!/usr/bin/env python3
"""Compares the quality columns of two slopbench (or texbench) results CSVs, row by row.

  python tools/compare_results.py results/new.csv ../other/result.csv [--encoders etcpak,zap]

Rows are matched on image, format, encoder, preset and weighting. Encoders are deterministic and pinned, so the same
encoder:preset on the same image must give the same quality numbers; any difference means a build or harness
change. Speed columns are compared as a ratio only (they vary with the machine's state).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

QUALITY = ["psnr", "psnr_r", "psnr_g", "psnr_b", "psnr_a", "psnr_y", "mse", "rmse", "ssim", "ang_mean", "ang_rms", "ang_p99", "ang_max",
           "mpsnr", "log_rmse", "hdr_rmse", "deflate_bytes"]


def load(path: Path) -> dict[tuple, dict]:
    with open(path, newline="", encoding="utf-8") as file:
        return {(r["image"], r["format"], r["encoder"], r["preset"], r.get("weighting", "uniform")): r for r in csv.DictReader(file)}


def same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--encoders", help="comma-separated encoders to compare (default: every encoder in both files)")
    args = parser.parse_args()

    new, old = load(args.new), load(args.old)
    wanted = set(args.encoders.split(",")) if args.encoders else None
    common = [k for k in new if k in old and (wanted is None or k[2] in wanted)]
    only_new = [k for k in new if k not in old and (wanted is None or k[2] in wanted)]
    if not common:
        print("no rows in common")
        return 1

    mismatches: list[str] = []
    speed: dict[str, list[float]] = {}
    for key in common:
        a, b = new[key], old[key]
        for column in QUALITY:
            if column in a and column in b and not same(a[column], b[column]):
                mismatches.append(f"{':'.join(key)}  {column}: {a[column]} vs {b[column]}")
        if float(b["mpix_s"] or 0) > 0 and float(a["mpix_s"] or 0) > 0:
            speed.setdefault(f"{key[1]} {key[2]}:{key[3]}", []).append(float(a["mpix_s"]) / float(b["mpix_s"]))

    print(f"{len(common)} rows in common, {len(only_new)} only in {args.new.name}")
    print(f"quality columns: {len(mismatches)} differences")
    for line in mismatches[:40]:
        print(f"  {line}")
    if len(mismatches) > 40:
        print(f"  ... {len(mismatches) - 40} more")
    print("\nspeed, new / old (median over images):")
    for label in sorted(speed):
        ratios = speed[label]
        print(f"  {label:<32} {statistics.median(ratios):6.3f}  ({len(ratios)} images)")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
