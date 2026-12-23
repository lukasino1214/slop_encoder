#!/usr/bin/env python3
"""Summarises a slopbench results CSV: one row per format and encoder:preset (and optionally per category).

  python tools/summarize.py results/20261222-120000.csv [--by-category] [--markdown]

Columns:
  images       number of images
  Mpix/s       total pixels / total median encode time (single thread)
  ms/Mpix      the inverse, handy for slow encoders
  PSNR mean    mean of the per-image PSNR in dB (BC6H: mPSNR); lossless images (inf) are left out of the mean
  PSNR pooled  PSNR of the pixel-weighted mean MSE over all images (LDR formats only)
  PSNR-Y       mean luma PSNR (Rec. 709 weights; RGB formats only), where perceptual weighting should win
  SSIM         mean SSIM
  MS-SSIM      mean multi-scale SSIM
  blk p1       mean of each image's 1st-percentile 4x4-block PSNR (BC6H: block mPSNR): the worst blocks
  bad%         mean share of blocks below --bad-block-db (default 30 dB), in percent
  FLIP         mean FLIP (lower is better; sRGB colour textures and BC6H)
  dE00         mean CIEDE2000 (sRGB colour textures, RGB formats)
  angle        mean angular error in degrees (normal maps only)
  deflate      bits per pixel after deflate (pooled over images); RDO presets lower it
  front        * when no other row of the same format (and category) is both at least as fast and at least as
               good in PSNR mean, one of them strictly: the speed/quality Pareto front

Labels ending in "+p" are runs with perceptual error weighting (sRGB colour textures only).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


def number(text: str) -> float | None:
    if text == "":
        return None
    return float(text)  # accepts "inf"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="?", help="results CSV (default: the newest in results/)")
    parser.add_argument("--by-category", action="store_true", help="split each row by image category")
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table")
    args = parser.parse_args()

    path = args.csv
    if path is None:
        candidates = sorted((Path(__file__).resolve().parent.parent / "results").glob("*.csv"))
        if not candidates:
            print("no results/*.csv found", file=sys.stderr)
            return 1
        path = candidates[-1]

    format_order = {"bc1": 0, "bc2": 1, "bc3": 2, "bc4": 3, "bc5": 4, "bc6h": 5, "bc7": 6}
    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    order: dict[tuple, tuple] = {}  # key -> sort key: format, encoder, order the presets first ran in (fastest first)
    preset_seen: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            perceptual = row.get("weighting", "uniform") == "perceptual"
            label = f"{row['encoder']}:{row['preset']}" + ("+p" if perceptual else "")
            key = (row["format"], label) + ((row["category"],) if args.by_category else ())
            preset_seen.setdefault(f"{row['encoder']}:{row['preset']}", len(preset_seen))
            order.setdefault(key, (format_order.get(row["format"], 9), row["encoder"], preset_seen[f"{row['encoder']}:{row['preset']}"], perceptual) + key[2:])
            g = groups[key]
            pixels = int(row["width"]) * int(row["height"])
            g["pixels"].append(pixels)
            g["seconds"].append(float(row["ms_median"]) / 1000.0)
            g["multithreaded"].append(row["multithreaded"] == "1")
            hdr = row["format"] == "bc6h"
            psnr = number(row["mpsnr"] if hdr else row["psnr"])
            if psnr is not None:
                g["psnr"].append(psnr)
            mse = number(row["mse"])
            if mse is not None:
                g["mse_pixels"].append(mse * pixels)
            deflate = row.get("deflate_bytes", "")
            if deflate:
                g["deflate_bits"].append(int(deflate) * 8)
            for column in ("ssim", "ang_mean", "psnr_y", "msssim", "block_psnr_p1", "bad_block_share", "flip_mean", "de00_mean"):
                if column not in row:
                    continue
                value = number(row[column])
                if value is not None and math.isfinite(value):
                    g[column].append(value)

    def mean(values: list[float], digits: int, scale: float = 1.0) -> str:
        return f"{sum(values) / len(values) * scale:.{digits}f}" if values else ""

    header = ["format", "encoder:preset"] + (["category"] if args.by_category else []) + [
        "images", "Mpix/s", "ms/Mpix", "PSNR mean", "PSNR pooled", "PSNR-Y", "SSIM", "MS-SSIM", "blk p1", "bad%", "FLIP", "dE00", "angle", "deflate", "front"]
    rows = []
    points: dict[tuple, tuple[float, float]] = {}  # key -> (Mpix/s, mean PSNR) for the Pareto front
    for key in sorted(groups, key=lambda k: order[k]):
        g = groups[key]
        pixels = sum(g["pixels"])
        seconds = sum(g["seconds"])
        finite = [p for p in g["psnr"] if math.isfinite(p)]
        mean_psnr = f"{sum(finite) / len(finite):.2f}" if finite else ("inf" if g["psnr"] else "")
        pooled = ""
        if g["mse_pixels"]:
            mse = sum(g["mse_pixels"]) / pixels
            pooled = "inf" if mse == 0 else f"{10 * math.log10(255 * 255 / mse):.2f}"
        deflate = f"{sum(g['deflate_bits']) / pixels:.3f}" if g["deflate_bits"] else ""
        label = key[1] + (" [MT]" if any(g["multithreaded"]) else "")
        speed = pixels / seconds / 1e6
        if finite:
            points[key] = (speed, sum(finite) / len(finite))
        rows.append([key[0].upper(), label, *key[2:], str(len(g["pixels"])), f"{speed:.2f}", f"{seconds / pixels * 1e9:.2f}", mean_psnr, pooled,
                     mean(g["psnr_y"], 2), mean(g["ssim"], 4), mean(g["msssim"], 4), mean(g["block_psnr_p1"], 2), mean(g["bad_block_share"], 2, 100.0),
                     mean(g["flip_mean"], 4), mean(g["de00_mean"], 2), mean(g["ang_mean"], 2), deflate, ""])

    # Pareto front per format (and category): not dominated in (speed, mean PSNR) by another row of the same group.
    keys = sorted(groups, key=lambda k: order[k])
    for index, key in enumerate(keys):
        if key not in points:
            continue
        speed, psnr = points[key]
        group = (key[0],) + key[2:]
        dominated = any(
            other != key and (other[0],) + other[2:] == group and o_speed >= speed and o_psnr >= psnr and (o_speed > speed or o_psnr > psnr)
            for other, (o_speed, o_psnr) in points.items()
        )
        if not dominated:
            rows[index][-1] = "*"

    print(f"{path}\n")
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join("---" for _ in header) + "|")
        for row in rows:
            print("| " + " | ".join(row) + " |")
    else:
        widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))] if rows else [len(h) for h in header]
        print("  ".join(h.ljust(w) if i < 2 + args.by_category else h.rjust(w) for i, (h, w) in enumerate(zip(header, widths))))
        print("  ".join("-" * w for w in widths))
        for row in rows:
            print("  ".join(c.ljust(w) if i < 2 + args.by_category else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))))
    print("\n[MT] = other threads did work during timing (other_cpu > 5%); its speed is not a single-thread number.")
    print("front * = on the speed / PSNR-mean Pareto front of its format" + (" and category." if args.by_category else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
