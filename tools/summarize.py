#!/usr/bin/env python3
"""Summarises slopbench results CSVs: one row per format and encoder:preset (and optionally per category).

  python tools/summarize.py results/20261222-120000.csv [more.csv ...] [--by-category] [--markdown]

Several CSVs are merged into one table and one Pareto front, for instance a slopbench run together with texbench's
survey of the same images (same columns; its quality columns match slopbench's, see tools/compare_results.py):

  python tools/summarize.py results/bc45.csv ../benchmark_texture/result.csv

The CSVs of `slopbench gpu` and of texbench's GPU runs (results/gpu-*.csv) merge the same way, with the columns GPU Mpix/s
and wall Mpix/s below; the front then is that of the GPU speed. CPU and GPU files do not go into one table: their times
measure different things.

  python tools/summarize.py results/gpu-20261225-120000.csv ../benchmark_texture/results/gpu-20261224-115012.csv

A row is one image, format, encoder, preset and weighting; when several files have it, the first file's row is kept.
Columns a file lacks (texbench has no blk p1 or bad%, for example) stay blank for its rows.

Columns:
  images       number of images
  Mpix/s       total pixels / total median encode time (single thread)
  ms/Mpix      the inverse, handy for slow encoders
  GPU Mpix/s   GPU files: total pixels / total median time with the surface and the blocks in GPU memory
  wall Mpix/s  GPU files: the same from host memory to host memory (upload, encode, readback)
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
               good in PSNR mean, one of them strictly: the speed/quality Pareto front. Only rows over every image of
               their group take part (a merged survey may cover a few images only); the others are marked -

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


def rows_of(path: Path):
    with open(path, newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def is_gpu(path: Path) -> bool:
    """Whether a CSV has the columns of a GPU run rather than a CPU run."""
    with open(path, newline="", encoding="utf-8") as file:
        return "gpu_ms_median" in next(csv.reader(file), [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="*", help="results CSVs, merged (default: the newest in results/)")
    parser.add_argument("--by-category", action="store_true", help="split each row by image category")
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table")
    args = parser.parse_args()

    paths = list(args.csv)
    if not paths:
        results = (Path(__file__).resolve().parent.parent / "results").glob("*.csv")
        candidates = sorted(results, key=lambda path: path.name.removeprefix("gpu-"))  # the names are the start times
        if not candidates:
            print("no results/*.csv found", file=sys.stderr)
            return 1
        paths = [candidates[-1]]

    gpu = is_gpu(paths[0])
    if any(is_gpu(path) != gpu for path in paths):
        print("CPU and GPU results do not go into one table: summarise them separately", file=sys.stderr)
        return 1

    format_order = {"bc1": 0, "bc2": 1, "bc3": 2, "bc4": 3, "bc5": 4, "bc6h": 5, "bc7": 6}
    groups: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    order: dict[tuple, tuple] = {}  # key -> sort key: format, encoder, order the presets first ran in (fastest first)
    preset_seen: dict[str, int] = {}
    seen: set[tuple] = set()  # (image, format, encoder, preset, weighting) already read
    for row in (r for path in paths for r in rows_of(path)):
        identity = (row["image"], row["format"], row["encoder"], row["preset"], row.get("weighting", "uniform"))
        if identity in seen:
            continue
        seen.add(identity)
        perceptual = row.get("weighting", "uniform") == "perceptual"
        label = f"{row['encoder']}:{row['preset']}" + ("+p" if perceptual else "")
        key = (row["format"], label) + ((row["category"],) if args.by_category else ())
        preset_seen.setdefault(f"{row['encoder']}:{row['preset']}", len(preset_seen))
        order.setdefault(key, (format_order.get(row["format"], 9), row["encoder"], preset_seen[f"{row['encoder']}:{row['preset']}"], perceptual) + key[2:])
        g = groups[key]
        pixels = int(row["width"]) * int(row["height"])
        g["pixels"].append(pixels)
        g["images"].append(row["image"])
        if gpu:
            g["seconds"].append(float(row["gpu_ms_median"]) / 1000.0)
            wall = number(row["wall_ms_median"])
            if wall is not None:
                g["wall_pixels"].append(pixels)
                g["wall_seconds"].append(wall / 1000.0)
            g["timestamps"].append(row["gpu_timer"] == "timestamps")
        else:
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
        "images", *(("GPU Mpix/s", "wall Mpix/s") if gpu else ("Mpix/s", "ms/Mpix")), "PSNR mean", "PSNR pooled", "PSNR-Y", "SSIM", "MS-SSIM", "blk p1", "bad%", "FLIP", "dE00", "angle", "deflate", "front"]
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
        label = key[1] + (" [MT]" if any(g["multithreaded"]) else "") + (" [T]" if any(g["timestamps"]) else "")
        speed = pixels / seconds / 1e6
        if finite:
            points[key] = (speed, sum(finite) / len(finite))
        if gpu:
            wall_speed = f"{sum(g['wall_pixels']) / sum(g['wall_seconds']) / 1e6:.0f}" if g["wall_seconds"] else ""
            speeds = [f"{speed:.0f}", wall_speed]
        else:
            speeds = [f"{speed:.2f}", f"{seconds / pixels * 1e9:.2f}"]
        rows.append([key[0].upper(), label, *key[2:], str(len(g["pixels"])), *speeds, mean_psnr, pooled,
                     mean(g["psnr_y"], 2), mean(g["ssim"], 4), mean(g["msssim"], 4), mean(g["block_psnr_p1"], 2), mean(g["bad_block_share"], 2, 100.0),
                     mean(g["flip_mean"], 4), mean(g["de00_mean"], 2), mean(g["ang_mean"], 2), deflate, ""])

    # Pareto front per format (and category): not dominated in (speed, mean PSNR) by another row of the same group.
    # Means over different images do not compare, so rows missing any image of their group stay out of it.
    covered: dict[tuple, set[str]] = defaultdict(set)
    for key, g in groups.items():
        covered[(key[0],) + key[2:]].update(g["images"])
    for key in list(points):
        if set(groups[key]["images"]) != covered[(key[0],) + key[2:]]:
            del points[key]
    keys = sorted(groups, key=lambda k: order[k])
    for index, key in enumerate(keys):
        if key not in points:
            if groups[key]["psnr"]:
                rows[index][-1] = "-"
            continue
        speed, psnr = points[key]
        group = (key[0],) + key[2:]
        dominated = any(
            other != key and (other[0],) + other[2:] == group and o_speed >= speed and o_psnr >= psnr and (o_speed > speed or o_psnr > psnr)
            for other, (o_speed, o_psnr) in points.items()
        )
        if not dominated:
            rows[index][-1] = "*"

    print("\n".join(str(path) for path in paths) + "\n")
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
    if gpu:
        print("\n[T] = the GPU time is the kernels' own timestamps, without the launch and the sync that the host clock of the others includes.")
    else:
        print("\n[MT] = other threads did work during timing (other_cpu > 5%); its speed is not a single-thread number.")
    print("front * = on the " + ("GPU speed" if gpu else "speed") + " / PSNR-mean Pareto front of its format" + (" and category" if args.by_category else "") +
          "; - = not over every image of its group, so left out of the front.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
