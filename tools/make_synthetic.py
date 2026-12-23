#!/usr/bin/env python3
"""Writes the synthetic edge-case images of the slopbench corpus.

  <assets>/synthetic/      PNG, RGBA8: ramps (banding), solid colours (565-exact and not), checkerboards and 1-px
                           lines, noise, a hue wheel, alpha ramps and cut-outs, a normal-map bump field, hard
                           two-colour edges, and odd sizes (1x1, 3x5, 13x7, 257x129)
  <assets>/synthetic_hdr/  Radiance .hdr (RGBE): an exponential ramp from 2^-14 to 2^15, a tiny sun on a dark sky,
                           and power-of-two steps

The images are deterministic (fixed seeds) and use only the Python standard library. Existing files are replaced.
slopbench runs them as the categories `synthetic` (BC1/2/3/4/5/7) and `synthetic_hdr` (BC6H).
"""

from __future__ import annotations

import argparse
import colorsys
import math
import random
import struct
import sys
import zlib
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent

Rgba = tuple[int, int, int, int]
Rgb = tuple[float, float, float]


# ---- Writers -----------------------------------------------------------------------------------------------------


def write_png(path: Path, width: int, height: int, pixels: list[Rgba]) -> None:
    """RGBA8 PNG, no filtering (filter byte 0 per row), zlib level 9."""
    assert len(pixels) == width * height
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for r, g, b, a in pixels[y * width : (y + 1) * width]:
            raw += bytes((r, g, b, a))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(data)


def rgbe(r: float, g: float, b: float) -> bytes:
    m = max(r, g, b)
    if m < 1e-32:
        return b"\x00\x00\x00\x00"
    mantissa, exponent = math.frexp(m)
    scale = mantissa * 256.0 / m
    return bytes((min(255, int(r * scale)), min(255, int(g * scale)), min(255, int(b * scale)), exponent + 128))


def write_hdr(path: Path, width: int, height: int, pixels: list[Rgb]) -> None:
    """Radiance RGBE with flat (not run-length encoded) scanlines."""
    assert len(pixels) == width * height
    out = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n".encode("ascii"))
    for r, g, b in pixels:
        out += rgbe(max(r, 0.0), max(g, 0.0), max(b, 0.0))
    path.write_bytes(bytes(out))


# ---- LDR images --------------------------------------------------------------------------------------------------


def clamp8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def image(width: int, height: int, f) -> tuple[int, int, list[Rgba]]:
    return width, height, [f(x, y) for y in range(height) for x in range(width)]


def ramp_gray(w: int, h: int):
    return image(w, h, lambda x, y: (v := clamp8(x * 255 / (w - 1)), v, v, 255))


def ramp_rgb(w: int, h: int):
    return image(w, h, lambda x, y: (clamp8(x * 255 / (w - 1)), clamp8(y * 255 / (h - 1)), clamp8((x + y) * 255 / (w + h - 2)), 255))


def ramp_shallow(w: int, h: int):
    # 100..116 over the width: a few 565 steps across many blocks, where banding shows.
    return image(w, h, lambda x, y: (clamp8(100 + 16 * x / (w - 1)), clamp8(90 + 12 * x / (w - 1)), clamp8(120 - 10 * x / (w - 1)), 255))


def solid_tiles(w: int, h: int):
    # 8x8 tiles of solid colour: the first row is 565-exact, the others are not.
    exact = [(0, 0, 0), (255, 255, 255), (255, 130, 0), (132, 130, 132), (8, 4, 255), (66, 195, 107), (189, 0, 41), (255, 255, 0)]
    other = [(127, 127, 127), (1, 2, 3), (250, 251, 252), (128, 64, 32), (13, 200, 77), (99, 99, 1), (3, 254, 129), (77, 77, 78)]
    rng = random.Random(5)
    rows = [exact, other] + [[(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(8)] for _ in range(6)]

    def f(x: int, y: int) -> Rgba:
        r, g, b = rows[(y // 8) % len(rows)][(x // 8) % 8]
        return r, g, b, 255

    return image(w, h, f)


def checker(w: int, h: int, size: int, a: Rgba, b: Rgba):
    return image(w, h, lambda x, y: a if ((x // size) + (y // size)) % 2 == 0 else b)


def lines(w: int, h: int):
    colours = [(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 255, 255), (0, 0, 0, 255)]

    def f(x: int, y: int) -> Rgba:
        if x % 7 == 3:
            return colours[(x // 7) % len(colours)]
        if y % 5 == 1:
            return colours[(y // 5 + 2) % len(colours)]
        return 128, 128, 128, 255

    return image(w, h, f)


def noise_rgb(w: int, h: int, seed: int):
    rng = random.Random(seed)
    return image(w, h, lambda x, y: (rng.randrange(256), rng.randrange(256), rng.randrange(256), rng.randrange(256)))


def noise_soft(w: int, h: int, seed: int):
    rng = random.Random(seed)
    return image(w, h, lambda x, y: (clamp8(128 + rng.gauss(0, 6)), clamp8(120 + rng.gauss(0, 6)), clamp8(110 + rng.gauss(0, 6)), 255))


def hue_wheel(w: int, h: int):
    def f(x: int, y: int) -> Rgba:
        dx = (x - w / 2 + 0.5) / (w / 2)
        dy = (y - h / 2 + 0.5) / (h / 2)
        radius = math.hypot(dx, dy)
        if radius > 1.0:
            return 0, 0, 0, 255
        hue = (math.atan2(dy, dx) / (2 * math.pi)) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, radius, 1.0)
        return clamp8(r * 255), clamp8(g * 255), clamp8(b * 255), 255

    return image(w, h, f)


def alpha_ramp(w: int, h: int):
    return image(w, h, lambda x, y: (clamp8(200 - y), clamp8(80 + y), 160, clamp8(x * 255 / (w - 1))))


def alpha_cutout(w: int, h: int, seed: int):
    # Leaves: binary alpha discs over transparent pixels that hold unrelated colours (encoders should not care).
    rng = random.Random(seed)
    discs = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(4, 14)) for _ in range(18)]

    def f(x: int, y: int) -> Rgba:
        for cx, cy, radius in discs:
            if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                shade = 0.6 + 0.4 * (1 - math.hypot(x - cx, y - cy) / radius)
                return clamp8(60 * shade), clamp8(170 * shade), clamp8(50 * shade), 255
        return (x * 37) % 256, (y * 53) % 256, (x * y) % 256, 0

    return image(w, h, f)


def normal_bumps(w: int, h: int):
    # Height field of sine bumps, encoded as a unit normal in unorm8 (Z up).
    def height(x: float, y: float) -> float:
        return 3.0 * math.sin(x * 0.21) * math.cos(y * 0.17) + 1.5 * math.sin((x + y) * 0.08)

    def f(x: int, y: int) -> Rgba:
        nx = height(x - 1, y) - height(x + 1, y)
        ny = height(x, y - 1) - height(x, y + 1)
        nz = 2.0
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        return clamp8((nx / n * 0.5 + 0.5) * 255), clamp8((ny / n * 0.5 + 0.5) * 255), clamp8((nz / n * 0.5 + 0.5) * 255), 255

    return image(w, h, f)


def edges(w: int, h: int):
    # Two saturated colours split by lines at several angles: each block needs exactly two endpoints.
    def f(x: int, y: int) -> Rgba:
        tile = (x // 16) + 4 * (y // 16)
        angle = tile * 0.39
        u = (x % 16 - 7.5) * math.cos(angle) + (y % 16 - 7.5) * math.sin(angle)
        return (230, 20, 60, 255) if u < 0 else (20, 60, 230, 255)

    return image(w, h, f)


def gradient_noise(w: int, h: int, seed: int):
    rng = random.Random(seed)
    return image(
        w,
        h,
        lambda x, y: (
            clamp8(x * 255 / max(1, w - 1) + rng.uniform(-6, 6)),
            clamp8(y * 255 / max(1, h - 1) + rng.uniform(-6, 6)),
            clamp8(128 + 100 * math.sin(x * 0.3 + y * 0.2)),
            clamp8(255 - (x + y) * 255 / max(1, w + h - 2)),
        ),
    )


def ldr_images():
    yield "ramp_gray_256x64", ramp_gray(256, 64)
    yield "ramp_rgb_256x256", ramp_rgb(256, 256)
    yield "ramp_shallow_512x64", ramp_shallow(512, 64)
    yield "solid_tiles_64x64", solid_tiles(64, 64)
    yield "checker_1px_64x64", checker(64, 64, 1, (0, 0, 0, 255), (255, 255, 255, 255))
    yield "checker_2px_colour_64x64", checker(64, 64, 2, (255, 32, 0, 255), (0, 96, 255, 255))
    yield "lines_1px_64x64", lines(64, 64)
    yield "noise_rgba_128x128", noise_rgb(128, 128, 11)
    yield "noise_soft_128x128", noise_soft(128, 128, 12)
    yield "hue_wheel_256x256", hue_wheel(256, 256)
    yield "alpha_ramp_128x64", alpha_ramp(128, 64)
    yield "alpha_cutout_128x128", alpha_cutout(128, 128, 13)
    yield "normal_bumps_128x128", normal_bumps(128, 128)
    yield "edges_two_colour_64x64", edges(64, 64)
    yield "odd_1x1", image(1, 1, lambda x, y: (200, 100, 50, 128))
    yield "odd_3x5", gradient_noise(3, 5, 21)
    yield "odd_13x7", gradient_noise(13, 7, 22)
    yield "odd_257x129", gradient_noise(257, 129, 23)


# ---- HDR images --------------------------------------------------------------------------------------------------


def hdr_ramp(w: int, h: int) -> list[Rgb]:
    # 2^-14 .. 2^15 left to right; rows tint the colour a little.
    out = []
    for y in range(h):
        for x in range(w):
            v = 2.0 ** (-14 + 29 * x / (w - 1))
            out.append((v, v * (0.5 + 0.5 * y / (h - 1)), v * (1.0 - 0.5 * y / (h - 1))))
    return out


def hdr_sun(w: int, h: int) -> list[Rgb]:
    out = []
    sx, sy = w * 0.7, h * 0.3
    for y in range(h):
        for x in range(w):
            sky = 0.02 + 0.08 * (1 - y / (h - 1))
            d = math.hypot(x - sx, y - sy)
            sun = 30000.0 if d < 1.5 else (200.0 / (1 + d * d) if d < 12 else 0.0)
            out.append((sky * 0.6 + sun, sky * 0.8 + sun * 0.95, sky * 1.2 + sun * 0.8))
    return out


def hdr_steps(w: int, h: int) -> list[Rgb]:
    # 8x8 tiles stepping from 2^-10 to 2^15 (the top of the half range), with a colour twist per tile.
    out = []
    tiles = (w // 8) * (h // 8)
    for y in range(h):
        for x in range(w):
            tile = (x // 8) + (w // 8) * (y // 8)
            v = 2.0 ** (-10 + 25 * tile / (tiles - 1))
            out.append((v, v * (0.25 + 0.75 * ((tile * 3) % 5) / 4), v * (0.25 + 0.75 * ((tile * 7) % 5) / 4)))
    return out


def hdr_images():
    yield "hdr_exp_ramp_1024x64", (1024, 64, hdr_ramp(1024, 64))
    yield "hdr_sun_256x128", (256, 128, hdr_sun(256, 128))
    yield "hdr_steps_64x64", (64, 64, hdr_steps(64, 64))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", type=Path, default=PROJECT / "assets", help="corpus folder (default: assets/)")
    args = parser.parse_args()

    ldr_dir = args.assets / "synthetic"
    hdr_dir = args.assets / "synthetic_hdr"
    ldr_dir.mkdir(parents=True, exist_ok=True)
    hdr_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name, (w, h, pixels) in ldr_images():
        write_png(ldr_dir / f"{name}.png", w, h, pixels)
        count += 1
    for name, (w, h, pixels) in hdr_images():
        write_hdr(hdr_dir / f"{name}.hdr", w, h, pixels)
        count += 1
    print(f"{count} images in {ldr_dir} and {hdr_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
