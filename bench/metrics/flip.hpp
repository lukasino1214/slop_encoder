#pragma once

#include <image/image.hpp>
#include <metrics/psnr.hpp>

namespace slopbench {
    // NVIDIA's FLIP (Andersson et al. 2020, HDR-FLIP 2021): a perceptual difference in [0, 1] per pixel, modelling a
    // viewer who flips between the two images. ppd is the assumed pixels per degree of visual angle; 0 means FLIP's
    // default (0.7 m from a 0.7 m wide 4K monitor, about 67).
    struct FlipError {
        f64 mean = not_measured;
        f64 p99 = not_measured;  // 99th percentile over pixels (histogram with 1e-4 bins)
    };

    // The image is evaluated in tiles with a margin of at least the filters' radius, which gives the same per-pixel
    // values as one whole-image evaluation while keeping memory small (FLIP holds about 100 bytes per pixel).
    // error_map, when given, receives the magma-coloured FLIP map (width x height).

    // LDR-FLIP of two sRGB-encoded images (alpha ignored).
    auto flip_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, f32 ppd, ImageRgba8* error_map = nullptr) -> FlipError;
    // HDR-FLIP of two linear images. The exposure range comes from the reference, as in the FLIP tool (ACES tone mapper).
    auto flip_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height, f32 ppd, ImageRgba8* error_map = nullptr) -> FlipError;
}
