#pragma once

#include <image/image.hpp>
#include <metrics/psnr.hpp>

namespace slopbench {
    using Lab = std::array<f64, 3>;

    // sRGB-encoded 8-bit colour -> CIELAB (D65 white, the sRGB / Rec. 709 primaries).
    auto srgb_to_lab(u8 r, u8 g, u8 b) -> Lab;

    // CIEDE2000 colour difference, as in Sharma, Wu and Dalal, "The CIEDE2000 Color-Difference Formula:
    // Implementation Notes, Supplementary Test Data, and Mathematical Observations" (2005); kL = kC = kH = 1.
    auto ciede2000(const Lab& a, const Lab& b) -> f64;

    struct DeltaE {
        f64 mean = not_measured;
        f64 p99 = not_measured;  // 99th percentile over pixels (histogram with 0.01 bins)
    };

    // Per-pixel CIEDE2000 between two sRGB colour images over the top-left width x height region (alpha ignored).
    auto delta_e_2000(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height) -> DeltaE;
}
