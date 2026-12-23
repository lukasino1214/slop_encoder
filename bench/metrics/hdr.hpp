#pragma once

#include <image/image.hpp>

namespace slopbench {
    struct HdrError {
        f64 mpsnr = 0;     // dB, multi-exposure PSNR
        f64 log_rmse = 0;  // RMSE of log2(1 + x) over RGB
        f64 rmse = 0;      // RMSE of the linear float values over RGB
    };

    // Exposure range of the multi-exposure PSNR, in stops.
    inline constexpr i32 mpsnr_min_exposure = -4;
    inline constexpr i32 mpsnr_max_exposure = 4;

    // mPSNR after Munkberg et al., "High Dynamic Range Texture Compression for Graphics Hardware" (2006): both
    // images are exposed at 2^c for every integer c in [mpsnr_min_exposure, mpsnr_max_exposure], mapped with
    // T(v) = clamp(round(255 * (2^c * v)^(1/2.2)), 0, 255), and the squared RGB differences are averaged over all
    // exposures and pixels: mPSNR = 10 * log10(3 * 255^2 / MSE). Compares the top-left width x height region.
    auto compare_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height) -> HdrError;

    // Makes an HDR source representable in BC6H UF16: NaN and negatives become 0, values above 65504 are clamped.
    // The result is the reference the metrics compare against.
    auto sanitize_for_bc6h(ImageRgbaF32& image) -> u64;  // returns the number of values changed
}
