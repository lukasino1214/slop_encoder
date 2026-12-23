#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>

namespace slopbench {
    inline constexpr f64 not_measured = std::numeric_limits<f64>::quiet_NaN();

    // PSNR in dB for a mean squared error of 8-bit values: 10 * log10(255^2 / mse). Infinite when mse is 0.
    auto psnr_from_mse(f64 mse, f64 peak = 255.0) -> f64;

    struct LdrError {
        // Combined over the colour channels the format stores: R (BC4), RG (BC5) or RGB (BC1, BC3, BC7).
        f64 mse = not_measured;
        f64 psnr = not_measured;
        f64 rmse = not_measured;
        // RGB formats only: PSNR of Rec. 709 luma (0.2126 R + 0.7152 G + 0.0722 B) computed on the stored values.
        // Brightness error dominates what people see, so encoders that weight their error perceptually win here.
        f64 psnr_y = not_measured;
        // Per channel R, G, B, A. NaN for channels that are not measured. Alpha is measured only for formats that
        // store it (BC3, BC7) and only when the source has alpha.
        std::array<f64, 4> channel_mse = {not_measured, not_measured, not_measured, not_measured};
        std::array<f64, 4> channel_psnr = {not_measured, not_measured, not_measured, not_measured};
    };

    // Compares the top-left width x height region of two RGBA8 images (the reference may be larger, e.g. padded).
    auto compare_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels, bool measure_alpha) -> LdrError;
}
