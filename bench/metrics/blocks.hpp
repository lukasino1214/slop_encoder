#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>
#include <metrics/psnr.hpp>

namespace slopbench {
    // Worst-block error: averages hide a few badly encoded blocks, which are what people notice. Every 4x4 block gets
    // its own PSNR over the pixels inside the image (edge blocks of a size that is not a multiple of 4 count only
    // those), and the distribution's low end is reported.
    struct BlockError {
        f64 psnr_p1 = not_measured;    // 1st percentile of block PSNR: 1% of the blocks are at or below it (dB)
        f64 psnr_min = not_measured;   // the worst block (dB)
        f64 bad_share = not_measured;  // share of blocks below the threshold
    };

    // LDR: PSNR over the channels `psnr` uses (R, RG or RGB; alpha is not included).
    auto block_error_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels, f64 bad_db) -> BlockError;
    // BC6H: per-block mPSNR with the same exposures and formula as compare_hdr.
    auto block_error_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height, f64 bad_db) -> BlockError;
}
