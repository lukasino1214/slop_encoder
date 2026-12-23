#include <metrics/psnr.hpp>

namespace slopbench {
    auto psnr_from_mse(f64 mse, f64 peak) -> f64 {
        if(std::isnan(mse)) { return not_measured; }
        if(mse <= 0.0) { return std::numeric_limits<f64>::infinity(); }
        return 10.0 * std::log10(peak * peak / mse);
    }

    auto compare_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels, bool measure_alpha) -> LdrError {
        DEBUG_ASSERT(width <= reference.width && height <= reference.height);
        DEBUG_ASSERT(width <= test.width && height <= test.height);

        const u32 colour_channels = channels == Channels::R ? 1u : channels == Channels::RG ? 2u : 3u;
        const bool alpha = measure_alpha && channels == Channels::RGBA;

        std::array<u64, 4> sse = {};
        f64 luma_sse = 0.0;
        for(u32 y = 0; y < height; ++y) {
            const u8* a = reference.at(0, y);
            const u8* b = test.at(0, y);
            f64 row_luma_sse = 0.0;
            for(u32 x = 0; x < width; ++x, a += 4, b += 4) {
                std::array<i32, 4> d = {};
                for(u32 c = 0; c < 4; ++c) {
                    d[c] = s_cast<i32>(a[c]) - s_cast<i32>(b[c]);
                    sse[c] += s_cast<u64>(d[c] * d[c]);
                }
                const f64 dy = (0.2126 * d[0]) + (0.7152 * d[1]) + (0.0722 * d[2]);
                row_luma_sse += dy * dy;
            }
            luma_sse += row_luma_sse;
        }

        const f64 pixels = s_cast<f64>(width) * s_cast<f64>(height);
        LdrError result;
        u64 colour_sse = 0;
        for(u32 c = 0; c < colour_channels; ++c) {
            colour_sse += sse[c];
            result.channel_mse[c] = s_cast<f64>(sse[c]) / pixels;
            result.channel_psnr[c] = psnr_from_mse(result.channel_mse[c]);
        }
        if(alpha) {
            result.channel_mse[3] = s_cast<f64>(sse[3]) / pixels;
            result.channel_psnr[3] = psnr_from_mse(result.channel_mse[3]);
        }
        result.mse = s_cast<f64>(colour_sse) / (pixels * colour_channels);
        result.psnr = psnr_from_mse(result.mse);
        result.rmse = std::sqrt(result.mse);
        if(colour_channels == 3) { result.psnr_y = psnr_from_mse(luma_sse / pixels); }
        return result;
    }
}
