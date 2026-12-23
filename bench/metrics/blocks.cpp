#include <metrics/blocks.hpp>

#include <metrics/hdr.hpp>

namespace slopbench {
    namespace {
        auto summarize(std::vector<f64>& block_psnr, f64 bad_db) -> BlockError {
            BlockError result;
            if(block_psnr.empty()) { return result; }
            usize bad = 0;
            for(const f64 p : block_psnr) { bad += p < bad_db ? 1u : 0u; }
            // Nearest rank: the smallest value with at least 1% of the blocks at or below it.
            const usize rank = std::max<usize>(1, s_cast<usize>(std::ceil(0.01 * s_cast<f64>(block_psnr.size())))) - 1;
            std::nth_element(block_psnr.begin(), block_psnr.begin() + s_cast<isize>(rank), block_psnr.end());
            result.psnr_p1 = block_psnr[rank];
            result.psnr_min = *std::min_element(block_psnr.begin(), block_psnr.begin() + s_cast<isize>(rank) + 1);
            result.bad_share = s_cast<f64>(bad) / s_cast<f64>(block_psnr.size());
            return result;
        }
    }

    auto block_error_ldr(const ImageRgba8& reference, const ImageRgba8& test, u32 width, u32 height, Channels channels, f64 bad_db) -> BlockError {
        const u32 colour_channels = channels == Channels::R ? 1u : channels == Channels::RG ? 2u : 3u;
        std::vector<f64> block_psnr;
        block_psnr.reserve(s_cast<usize>(blocks_across(width)) * blocks_across(height));
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4) {
                u64 sse = 0;
                u32 pixels = 0;
                for(u32 y = by; y < std::min(by + 4, height); ++y) {
                    const u8* a = reference.at(bx, y);
                    const u8* b = test.at(bx, y);
                    for(u32 x = bx; x < std::min(bx + 4, width); ++x, a += 4, b += 4, ++pixels) {
                        for(u32 c = 0; c < colour_channels; ++c) {
                            const i32 d = s_cast<i32>(a[c]) - s_cast<i32>(b[c]);
                            sse += s_cast<u64>(d * d);
                        }
                    }
                }
                block_psnr.push_back(psnr_from_mse(s_cast<f64>(sse) / (s_cast<f64>(pixels) * colour_channels)));
            }
        }
        return summarize(block_psnr, bad_db);
    }

    auto block_error_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height, f64 bad_db) -> BlockError {
        constexpr i32 exposures = mpsnr_max_exposure - mpsnr_min_exposure + 1;
        std::array<f64, exposures> gamma_scales = {};
        for(i32 i = 0; i < exposures; ++i) { gamma_scales[s_cast<usize>(i)] = std::pow(std::exp2(s_cast<f64>(mpsnr_min_exposure + i)), 1.0 / 2.2); }
        const auto gamma = [](f32 v) { return std::pow(std::max(0.0, s_cast<f64>(v)), 1.0 / 2.2); };
        const auto expose = [](f64 g, f64 scale) { return std::clamp(std::round(255.0 * g * scale), 0.0, 255.0); };

        std::vector<f64> block_psnr;
        block_psnr.reserve(s_cast<usize>(blocks_across(width)) * blocks_across(height));
        for(u32 by = 0; by < height; by += 4) {
            for(u32 bx = 0; bx < width; bx += 4) {
                f64 sse = 0;
                u32 pixels = 0;
                for(u32 y = by; y < std::min(by + 4, height); ++y) {
                    const f32* a = reference.at(bx, y);
                    const f32* b = test.at(bx, y);
                    for(u32 x = bx; x < std::min(bx + 4, width); ++x, a += 4, b += 4, ++pixels) {
                        for(u32 c = 0; c < 3; ++c) {
                            const f64 ga = gamma(a[c]);
                            const f64 gb = gamma(b[c]);
                            for(const f64 scale : gamma_scales) {
                                const f64 d = expose(ga, scale) - expose(gb, scale);
                                sse += d * d;
                            }
                        }
                    }
                }
                const f64 mse = sse / (s_cast<f64>(pixels) * exposures);
                block_psnr.push_back(mse <= 0.0 ? std::numeric_limits<f64>::infinity() : 10.0 * std::log10(3.0 * 255.0 * 255.0 / mse));
            }
        }
        return summarize(block_psnr, bad_db);
    }
}
