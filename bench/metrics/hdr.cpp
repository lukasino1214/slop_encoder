#include <metrics/hdr.hpp>

namespace slopbench {
    namespace {
        // (2^c * v)^(1/2.2) = 2^(c/2.2) * v^(1/2.2): the power is taken once per value, the exposure is a multiply.
        auto gamma(f32 v) -> f64 { return std::pow(std::max(0.0, s_cast<f64>(v)), 1.0 / 2.2); }
        auto expose(f64 gamma_value, f64 gamma_scale) -> f64 {
            return std::clamp(std::round(255.0 * gamma_value * gamma_scale), 0.0, 255.0);
        }
    }

    auto compare_hdr(const ImageRgbaF32& reference, const ImageRgbaF32& test, u32 width, u32 height) -> HdrError {
        DEBUG_ASSERT(width <= reference.width && height <= reference.height);
        DEBUG_ASSERT(width <= test.width && height <= test.height);

        constexpr i32 exposures = mpsnr_max_exposure - mpsnr_min_exposure + 1;
        std::array<f64, exposures> gamma_scales = {};
        for(i32 i = 0; i < exposures; ++i) { gamma_scales[s_cast<usize>(i)] = std::pow(std::exp2(s_cast<f64>(mpsnr_min_exposure + i)), 1.0 / 2.2); }

        f64 exposed_sse = 0;
        f64 log_sse = 0;
        f64 linear_sse = 0;
        for(u32 y = 0; y < height; ++y) {
            const f32* a = reference.at(0, y);
            const f32* b = test.at(0, y);
            for(u32 x = 0; x < width; ++x, a += 4, b += 4) {
                for(u32 c = 0; c < 3; ++c) {
                    const f64 d = s_cast<f64>(a[c]) - s_cast<f64>(b[c]);
                    linear_sse += d * d;
                    const f64 dl = std::log2(1.0 + s_cast<f64>(std::max(0.0f, a[c]))) - std::log2(1.0 + s_cast<f64>(std::max(0.0f, b[c])));
                    log_sse += dl * dl;
                    const f64 ga = gamma(a[c]);
                    const f64 gb = gamma(b[c]);
                    for(const f64 scale : gamma_scales) {
                        const f64 de = expose(ga, scale) - expose(gb, scale);
                        exposed_sse += de * de;
                    }
                }
            }
        }

        const f64 pixels = s_cast<f64>(width) * s_cast<f64>(height);
        HdrError result;
        // Sum over channels per pixel, mean over pixels and exposures; the peak is 3 * 255^2 to match.
        const f64 mse = exposed_sse / (pixels * exposures);
        result.mpsnr = mse <= 0.0 ? std::numeric_limits<f64>::infinity() : 10.0 * std::log10(3.0 * 255.0 * 255.0 / mse);
        result.log_rmse = std::sqrt(log_sse / (pixels * 3.0));
        result.rmse = std::sqrt(linear_sse / (pixels * 3.0));
        return result;
    }

    auto sanitize_for_bc6h(ImageRgbaF32& image) -> u64 {
        u64 changed = 0;
        for(usize i = 0; i < image.data.size(); ++i) {
            f32& v = image.data[i];
            if(i % 4 == 3) {
                v = 1.0f;
                continue;
            }
            const f32 clean = std::isnan(v) || v < 0.0f ? 0.0f : std::min(v, 65504.0f);
            if(clean != v) {
                v = clean;
                ++changed;
            }
        }
        return changed;
    }
}
