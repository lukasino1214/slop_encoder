#include "bc7.hpp"

namespace slop::detail {
    namespace {
        using Rgba = std::array<i32, 4>;

        struct Candidate {
            std::array<u32, 4> q0 = {};  // 7-bit endpoint fields
            std::array<u32, 4> q1 = {};
            u32 p0 = 0;
            u32 p1 = 0;
            std::array<u32, 16> indices = {};
            f32 error = std::numeric_limits<f32>::infinity();
        };

        // 7-bit field q nearest to an 8-bit target once the p-bit is appended: decoded value = 2q + p.
        [[nodiscard]] auto quantize7(i32 target, u32 p) -> u32 {
            return static_cast<u32>(clamp_to((target - static_cast<i32>(p) + 1) >> 1, 0, 127));
        }

        auto fit(const BlockRgba8& pixels, const Rgba& e0, const Rgba& e1, u32 p0, u32 p1, const Weights& w) -> Candidate {
            Candidate c{.p0 = p0, .p1 = p1};
            Rgba a{};
            Rgba b{};
            for(u32 ch = 0; ch < 4; ++ch) {
                c.q0[ch] = quantize7(e0[ch], p0);
                c.q1[ch] = quantize7(e1[ch], p1);
                a[ch] = static_cast<i32>(c.q0[ch] * 2 + p0);
                b[ch] = static_cast<i32>(c.q1[ch] * 2 + p1);
            }
            std::array<Rgba, 16> palette{};
            for(u32 k = 0; k < 16; ++k) {
                for(u32 ch = 0; ch < 4; ++ch) { palette[k][ch] = ((64 - weights4[k]) * a[ch] + weights4[k] * b[ch] + 32) >> 6; }
            }
            c.error = 0;
            for(u32 i = 0; i < 16; ++i) {
                f32 best = std::numeric_limits<f32>::infinity();
                for(u32 k = 0; k < 16; ++k) {
                    f32 e = 0;
                    for(u32 ch = 0; ch < 4; ++ch) { e += w.w[ch] * square(static_cast<f32>(pixels[i * 4 + ch] - palette[k][ch])); }
                    if(e < best) {
                        best = e;
                        c.indices[i] = k;
                    }
                }
                c.error += best;
            }
            return c;
        }
    }

    void encode_bc7_block(const BlockRgba8& pixels, const Settings& settings, u8* out16) {
        // Bounding box and mean.
        Rgba lo = {255, 255, 255, 255};
        Rgba hi = {0, 0, 0, 0};
        std::array<f32, 4> mean = {};
        for(u32 i = 0; i < 16; ++i) {
            for(u32 ch = 0; ch < 4; ++ch) {
                const i32 v = pixels[i * 4 + ch];
                lo[ch] = std::min(lo[ch], v);
                hi[ch] = std::max(hi[ch], v);
                mean[ch] += static_cast<f32>(v) / 16.0f;
            }
        }
        // Orient the box along the colours' diagonal: a channel that falls while the widest channel rises swaps
        // its two ends.
        u32 reference = 0;
        for(u32 ch = 1; ch < 4; ++ch) {
            if(hi[ch] - lo[ch] > hi[reference] - lo[reference]) { reference = ch; }
        }
        for(u32 ch = 0; ch < 4; ++ch) {
            if(ch == reference) { continue; }
            f32 covariance = 0;
            for(u32 i = 0; i < 16; ++i) {
                covariance += (static_cast<f32>(pixels[i * 4 + ch]) - mean[ch]) * (static_cast<f32>(pixels[i * 4 + reference]) - mean[reference]);
            }
            if(covariance < 0) { std::swap(lo[ch], hi[ch]); }
        }

        Candidate best;
        for(u32 p0 = 0; p0 < 2; ++p0) {
            for(u32 p1 = 0; p1 < 2; ++p1) {
                Candidate c = fit(pixels, lo, hi, p0, p1, settings.weights);
                if(c.error < best.error) { best = c; }
            }
        }

        // The anchor (pixel 0) index is stored with 3 bits, so its top bit must be 0. Swapping the endpoints and
        // mirroring every index (k -> 15 - k) decodes to exactly the same colours.
        if(best.indices[0] >= 8) {
            std::swap(best.q0, best.q1);
            std::swap(best.p0, best.p1);
            for(u32& index : best.indices) { index = 15 - index; }
        }

        BitWriter128 bits;
        bits.put(1u << 6, 7);  // mode 6
        for(u32 ch = 0; ch < 4; ++ch) {
            bits.put(best.q0[ch], 7);
            bits.put(best.q1[ch], 7);
        }
        bits.put(best.p0, 1);
        bits.put(best.p1, 1);
        bits.put(best.indices[0], 3);
        for(u32 i = 1; i < 16; ++i) { bits.put(best.indices[i], 4); }
        bits.store(out16);
    }
}
