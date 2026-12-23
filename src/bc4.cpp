#include "bc4.hpp"

namespace slop::detail {
    namespace {
        // The 8 values a decoder derives from two endpoints, with the exact rounding of the D3D specification (the
        // same fixed-point weights as the reference decoder, bcdec's precise path).
        [[nodiscard]] auto palette(i32 e0, i32 e1, bool is_signed) -> std::array<i32, 8> {
            static constexpr std::array<i32, 6> w6 = {9363, 18724, 28086, 37450, 46812, 56173};
            static constexpr std::array<i32, 4> w4 = {13107, 26215, 39321, 52429};
            std::array<i32, 8> p{};
            p[0] = e0;
            p[1] = e1;
            if(e0 > e1) {
                for(u32 k = 0; k < 6; ++k) { p[k + 2] = (w6[5 - k] * e0 + w6[k] * e1 + 32768) >> 16; }
            } else {
                for(u32 k = 0; k < 4; ++k) { p[k + 2] = (w4[3 - k] * e0 + w4[k] * e1 + 32768) >> 16; }
                p[6] = is_signed ? -127 : 0;
                p[7] = is_signed ? 127 : 255;
            }
            return p;
        }

        struct Candidate {
            i32 e0 = 0;
            i32 e1 = 0;
            u64 indices = 0;
            i64 error = std::numeric_limits<i64>::max();
        };

        auto fit(const BlockChannel& values, i32 e0, i32 e1, bool is_signed) -> Candidate {
            const auto p = palette(e0, e1, is_signed);
            Candidate c{.e0 = e0, .e1 = e1};
            c.error = 0;
            for(u32 i = 0; i < 16; ++i) {
                u32 best_index = 0;
                i32 best = std::numeric_limits<i32>::max();
                for(u32 k = 0; k < 8; ++k) {
                    const i32 d = values[i] - p[k];
                    if(d * d < best) {
                        best = d * d;
                        best_index = k;
                    }
                }
                c.error += best;
                c.indices |= static_cast<u64>(best_index) << (3 * i);
            }
            return c;
        }
    }

    void encode_bc4_block(const BlockChannel& values, bool is_signed, Tier tier, u8* out8) {
        i32 lo = values[0];
        i32 hi = values[0];
        for(const i32 v : values) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        // 8-value mode needs e0 > e1; a flat block (hi == lo) decodes exactly from index 0 either way.
        Candidate best = fit(values, hi, lo, is_signed);

        if(tier >= Tier::Fast && hi != lo) {
            // 6-value mode (e0 <= e1): the endpoints span the values between the two extremes, which the palette
            // holds exactly.
            const i32 min_value = is_signed ? -127 : 0;
            const i32 max_value = is_signed ? 127 : 255;
            i32 inner_lo = max_value;
            i32 inner_hi = min_value;
            for(const i32 v : values) {
                if(v == min_value || v == max_value) { continue; }
                inner_lo = std::min(inner_lo, v);
                inner_hi = std::max(inner_hi, v);
            }
            if(inner_lo > inner_hi) { inner_lo = inner_hi = min_value; }  // only extremes: any endpoints do
            const Candidate six = fit(values, inner_lo, inner_hi, is_signed);
            if(six.error < best.error) { best = six; }
        }

        out8[0] = static_cast<u8>(best.e0);  // two's complement for snorm
        out8[1] = static_cast<u8>(best.e1);
        store_u64le(out8 + 2, best.indices, 6);
    }

    void encode_bc2_alpha(const BlockRgba8& pixels, u8* out8) {
        u64 bits = 0;
        for(u32 i = 0; i < 16; ++i) {
            const u32 a4 = (static_cast<u32>(pixels[i * 4 + 3]) + 8) / 17;  // nearest multiple of 17
            bits |= static_cast<u64>(a4) << (4 * i);
        }
        store_u64le(out8, bits, 8);
    }
}
