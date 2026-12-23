#include "bc6h.hpp"

namespace slop::detail {
    namespace {
        constexpr i32 endpoint_bits = 10;  // mode 11

        // Half bits as an integer that orders like the value: the bits themselves when unsigned, sign-magnitude
        // turned into a signed integer otherwise. The encoder works in this domain, which is roughly logarithmic.
        [[nodiscard]] auto to_int(u16 h, bool is_signed) -> i32 {
            if(is_signed && (h & 0x8000u) != 0) { return -static_cast<i32>(h & 0x7FFFu); }
            return static_cast<i32>(h);
        }

        // Endpoint field -> 16-bit intermediate, as the BC6H specification gives it.
        [[nodiscard]] auto unquantize(i32 q, bool is_signed) -> i32 {
            if(!is_signed) {
                if(q == 0) { return 0; }
                if(q == (1 << endpoint_bits) - 1) { return 0xFFFF; }
                return ((q << 16) + 0x8000) >> endpoint_bits;
            }
            const bool negative = q < 0;
            const i32 m = negative ? -q : q;
            i32 unq = 0;
            if(m == 0) {
                unq = 0;
            } else if(m >= (1 << (endpoint_bits - 1)) - 1) {
                unq = 0x7FFF;
            } else {
                unq = ((m << 15) + 0x4000) >> (endpoint_bits - 1);
            }
            return negative ? -unq : unq;
        }

        // Interpolated intermediate -> final value in the to_int() domain.
        [[nodiscard]] auto finish(i32 v, bool is_signed) -> i32 {
            if(!is_signed) { return (v * 31) >> 6; }
            return v < 0 ? -(((-v) * 31) >> 5) : (v * 31) >> 5;
        }

        [[nodiscard]] auto interpolate(i32 a, i32 b, u32 index) -> i32 { return (a * (64 - weights4[index]) + b * weights4[index] + 32) >> 6; }

        // The endpoint field whose decoded value is nearest to x. Decoded values are about 31q + 15 (unsigned) or
        // 62q + 31 (signed), so the search starts there.
        [[nodiscard]] auto quantize_endpoint(i32 x, bool is_signed) -> i32 {
            const i32 lo = is_signed ? -(1 << (endpoint_bits - 1)) : 0;
            const i32 hi = is_signed ? (1 << (endpoint_bits - 1)) - 1 : (1 << endpoint_bits) - 1;
            const i32 estimate = is_signed ? x / 62 : x / 31;
            i32 best = clamp_to(estimate, lo, hi);
            i32 best_error = std::numeric_limits<i32>::max();
            for(i32 q = std::max(lo, estimate - 2); q <= std::min(hi, estimate + 2); ++q) {
                const i32 error = std::abs(finish(unquantize(q, is_signed), is_signed) - x);
                if(error < best_error) {
                    best_error = error;
                    best = q;
                }
            }
            return best;
        }
    }

    void encode_bc6h_block(const BlockHalf& pixels, bool is_signed, const Settings& settings, u8* out16) {
        std::array<i32, 48> x{};
        for(u32 i = 0; i < 48; ++i) { x[i] = to_int(pixels[i], is_signed); }

        std::array<i32, 3> lo = {x[0], x[1], x[2]};
        std::array<i32, 3> hi = lo;
        std::array<f32, 3> mean = {};
        for(u32 i = 0; i < 16; ++i) {
            for(u32 c = 0; c < 3; ++c) {
                lo[c] = std::min(lo[c], x[i * 3 + c]);
                hi[c] = std::max(hi[c], x[i * 3 + c]);
                mean[c] += static_cast<f32>(x[i * 3 + c]) / 16.0f;
            }
        }
        u32 reference = 0;
        for(u32 c = 1; c < 3; ++c) {
            if(hi[c] - lo[c] > hi[reference] - lo[reference]) { reference = c; }
        }
        for(u32 c = 0; c < 3; ++c) {
            if(c == reference) { continue; }
            f32 covariance = 0;
            for(u32 i = 0; i < 16; ++i) { covariance += (static_cast<f32>(x[i * 3 + c]) - mean[c]) * (static_cast<f32>(x[i * 3 + reference]) - mean[reference]); }
            if(covariance < 0) { std::swap(lo[c], hi[c]); }
        }

        std::array<i32, 3> q0{};
        std::array<i32, 3> q1{};
        std::array<std::array<i32, 3>, 16> palette{};
        for(u32 c = 0; c < 3; ++c) {
            q0[c] = quantize_endpoint(lo[c], is_signed);
            q1[c] = quantize_endpoint(hi[c], is_signed);
            const i32 a = unquantize(q0[c], is_signed);
            const i32 b = unquantize(q1[c], is_signed);
            for(u32 k = 0; k < 16; ++k) { palette[k][c] = finish(interpolate(a, b, k), is_signed); }
        }

        std::array<u32, 16> indices{};
        for(u32 i = 0; i < 16; ++i) {
            f32 best = std::numeric_limits<f32>::infinity();
            for(u32 k = 0; k < 16; ++k) {
                f32 e = 0;
                for(u32 c = 0; c < 3; ++c) { e += settings.weights.w[c] * square(static_cast<f32>(x[i * 3 + c] - palette[k][c])); }
                if(e < best) {
                    best = e;
                    indices[i] = k;
                }
            }
        }
        // Anchor index (pixel 0) has 3 bits: mirror the block if its top bit is set (same decoded values).
        if(indices[0] >= 8) {
            std::swap(q0, q1);
            for(u32& index : indices) { index = 15 - index; }
        }

        BitWriter128 bits;
        bits.put(0x03, 5);  // mode 11
        for(u32 c = 0; c < 3; ++c) { bits.put(static_cast<u32>(q0[c]) & 0x3FFu, 10); }
        for(u32 c = 0; c < 3; ++c) { bits.put(static_cast<u32>(q1[c]) & 0x3FFu, 10); }
        bits.put(indices[0], 3);
        for(u32 i = 1; i < 16; ++i) { bits.put(indices[i], 4); }
        bits.store(out16);
    }
}
