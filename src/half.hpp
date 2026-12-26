#pragma once

#include "common.hpp"

namespace slop::detail {
    // IEEE half (raw bits) to float, exact.
    [[nodiscard]] inline auto half_to_float(u16 h) -> f32 {
        const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
        const u32 exponent = (h >> 10) & 0x1Fu;
        u32 mantissa = h & 0x3FFu;
        u32 bits = 0;
        if(exponent == 0x1F) {
            bits = sign | 0x7F800000u | (mantissa << 13);  // inf / NaN
        } else if(exponent != 0) {
            bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
        } else if(mantissa != 0) {
            // Subnormal: normalise.
            u32 e = 113;
            while((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((mantissa & 0x3FFu) << 13);
        } else {
            bits = sign;
        }
        return std::bit_cast<f32>(bits);
    }

    // Float to IEEE half (raw bits), round to nearest even. NaN stays NaN, overflow becomes infinity.
    // (constexpr, and sanitize_half too: so nvcc compiles them for the GPU as well, see cmake/cuda.cmake.)
    [[nodiscard]] constexpr auto float_to_half(f32 f) -> u16 {
        const u32 bits = std::bit_cast<u32>(f);
        const u16 sign = static_cast<u16>((bits >> 16) & 0x8000u);
        const u32 abs = bits & 0x7FFFFFFFu;
        if(abs >= 0x7F800000u) { return static_cast<u16>(sign | 0x7C00u | (abs > 0x7F800000u ? 0x200u : 0u)); }
        if(abs >= 0x477FF000u) { return static_cast<u16>(sign | 0x7C00u); }  // rounds to above 65504
        if(abs < 0x38800000u) {
            // Subnormal or zero in half precision.
            if(abs < 0x33000000u) { return sign; }  // below half the smallest subnormal
            const u32 exponent = abs >> 23;
            const u32 mantissa = (abs & 0x7FFFFFu) | 0x800000u;
            const u32 shift = 126 - exponent;  // 14 + (113 - exponent - 1)
            const u32 value = mantissa >> shift;
            const u32 rest = mantissa & ((1u << shift) - 1u);
            const u32 halfway = 1u << (shift - 1);
            const u32 rounded = value + ((rest > halfway || (rest == halfway && (value & 1u) != 0)) ? 1u : 0u);
            return static_cast<u16>(sign | rounded);
        }
        const u32 rebased = abs - 0x38000000u;  // exponent 127 -> 15
        const u32 value = rebased >> 13;
        const u32 rest = rebased & 0x1FFFu;
        const u32 rounded = value + ((rest > 0x1000u || (rest == 0x1000u && (value & 1u) != 0)) ? 1u : 0u);
        return static_cast<u16>(sign | rounded);
    }

    // A half (raw bits) made representable in the target format:
    //   unsigned: NaN and negatives become +0, values above 65504 (and +inf) become 65504;
    //   signed:   NaN becomes +0, magnitudes above 65504 (and inf) become +-65504.
    [[nodiscard]] constexpr auto sanitize_half(u16 h, bool is_signed) -> u16 {
        const u32 magnitude = h & 0x7FFFu;
        const bool negative = (h & 0x8000u) != 0;
        if(magnitude > 0x7C00u) { return 0; }  // NaN
        const u32 clamped = magnitude < 0x7BFFu ? magnitude : 0x7BFFu;
        if(!is_signed) { return negative ? u16{0} : static_cast<u16>(clamped); }
        if(clamped == 0) { return 0; }  // -0 -> +0
        return static_cast<u16>(negative ? (clamped | 0x8000u) : clamped);
    }
}
