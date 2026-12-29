#pragma once

// Internal helpers shared by the block encoders. Nothing here is part of the public interface.

#include <slop/slop.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// Marks a loop that should stay one vector operation per iteration instead of being unrolled first.
#if defined(__clang__)
    #define SLOP_VECTOR _Pragma("clang loop unroll(disable)")
#else
    #define SLOP_VECTOR
#endif
// For small evaluators on a fast path, and to keep a large frame out of its caller.
#if defined(_MSC_VER) && !defined(__clang__)
    #define SLOP_INLINE __forceinline
    #define SLOP_NOINLINE __declspec(noinline)
#else
    #define SLOP_INLINE [[gnu::always_inline]] inline
    #define SLOP_NOINLINE [[gnu::noinline]]
#endif

namespace slop::detail {
    // The short names of <slop/base.hpp>, also members of detail so that a using-directive for it brings them along.
    using slop::u8;
    using slop::u16;
    using slop::u32;
    using slop::u64;
    using slop::i8;
    using slop::i16;
    using slop::i32;
    using slop::i64;
    using slop::f32;
    using slop::usize;

    // One 4x4 block of RGB half floats (raw bits), 3 per pixel.
    using BlockHalf = std::array<u16, 48>;

    // Error weights per channel (RGBA), already combined from EncodeOptions.
    struct Weights {
        std::array<f32, 4> w = {1, 1, 1, 1};
    };

    // The options after clamping and sanitising, as the block encoders see them.
    struct Settings {
        Quality tier = Quality::Balanced;
        Weights weights;
        bool bc1_allow_three_color = true;
        u8 bc1_alpha_threshold = 0;  // 0: opaque
        bool force_opaque = false;   // AlphaMode::Opaque: every pixel's alpha is read as 255 (force_opaque_alpha)
        u8 bc7_mode_mask = 0xFF;
    };
    [[nodiscard]] auto make_settings(const EncodeOptions& options) -> Settings;  // src/api.cpp; also for slop::gpu

    [[nodiscard]] constexpr auto pixel_bytes(PixelType type) -> u32 {
        switch(type) {
        case PixelType::RGBA8_UNORM:
        case PixelType::RGBA8_SNORM: return 4;
        case PixelType::RGBA16_FLOAT: return 8;
        case PixelType::RGBA32_FLOAT: return 16;
        }
        return 0;
    }

    inline constexpr u32 format_count = 10;
    [[nodiscard]] constexpr auto valid_format(Format format) -> bool { return static_cast<u32>(format) < format_count; }

    // Bytes from one row of pixels to the next (row_pitch 0: packed), or 0 when that pitch is below one row.
    [[nodiscard]] constexpr auto effective_pitch(u32 width, usize row_pitch, PixelType type) -> usize {
        const usize row = static_cast<usize>(width) * pixel_bytes(type);
        if(row_pitch == 0) { return row; }
        return row_pitch >= row ? row_pitch : 0;
    }

    // a * b * c, or SIZE_MAX on overflow.
    [[nodiscard]] constexpr auto checked_product(usize a, usize b, usize c) -> usize {
        constexpr usize max = std::numeric_limits<usize>::max();
        if(a != 0 && b > max / a) { return max; }
        const usize ab = a * b;
        if(ab != 0 && c > max / ab) { return max; }
        return ab * c;
    }

    template<typename T>
    [[nodiscard]] constexpr auto clamp_to(T value, T lo, T hi) -> T {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    [[nodiscard]] inline auto square(f32 x) -> f32 { return x * x; }

    // Writes fields into a 128-bit block, least significant bit first (the BC6H / BC7 bit order).
    struct BitWriter128 {
        std::array<u64, 2> words = {0, 0};
        u32 position = 0;

        // bits <= 32; the value's higher bits are ignored.
        void put(u32 value, u32 bits) {
            if(bits == 0) { return; }
            const u64 v = static_cast<u64>(value) & ((u64{1} << bits) - 1u);
            const u32 word = position >> 6;
            const u32 offset = position & 63u;
            words[word] |= v << offset;
            if(offset + bits > 64) { words[word + 1] |= v >> (64u - offset); }
            position += bits;
        }

        void store(u8* out16) const {
            for(u32 i = 0; i < 16; ++i) { out16[i] = static_cast<u8>(words[i >> 3] >> ((i & 7u) * 8u)); }
        }
    };

    inline void store_u16le(u8* out, u16 value) {
        out[0] = static_cast<u8>(value);
        out[1] = static_cast<u8>(value >> 8);
    }

    inline void store_u32le(u8* out, u32 value) {
        for(u32 i = 0; i < 4; ++i) { out[i] = static_cast<u8>(value >> (8 * i)); }
    }

    inline void store_u64le(u8* out, u64 value, u32 bytes) {
        for(u32 i = 0; i < bytes; ++i) { out[i] = static_cast<u8>(value >> (8 * i)); }
    }

    // Interpolation weights of 3-bit and 4-bit BC6H / BC7 indices (out of 64).
    inline constexpr std::array<i32, 8> weights3 = {0, 9, 18, 27, 37, 46, 55, 64};
    inline constexpr std::array<i32, 16> weights4 = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
}
