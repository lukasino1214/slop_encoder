#pragma once

// Reads one 4x4 block out of a Surface. Pixels past the right or bottom edge repeat the last column or row.

#include "common.hpp"
#include "half.hpp"

namespace slop::detail {
    [[nodiscard]] constexpr auto pixel_bytes(PixelType type) -> u32 {
        switch(type) {
        case PixelType::RGBA8_UNORM:
        case PixelType::RGBA8_SNORM: return 4;
        case PixelType::RGBA16_FLOAT: return 8;
        case PixelType::RGBA32_FLOAT: return 16;
        }
        return 0;
    }

    // Byte offsets of the 16 pixels of block (bx, by), edge-clamped.
    struct BlockAddress {
        std::array<std::size_t, 4> row_offset = {};
        std::array<std::size_t, 4> column_offset = {};
        bool interior = false;  // the whole block lies inside the surface
    };

    [[nodiscard]] inline auto block_address(const Surface& s, std::size_t pitch, u32 bx, u32 by, u32 bytes_per_pixel) -> BlockAddress {
        BlockAddress a;
        const u32 x0 = bx * 4;
        const u32 y0 = by * 4;
        a.interior = x0 + 4 <= s.width && y0 + 4 <= s.height;
        for(u32 i = 0; i < 4; ++i) {
            a.row_offset[i] = static_cast<std::size_t>(std::min(y0 + i, s.height - 1)) * pitch;
            a.column_offset[i] = static_cast<std::size_t>(std::min(x0 + i, s.width - 1)) * bytes_per_pixel;
        }
        return a;
    }

    // RGBA8 (unorm or snorm bytes, unchanged) into 64 bytes.
    inline void load_block_bytes(const Surface& s, std::size_t pitch, u32 bx, u32 by, u8* out64) {
        const auto* base = static_cast<const u8*>(s.pixels);
        const BlockAddress a = block_address(s, pitch, bx, by, 4);
        if(a.interior) {
            for(u32 row = 0; row < 4; ++row) { std::memcpy(out64 + row * 16, base + a.row_offset[row] + a.column_offset[0], 16); }
            return;
        }
        for(u32 row = 0; row < 4; ++row) {
            for(u32 col = 0; col < 4; ++col) { std::memcpy(out64 + (row * 4 + col) * 4, base + a.row_offset[row] + a.column_offset[col], 4); }
        }
    }

    // The RGBA8 blocks (unorm or snorm bytes, unchanged) of one block row, as 16 words each with R in the low byte: the
    // input of the colour kernel and the channel encoder. The 4 (edge-clamped) pixel rows are found once per block row.
    struct BlockRowWords {
        std::array<const u8*, 4> row = {};
        u32 width = 0;

        BlockRowWords(const Surface& s, std::size_t pitch, u32 by) : width(s.width) {
            for(u32 i = 0; i < 4; ++i) { row[i] = static_cast<const u8*>(s.pixels) + (static_cast<std::size_t>(std::min(by * 4 + i, s.height - 1)) * pitch); }
        }

        void load(u32 bx, u32* out16) const {
            const u32 x0 = bx * 4;
            if(x0 + 4 <= width) {
                for(u32 i = 0; i < 4; ++i) { std::memcpy(out16 + (i * 4), row[i] + (static_cast<std::size_t>(x0) * 4), 16); }
            } else {
                for(u32 i = 0; i < 4; ++i) {
                    for(u32 c = 0; c < 4; ++c) { std::memcpy(out16 + (i * 4) + c, row[i] + (static_cast<std::size_t>(std::min(x0 + c, width - 1)) * 4), 4); }
                }
            }
            if constexpr(std::endian::native == std::endian::big) {
                for(u32 i = 0; i < 16; ++i) { out16[i] = std::byteswap(out16[i]); }
            }
        }
    };

    // RGB of a float block as half floats (raw bits), made representable in the target format:
    //   unsigned: NaN and negatives become +0, values above 65504 (and +inf) become 65504;
    //   signed:   NaN becomes +0, magnitudes above 65504 (and inf) become +-65504.
    [[nodiscard]] inline auto sanitize_half(u16 h, bool is_signed) -> u16 {
        const u16 magnitude = h & 0x7FFFu;
        const bool negative = (h & 0x8000u) != 0;
        if(magnitude > 0x7C00u) { return 0; }  // NaN
        const u16 clamped = std::min<u16>(magnitude, 0x7BFFu);
        if(!is_signed) { return negative ? u16{0} : clamped; }
        if(clamped == 0) { return 0; }  // -0 -> +0
        return negative ? static_cast<u16>(clamped | 0x8000u) : clamped;
    }

    inline void load_block_half(const Surface& s, std::size_t pitch, u32 bx, u32 by, bool is_signed, BlockHalf& out) {
        const auto* base = static_cast<const u8*>(s.pixels);
        const u32 bpp = pixel_bytes(s.type);
        const BlockAddress a = block_address(s, pitch, bx, by, bpp);
        for(u32 row = 0; row < 4; ++row) {
            for(u32 col = 0; col < 4; ++col) {
                const u8* p = base + a.row_offset[row] + a.column_offset[col];
                const u32 pixel = row * 4 + col;
                for(u32 c = 0; c < 3; ++c) {
                    u16 h = 0;
                    if(s.type == PixelType::RGBA16_FLOAT) {
                        std::memcpy(&h, p + c * 2, 2);
                    } else {
                        f32 f = 0;
                        std::memcpy(&f, p + c * 4, 4);
                        h = float_to_half(f);
                    }
                    out[pixel * 3 + c] = sanitize_half(h, is_signed);
                }
            }
        }
    }
}
