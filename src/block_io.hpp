#pragma once

// Reads one 4x4 block out of an ImageView. Pixels past the right or bottom edge repeat the last column or row.

#include "common.hpp"
#include "half.hpp"

namespace slop::detail {
    // Byte offsets of the 16 pixels of block (bx, by), edge-clamped.
    struct BlockAddress {
        std::array<std::size_t, 4> row_offset = {};
        std::array<std::size_t, 4> column_offset = {};
        bool interior = false;  // the whole block lies inside the surface
    };

    [[nodiscard]] inline auto block_address(const ImageView& s, std::size_t pitch, u32 bx, u32 by, u32 bytes_per_pixel) -> BlockAddress {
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

    // The RGBA8 blocks (unorm or snorm bytes, unchanged) of one block row, as 16 words each with R in the low byte: the
    // input of the colour kernel and the channel encoder. The 4 (edge-clamped) pixel rows are found once per block row.
    struct BlockRowWords {
        std::array<const u8*, 4> row = {};
        u32 width = 0;

        BlockRowWords(const ImageView& s, std::size_t pitch, u32 by) : width(s.width) {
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

    // AlphaMode::Opaque: the alpha of n pixel words (as BlockRowWords loads them, alpha in the high byte) set to 255, so
    // every encoder sees opaque blocks whatever the source's alpha holds.
    inline void force_opaque_alpha(u32* px, std::size_t n) {
        for(std::size_t i = 0; i < n; ++i) { px[i] |= 0xFF000000u; }
    }

    // RGB of a float block as half floats (raw bits), made representable in the target format (sanitize_half).
    inline void load_block_half(const ImageView& s, std::size_t pitch, u32 bx, u32 by, bool is_signed, BlockHalf& out) {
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
