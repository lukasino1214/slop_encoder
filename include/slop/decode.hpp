#pragma once

// slop_encoder: decoding BC1-BC7 blocks on the CPU.
//
// Every function is noexcept, runs on the calling thread only and allocates nothing. The decoded values are those of
// the reference decoder bcdec (BC4 and BC5 its precise path), bit for bit, except BC3's alpha, which is rounded as the
// D3D specification says (the same palette as BC4) where bcdec truncates: that is the palette the encoder judges its
// blocks by, and what GPUs give.

#include <slop/types.hpp>

namespace slop {
    // Which pixel types a format decodes to:
    //   BC1, BC2, BC3, BC4_UNORM, BC5_UNORM, BC7 -> RGBA8_UNORM
    //   BC4_SNORM, BC5_SNORM                      -> RGBA8_SNORM (A = 127)
    //   BC6H_UF16, BC6H_SF16                      -> RGBA16_FLOAT, RGBA32_FLOAT (A = 1)
    // Channels a format does not store come out as a GPU samples them: BC4 (R, 0, 0, 1), BC5 (R, G, 0, 1).
    [[nodiscard]] SLOP_API auto decodes_to(Format format, PixelType type) noexcept -> bool;

    // Decodes compressed_size(format, out.width, out.height) bytes of row-major blocks into out. Only the pixels inside
    // width x height are written; row padding is left alone. Invalid blocks decode as D3D says: a BC7 block whose
    // first byte is 0 to transparent black, a BC6H block of a reserved mode to RGB 0 (A 1).
    //
    // Several threads: decode bands of the image whose first row is a multiple of 4, as for encode():
    //
    //   MutableImageView band = out;  // rows y .. y + rows - 1, y a multiple of 4
    //   band.pixels = static_cast<u8*>(out.pixels) + y * pitch;
    //   band.height = rows;
    //   decode(format, blocks.subspan(y / 4 * compressed_size(format, out.width, 4), compressed_size(format, out.width, rows)), band);
    [[nodiscard]] SLOP_API auto decode(Format format, span<const u8> blocks, const MutableImageView& out) noexcept -> Status;

    // Decodes one block to its 16 pixels, row-major and packed: out16 takes 16 pixels of the type (64 bytes for RGBA8,
    // 128 for RGBA16_FLOAT, 256 for RGBA32_FLOAT). For callers with their own tiling.
    [[nodiscard]] SLOP_API auto decode_block(Format format, const u8* block, PixelType type, void* out16) noexcept -> Status;
}
