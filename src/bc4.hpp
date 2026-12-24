#pragma once

#include "common.hpp"

namespace slop::detail {
    // The single-channel encoder of BC4, both halves of BC5 and BC3's alpha.
    //
    // It works on unsigned values in [0, max_value]. UNORM channels use their bytes (max_value 255). SNORM channels use
    // v + 127 for v in -127..127 (max_value 254): the D3D interpolation weights of each pair sum to 65536, so the signed
    // palette is exactly the unsigned palette of the shifted endpoints minus 127, and the 6-value mode's fixed -127 and
    // 127 are 0 and 254. Blocks store e - 127 then, and never -128.
    //
    // Every candidate endpoint pair is judged by its exact decoded error (the D3D / bcdec-precise palette, integers
    // only). Each tier runs the stages of the one below it, then its own, and keeps a candidate only when it lowers that
    // error, so no block gets worse from one tier to the next:
    //   Realtime:   the bounding box in the 8-value mode, and the box pulled in by a 24th of the range at both ends;
    //               for blocks with a 0 or max value, also the 6-value mode on the range of the other values (its
    //               palette holds 0 and max exactly).
    //   Fast:       one least-squares pass from the best pair of each mode.
    //   Balanced:   every pair in a region around the range of the values (bc4.cpp's `regions`) in the 8-value mode;
    //               for blocks with a 0 or max value, the same in the 6-value mode, also around the range left when the
    //               smallest or largest other value goes to the fixed 0 / max entry; for the other blocks, only the
    //               6-value pair of the range (it seldom wins on them); then least squares.
    //   High:       larger regions, a 6-value region for every block; least squares, then a hill climb of +-1 steps.
    //   Production: larger regions again; least squares and the hill climb.
    struct ChannelParams {
        u8 max_value = 255;  // 255: UNORM (and BC3 alpha); 254: SNORM, values stored as v + 127
        bool snorm = false;
        Tier tier = Tier::Realtime;
    };

    [[nodiscard]] inline auto make_channel_params(Tier tier, bool snorm) -> ChannelParams {
        return {.max_value = static_cast<u8>(snorm ? 254 : 255), .snorm = snorm, .tier = tier};
    }

    // Channel c of 16 RGBA8 pixels (words with R in the low byte, as load_block_words() reads them) as the encoder's
    // values: the byte (UNORM), or v + 127 with -128 read as -127 (SNORM). A shift per word, so a few vector operations.
    inline void channel_values(const u32* pixel16, u32 channel, bool snorm, u8* out16) {
        const u32 shift = 8 * channel;
        if(snorm) {
            // v + 128 (the byte with its top bit flipped), less 1, with -128 and -127 both at 0.
            for(u32 i = 0; i < 16; ++i) { out16[i] = static_cast<u8>(std::max<u32>(((pixel16[i] >> shift) & 0xFFu) ^ 0x80u, 1) - 1); }
        } else {
            for(u32 i = 0; i < 16; ++i) { out16[i] = static_cast<u8>(pixel16[i] >> shift); }
        }
    }

    // Encodes count blocks of one channel as 8-byte BC4 blocks, block b to out + b * stride. values: 16 per block,
    // row-major, each in [0, params.max_value]. A block's bytes depend only on its own values.
    void encode_channel_blocks(const u8* values, u32 count, const ChannelParams& params, u8* out, std::size_t stride);

    // BC2's explicit alpha: 4 bits per pixel, each rounded to the nearest of the 16 levels.
    void encode_bc2_alpha(const u32* pixel16, u8* out8);
}
