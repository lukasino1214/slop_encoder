#pragma once

#include <bc/format.hpp>

namespace slopbench {
    // bcdec, the third-party reference decoder: slopbench decoded with it until slop::decode (bc/decode.hpp) took over.
    // It stays for `slopbench decode` (speed and agreement) and the selftest's check of slop::decode.
    //
    // Decodes width x height (multiples of 4) of blocks into packed RGBA, filled as slop::decode fills it: LDR formats to
    // RGBA8 (BC4: G = B = 0, A = 255; BC5: B = 0, A = 255), BC6H (UF16) to RGBA32 float with A = 1.
    // precise_bc3_alpha: BC3's alpha from bcdec's precise BC4 path (the D3D rounding slop::decode uses) instead of
    // bcdec_bc3's truncating one, so the two decoders can be compared byte for byte.
    void bcdec_decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height, u8* rgba, bool precise_bc3_alpha);
    void bcdec_decode_bc6h(std::span<const u8> blocks, u32 width, u32 height, f32* rgba);
}
