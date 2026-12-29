#pragma once

// The BC6H and BC7 block decoders behind slop::decode (src/decode.cpp), one block at a time on raw bytes; BC1-BC5 are
// palettes inside decode.cpp, written straight into the image. The values are bcdec's (bcdec.h, BC4 / BC5 on its
// precise path) bit for bit, except BC3's alpha, which is rounded like BC4 (the D3D rule) where bcdec truncates. tests/decode_tests.cpp checks every format against bcdec.
//
// They run on the baseline instruction set and call no inline function shared with the kernels (only the constant
// tables), so a later SIMD decoder compiled with its own flags can sit beside them (tests/check_kernel_objects.cmake).

#include "common.hpp"

namespace slop::detail::decode {
    // BC6H (16 bytes): 48 halves, pixel-major RGB. A reserved mode gives zeros.
    void bc6h_block(const u8* block, bool is_signed, u16 (&halves)[48]);

    // BC7 (16 bytes): 16 RGBA words, R in the low byte. A block without a mode bit (first byte 0) gives zeros.
    void bc7_block(const u8* block, u32 (&rgba)[16]);
}
