#pragma once

// The BC1-BC7 block decoders behind slop::decode (src/decode.cpp), one block at a time on raw bytes. The values are
// bcdec's (bcdec.h, BC4 / BC5 on its precise path) bit for bit, except BC3's alpha, which is rounded like BC4 (the D3D
// rule) where bcdec truncates. tests/decode_tests.cpp checks every format against bcdec.
//
// They run on the baseline instruction set and call no inline function shared with the kernels (only the constant
// tables), so a later SIMD decoder compiled with its own flags can sit beside them (tests/check_kernel_objects.cmake).

#include "common.hpp"

namespace slop::detail::decode {
    // BC1 colours (8 bytes): 16 RGBA words, R in the low byte. four_only: the colour half of BC2 / BC3, which is always
    // read in the 4-colour mode. Otherwise c0 <= c1 is the 3-colour mode, whose index 3 is transparent black.
    void color_block(const u8* block, bool four_only, u32 (&rgba)[16]);

    // BC2 alpha (8 bytes): 4 bits per pixel, times 17.
    void explicit_alpha_block(const u8* block, u8 (&alpha)[16]);

    // A BC4 block (8 bytes), also BC3's alpha and each half of BC5: the D3D palette (weights out of 65536, rounded).
    // Signed: the endpoints are int8, -128 read as -127, and the values -127..127.
    void channel_block(const u8* block, bool is_signed, i32 (&values)[16]);

    // BC6H (16 bytes): 48 halves, pixel-major RGB. A reserved mode gives zeros.
    void bc6h_block(const u8* block, bool is_signed, u16 (&halves)[48]);

    // BC7 (16 bytes): 16 RGBA words, R in the low byte. A block without a mode bit (first byte 0) gives zeros.
    void bc7_block(const u8* block, u32 (&rgba)[16]);
}
