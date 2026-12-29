#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>

#include <slop/slop.hpp>

namespace slopbench {
    // The library's format for a harness format (BC4 / BC5 UNORM, BC6H UF16).
    auto slop_format_of(BcFormat format) -> slop::Format;

    // Decodes width x height (multiples of 4) worth of blocks with slop::decode, the library's decoder. Its values are
    // bcdec's bit for bit (bc/bcdec_reference.hpp; `slopbench decode` and the selftest check it), except BC3's alpha,
    // which it rounds as D3D does (and the encoder judges by) where bcdec truncates: at most one level apart.
    // LDR formats decode to RGBA8: channels a format does not store are filled like a GPU samples them
    // (BC4: G = B = 0, A = 255; BC5: B = 0, A = 255; BC1: A = 255).
    auto decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height) -> ImageRgba8;
    // BC6H (unsigned) to linear float RGBA, A = 1.
    auto decode_bc6h(std::span<const u8> blocks, u32 width, u32 height) -> ImageRgbaF32;
}
