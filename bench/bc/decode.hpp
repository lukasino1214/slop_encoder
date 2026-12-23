#pragma once

#include <bc/format.hpp>
#include <image/image.hpp>

namespace slopbench {
    // Decodes width x height (multiples of 4) worth of blocks with bcdec, the neutral reference decoder.
    // LDR formats decode to RGBA8: channels a format does not store are filled like a GPU samples them
    // (BC4: G = B = 0, A = 255; BC5: B = 0, A = 255; BC1: A = 255).
    auto decode_ldr(BcFormat format, std::span<const u8> blocks, u32 width, u32 height) -> ImageRgba8;
    // BC6H (unsigned) to linear float RGBA, A = 1.
    auto decode_bc6h(std::span<const u8> blocks, u32 width, u32 height) -> ImageRgbaF32;
}
