#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes one block of RGB half floats (already made representable, see sanitize_half) as a 16-byte BC6H block.
    // The first implementation uses mode 11 only (one region, 10-bit endpoints without deltas, 4-bit indices): the
    // block's bounding box in the half-float bit domain, oriented along the colours' diagonal.
    void encode_bc6h_block(const BlockHalf& pixels, bool is_signed, const Settings& settings, u8* out16);
}
