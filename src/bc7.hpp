#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes one block as a 16-byte BC7 block. The first implementation uses mode 6 only (one subset, RGBA 7-bit
    // endpoints with a p-bit each, 4-bit indices): the block's bounding box, oriented along the colours' diagonal,
    // with the best of the four p-bit pairs.
    void encode_bc7_block(const BlockRgba8& pixels, const Settings& settings, u8* out16);
}
