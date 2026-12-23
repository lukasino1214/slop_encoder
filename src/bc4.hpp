#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes one channel of a block as an 8-byte BC4 block (also BC5's two halves and BC3's alpha).
    // values are 0..255 (unorm) or -127..127 (snorm). Level 0 uses min/max endpoints in the 8-value mode; level 1
    // and above also try the 6-value mode, whose palette has the exact extremes (0 and 255, or -127 and 127).
    void encode_bc4_block(const BlockChannel& values, bool is_signed, int level, u8* out8);

    // BC2's explicit alpha: 4 bits per pixel, each rounded to the nearest of the 16 levels.
    void encode_bc2_alpha(const BlockRgba8& pixels, u8* out8);
}
