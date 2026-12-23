#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes the colour of one block as an 8-byte BC1 colour block.
    //   four_color_only: the colour half of BC2 / BC3, which decoders always read in 4-colour mode; alpha is ignored.
    //   otherwise (BC1):  settings.bc1_alpha_threshold > 0 makes pixels with lower alpha transparent (3-colour mode,
    //                     index 3), and settings.bc1_allow_three_color lets opaque blocks use the 3-colour mode.
    // Level 0 uses the bounding box of the block's colours; level 1 and above orient the box along the colours'
    // main diagonal, inset it, and also try the 3-colour mode.
    void encode_color_block(const BlockRgba8& pixels, const Settings& settings, bool four_color_only, u8* out8);
}
