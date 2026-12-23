#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes the colour of one block as an 8-byte BC1 colour block.
    //   four_color_only: the colour half of BC2 / BC3, which decoders always read in 4-colour mode; alpha is ignored.
    //   otherwise (BC1):  settings.bc1_alpha_threshold > 0 makes pixels with lower alpha transparent (3-colour mode,
    //                     index 3), and settings.bc1_allow_three_color lets opaque blocks use the 3-colour mode.
    // Each tier runs the stages of the one below it, then its own, and keeps a candidate only when it lowers the exact
    // (decoded) error, so no block gets worse from one tier to the next:
    //   Realtime:   solid blocks from exact single-colour tables. Otherwise indices from the projection on the
    //               principal axis, then two least-squares passes (the axis extremes when those fail).
    //   Fast:       least squares with an exact search of each channel's quantized endpoints (±1 step), iterated.
    //   Balanced:   the 3-colour mode for opaque blocks; the block mean from the single-colour tables for near-flat
    //               blocks; a cluster fit over splits within one point of the best solution's clusters, scored with
    //               quantized endpoints, then refined.
    //   High:       the cluster fit over every ordered split of the block's colours along the best endpoints, refined.
    //   Production: iterated cluster fit (the best 4 splits refined, re-sorted along the new axis, 2 rounds), the
    //               3-colour mode once more, then a hill climb of ±1 steps on each endpoint field.
    //   Balanced and High skip the cluster fit when the error is already small.
    void encode_color_block(const BlockRgba8& pixels, const Settings& settings, bool four_color_only, u8* out8);
}
