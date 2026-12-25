#pragma once

#include "common.hpp"

namespace slop::detail {
    // The BC7 encoder, all 8 modes.
    //
    // Every candidate is judged by its exact decoded error: the decoder's own endpoint expansion and interpolation
    // (bcdec / D3D), each pixel on its nearest palette entry, the squared differences weighted per channel (RGBA). Each
    // tier runs the stages of the one below it, then its own, and keeps a candidate only when it lowers that error, so
    // no block gets worse from one tier to the next. Modes outside the mode mask are never tried.
    // A channel weight of 0 takes that channel out of the error (for a texture whose alpha is unused, alpha 0: the
    // alpha of opaque blocks may then decode to 254, as the p-bits serve the colour).
    //
    // Partitions are ranked by an estimate per partition: the scatter left off each subset's principal axis plus the
    // error of snapping each pixel to the mode's index levels over its subset's range. A partition whose estimate is
    // over the best error so far is not fitted. A subset of one colour is packed exactly where the format allows.
    //   Realtime:   a solid block exactly (mode 5); mode 6 on the block's principal axis; for opaque blocks mode 4 with
    //               the channel straying furthest from that axis rotated out and mode 1 on its best of 16 partitions,
    //               each only when the error so far is high enough; for blocks with alpha mode 5 and mode 7; least
    //               squares on the best.
    //   Fast:       when the error so far is not already small: opaque blocks get modes 1 and 3 on their best of 32
    //               partitions, mode 0 when the error is high, mode 5 with the stray channel rotated; blocks with alpha
    //               modes 6, 7 and 4. Least squares with every p-bit choice on the best.
    //   Balanced:   the two best partitions of modes 1 and 3 (blocks with alpha: mode 7 and every rotation of modes 4
    //               and 5), mode 6 with every p-bit choice, least squares on the two best modes, and a hill climb of the
    //               best candidate's endpoint fields (one step of one end of a channel, or a p-bit flip).
    //   High:       more partitions of every partitioned mode, every rotation and index selection, and the hill climb
    //               on the three best candidates of different modes.
    //   Production: still more partitions, each with every p-bit choice, least squares on more modes, and the hill
    //               climb with paired moves on the four best.
    struct Bc7Params {
        Tier tier = Tier::Realtime;
        std::array<f32, 4> weights = {1, 1, 1, 1};  // RGBA, finite and >= 0
        u8 mode_mask = 0xFF;                        // bit m: mode m may be used; 0 means every mode
    };

    // Encodes count blocks as 16-byte BC7 blocks, block b to out + 16 * b. pixels: 16 words per block, row-major, R in
    // the low byte and A in the high one. A block's bytes depend only on its own pixels.
    void encode_bc7_blocks(const u32* pixels, u32 count, const Bc7Params& params, u8* out);

    // The pieces the format tests (tests/bc7_tests.cpp) check against bcdec.
    namespace bc7 {
        // One block's contents: mode, partition (modes 0-3 and 7), rotation and index selection (modes 4 and 5), the
        // endpoint fields at the mode's precision without p-bits (endpoints 2s and 2s + 1 of subset s, each the colour
        // fields R G B and the alpha field, in the order they are written), the p-bits per endpoint (mode 1: both of a
        // subset the same), and the indices: index for the colour (and alpha in modes 6 and 7), index2 for the
        // separate index set of modes 4 and 5 (the one interpolating the alpha field, whichever its width).
        struct Contents {
            u8 mode = 0;
            u8 partition = 0;
            u8 rotation = 0;
            u8 isel = 0;
            std::array<std::array<u8, 4>, 6> q = {};
            std::array<u8, 6> p = {};
            std::array<u8, 16> index = {};
            std::array<u8, 16> index2 = {};
        };

        // Writes one block. Anchor indices must have their top bit clear.
        void write_block(const Contents& c, u8* out16);
        // The 64 bytes (RGBA per pixel) a decoder gives for those contents, by the encoder's own model.
        [[nodiscard]] auto decode(const Contents& c) -> std::array<u8, 64>;
        // Encodes one block like encode_bc7_blocks() and returns the error the encoder judged its bytes by.
        [[nodiscard]] auto encode_block(const u32* pixels16, const Bc7Params& params, u8* out16) -> f32;
    }
}
