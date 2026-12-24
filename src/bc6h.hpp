#pragma once

#include "common.hpp"

namespace slop::detail {
    // The BC6H encoder (UF16 and SF16), all 14 modes.
    //
    // It works on each channel's half-float bits as an integer: the bits themselves for UF16, the sign-magnitude value
    // as a signed integer for SF16. That is the domain the decoder interpolates in (after its x31/64 or x31/32 scale),
    // roughly logarithmic, so an image scaled by a power of two encodes the same. Every candidate is judged by its
    // exact decoded error there: the decoder's own unquantize, interpolation and scale (bcdec / D3D), each pixel on its
    // nearest palette entry, the squared differences weighted per channel. Each tier runs the stages of the one below
    // it, then its own, and keeps a candidate only when it lowers that error, so no block gets worse from one tier to
    // the next:
    //   Realtime:   a flat block exactly (mode 14); otherwise one region: the principal axis's extremes in the most
    //               precise one-region mode whose deltas reach them, then one least-squares pass.
    //   Fast:       two regions, unless one region is already near exact: the 32 shapes ranked by how well two lines
    //               fit them, the best one in the most precise mode whose deltas reach its ends, then least squares.
    //   Balanced:   every one-region mode, also on the axis widened at one end; the best 4 shapes, each in the most
    //               precise mode that reaches its ends; the best of them also on lines widened by an index step at
    //               either or both ends (cvtt's tweaks), each refined by least squares; then least squares again.
    //   High:       a hill climb on the best one-region candidate and the best shape: each field moved by one step
    //               while that lowers the error.
    //   Production: 12 shapes (6 in all ten two-region modes), one- and two-step widened lines for one region and
    //               the 3 best shapes, least squares on the 4 best, then the hill climb with paired moves on the best
    //               one-region candidate and the 2 best shapes.
    struct Bc6hParams {
        bool is_signed = false;
        Tier tier = Tier::Realtime;
        std::array<f32, 3> weights = {1, 1, 1};  // per channel, finite and >= 0
    };

    // Encodes count blocks as 16-byte BC6H blocks, block b to out + 16 * b. halves: 48 per block, pixel-major RGB,
    // already made representable (sanitize_half). A block's bytes depend only on its own values.
    void encode_bc6h_blocks(const u16* halves, u32 count, const Bc6hParams& params, u8* out);

    // The pieces the format tests (tests/bc6h_tests.cpp) check against bcdec.
    namespace bc6h {
        // Endpoint fields, absolute, at the mode's precision: endpoints w and x (region 0), y and z (region 1), each
        // r, g, b. Two's complement for SF16.
        using Fields = std::array<std::array<i32, 3>, 4>;

        // Writes one block of mode index `mode` (mode number - 1). The fields must lie in field_limits() and, in a
        // transformed mode, within the deltas' reach of w; anchor indices must have their top bit clear.
        void write_block(u32 mode, u32 shape, const Fields& fields, const std::array<u8, 16>& index, u8* out16);
        // The 48 halves (pixel-major RGB) a decoder gives for those fields and indices, by the encoder's own model.
        [[nodiscard]] auto decode(u32 mode, u32 shape, const Fields& fields, const std::array<u8, 16>& index, bool is_signed) -> std::array<u16, 48>;
        // The smallest and largest field an endpoint of that precision takes.
        [[nodiscard]] auto field_limits(u32 bits, bool is_signed) -> std::array<i32, 2>;
        // Encodes one block like encode_bc6h_blocks() and returns the error the encoder judged its bytes by.
        [[nodiscard]] auto encode_block(const u16* halves48, const Bc6hParams& params, u8* out16) -> f32;
    }
}
