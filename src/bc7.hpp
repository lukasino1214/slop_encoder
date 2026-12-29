#pragma once

#include "common.hpp"
#include "kernel_isa.hpp"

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
    // The work runs on SIMD vectors (src/bc7_kernel.hpp) where the CPU has kernels (kernels_available()): every stage,
    // the hill climbs included, with one block per vector lane. Without them (an x86-64 CPU without SSE4.2), the same
    // encoder runs a block at a time (src/bc7.cpp). Both give the same bytes.
    struct Bc7Params {
        Quality tier = Quality::Realtime;
        std::array<f32, 4> weights = {1, 1, 1, 1};  // RGBA; the encoder uses usable_weight() of each
        u8 mode_mask = 0xFF;                        // bit m: mode m may be used; 0 means every mode
    };

    namespace bc7 {
        // The largest weight the encoder uses: with it every error of a block stays finite (at most 2^96 * 255^2 * 64).
        // Version 0.6.0 took the weights as given. With a weight above about 1e31 (or infinite, or NaN), a block could
        // have no candidate with a finite error; it then got uninitialised bytes, or the encoder crashed.
        inline constexpr f32 max_weight = 0x1p96f;
        // The weight the encoder uses for w: w itself from 0 to max_weight, max_weight above, and 0 for NaN and below 0.
        [[nodiscard]] constexpr auto usable_weight(f32 w) -> f32 { return w >= 0.0f ? (w <= max_weight ? w : max_weight) : 0.0f; }
    }

    // Encodes count blocks as 16-byte BC7 blocks, block b to out + 16 * b. pixels: 16 words per block, row-major, R in
    // the low byte and A in the high one. Runs the kernel of the widest instruction set the CPU has (best_isa()), or the
    // scalar encoder without kernels. A block's bytes depend only on its own pixels, and not on the instruction set.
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
        // Encodes one block like encode_bc7_blocks() and returns the error the encoder judged its bytes by (the scalar
        // encoder).
        [[nodiscard]] auto encode_block(const u32* pixels16, const Bc7Params& params, u8* out16) -> f32;

        // The scalar encoder (src/bc7.cpp), a block at a time; and one kernel, for tests and benchmarks (isa must be
        // available). Both give the bytes of encode_bc7_blocks().
        void encode_blocks_scalar(const u32* pixels, u32 count, const Bc7Params& params, u8* out);
        void encode_blocks_with(Isa isa, const u32* pixels, u32 count, const Bc7Params& params, u8* out);

        // What the kernels read: plain values, as the kernels call no function of a shared type. root_w are the square
        // roots of the weights (for the principal axes), taken here; mask is the mode mask with 0 made 0xFF.
        struct KernelParams {
            Quality tier = Quality::Realtime;
            u32 mask = 0xFF;
            f32 w[4] = {1, 1, 1, 1};
            f32 root_w[4] = {1, 1, 1, 1};
            bool weighted = false;      // some weight is not 1
            bool weighted_rgb = false;  // some colour weight is not 1
            // The weights are integers 0..16 with a sum of at most 16. Every error the encoder judges is then an integer
            // below 2^24 (16 pixels * 16 * 255^2), which the floats hold exactly in any order: the kernels may compute it
            // with integers and get the same bits.
            bool integer_weights = false;
            i32 iw[4] = {};
        };
        [[nodiscard]] auto kernel_params(const Bc7Params& params) -> KernelParams;

        // The kernels (src/bc7_kernel_<isa>.cpp), each compiled for its instruction set. Calls of up to `chunk` blocks,
        // whose state a kernel keeps on the stack (about 1.5 KB a block, so about 190 KB; with the rest, a call takes up
        // to about 295 KB with AVX-512, 250 KB with AVX2, 225 KB with SSE4.2; scalar: 104 KB). Fewer blocks would fill
        // fewer lanes: a step runs on the blocks that take it, W at a time (64 blocks: Production 9-18% slower). A kernel keeps the lowest kernel_ranks ranks of each partition
        // ranking: the tuning fits no more partitions per mode than that (bc7_kernel.hpp checks).
        inline constexpr u32 chunk = 128;
        inline constexpr u32 kernel_ranks = 8;
        void encode_bc7_blocks_sse42(const u32* pixels, u32 count, const KernelParams& params, u8* out);
        void encode_bc7_blocks_avx2(const u32* pixels, u32 count, const KernelParams& params, u8* out);
        void encode_bc7_blocks_avxvnni(const u32* pixels, u32 count, const KernelParams& params, u8* out);
        void encode_bc7_blocks_avx512(const u32* pixels, u32 count, const KernelParams& params, u8* out);
        void encode_bc7_blocks_avx512vnni(const u32* pixels, u32 count, const KernelParams& params, u8* out);
        void encode_bc7_blocks_default(const u32* pixels, u32 count, const KernelParams& params, u8* out);

#if defined(SLOP_KERNEL_PROFILE)
        // Benchmarks only (CMake option SLOP_KERNEL_PROFILE): time-stamp counter cycles spent in each stage of the
        // kernels, summed over every call since the caller last zeroed profile_cycles. Not thread-safe.
        enum Stage : u32 {
            stage_load,
            stage_realtime,
            stage_fast,
            stage_balanced,    // with its hill climbs
            stage_high,        // likewise
            stage_production,  // likewise
            stage_climb,       // the hill climbs of Balanced and up (also counted in their stages)
            stage_store,
            // Work inside the stages above (also counted there).
            stage_in_evaluate,  // the candidates' errors, block-parallel
            stage_in_estimate,  // the partition estimates and rankings
            stage_in_lines,     // principal axes, partition lines and least squares
            stage_in_quantize,  // the endpoint fields
            stage_count,
        };
        extern u64 profile_cycles[stage_count];
        [[nodiscard]] auto stage_name(u32 stage) -> const char*;
#endif
    }
}
