#pragma once

#include "common.hpp"
#include "kernel_isa.hpp"

namespace slop::detail {
    // The single-channel encoder of BC4, both halves of BC5 and BC3's alpha.
    //
    // It works on unsigned values in [0, max_value]. UNORM channels use their bytes (max_value 255). SNORM channels use
    // v + 127 for v in -127..127 (max_value 254): the D3D interpolation weights of each pair sum to 65536, so the signed
    // palette is exactly the unsigned palette of the shifted endpoints minus 127, and the 6-value mode's fixed -127 and
    // 127 are 0 and 254. Blocks store e - 127 then, and never -128.
    //
    // Every candidate endpoint pair is judged by its exact decoded error (the D3D / bcdec-precise palette, integers
    // only). Each tier runs the stages of the one below it, then its own, and keeps a candidate only when it lowers that
    // error, so no block gets worse from one tier to the next:
    //   Realtime:   the bounding box in the 8-value mode, and the box pulled in by a 24th of the range at both ends;
    //               for blocks with a 0 or max value, also the 6-value mode on the range of the other values (its
    //               palette holds 0 and max exactly).
    //   Fast:       one least-squares pass from the best pair of each mode.
    //   Balanced:   every pair in a region around the range of the values (bc4_tuning.hpp's `regions`) in the
    //               8-value mode; for blocks with a 0 or max value, the same in the 6-value mode, also around the range
    //               left when the smallest or largest other value goes to the fixed 0 / max entry; for the other
    //               blocks, only the 6-value pair of the range (it seldom wins on them); then least squares.
    //   High:       larger regions, a 6-value region for every block; least squares, then a hill climb of +-1 steps.
    //   Production: larger regions again; least squares and the hill climb.
    // The work runs on SIMD vectors (src/bc4_kernel.hpp): Realtime, Fast, Balanced's least squares and the final indices
    // with one block per lane; the region search one block at a time, with the base endpoints of a row of pairs in the
    // lanes, and High's and Production's least squares and hill climb one block at a time too, with a candidate per lane.
    struct ChannelParams {
        u8 max_value = 255;  // 255: UNORM (and BC3 alpha); 254: SNORM, values stored as v + 127
        bool snorm = false;
        Quality tier = Quality::Realtime;
    };

    [[nodiscard]] inline auto make_channel_params(Quality tier, bool snorm) -> ChannelParams {
        return {.max_value = static_cast<u8>(snorm ? 254 : 255), .snorm = snorm, .tier = tier};
    }

    // The span tables of the kernels' region search, one row per mode and span d = |e0 - e1|. The D3D weights of each
    // interpolant sum to 65536, so a palette is its base endpoint (e1 in the 8-value mode, e0 in the 6-value mode) plus
    // offsets that depend on d alone; entry j of a row is the squared distance from u = 255 - j (a pixel value minus
    // the base, -255..255) to the nearest offset, capped at 255 squared. Lane l of a chunk of bases from c reads pixel
    // value x at entry 255 - x + c + l, so a row has 511 entries and span_padding more (all ones) for the lanes of a
    // chunk past the row's last base. A second, narrow copy holds min(entry, 255) in bytes (padding 0xFF), for the rows
    // whose best error so far is at most 255: below that the two give the same sums. Filled on first use (about 830 KB,
    // never freed); thread-safe.
    inline constexpr u32 span_padding = 33;
    inline constexpr u32 span_row = 511 + span_padding;
    [[nodiscard]] constexpr auto span_row_of(bool eight, u32 d) -> u32 { return ((eight ? 256u : 0u) + d) * span_row; }
    struct SpanTablePointers {
        const u16* wide = nullptr;
        const u8* narrow = nullptr;
    };
    [[nodiscard]] auto span_tables() -> SpanTablePointers;

    // Encodes channel `channel` (0 = R ... 3 = A) of count blocks as 8-byte BC4 blocks, block b to out + b * stride.
    // pixels: 16 per block, row-major, one u32 per pixel with R in the low byte (count * 16 words), as
    // load_block_words() reads them. The kernel reads the encoder's values from them (UNORM: the byte; SNORM: v + 127,
    // with -128 read as -127). It runs on SIMD vectors (src/bc4_kernel.hpp), on the widest instruction set the CPU has
    // (best_isa()). Every instruction set gives the same bytes, and a block's bytes depend only on its own pixels.
    // Needs kernels_available().
    void encode_channel_blocks(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride);

    // BC5: channels 0 (R) and 1 (G) of count blocks in one pass, R's 8 bytes to out + b * stride and G's to the 8 after
    // them. The same bytes as encode_channel_blocks on channel 0 at out and on channel 1 at out + 8.
    void encode_channel_pair_blocks(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride);

    // BC2's explicit alpha (encode_bc2_alpha) of count blocks, block b to out + b * stride, on SIMD vectors.
    void encode_bc2_alpha_blocks(const u32* pixels, u32 count, u8* out, std::size_t stride);

    namespace bc4 {
        // One kernel, for tests and benchmarks; isa must be available.
        void encode_channel_blocks_with(Isa isa, const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride);
        void encode_channel_pair_blocks_with(Isa isa, const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride);
        void encode_bc2_alpha_blocks_with(Isa isa, const u32* pixels, u32 count, u8* out, std::size_t stride);

        // The kernels (src/bc4_kernel_<isa>.cpp), each compiled for its instruction set.
#define SLOP_BC4_KERNEL(isa)                                                                                                                  \
    void encode_channel_blocks_##isa(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride); \
    void encode_channel_pair_blocks_##isa(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride);         \
    void encode_bc2_alpha_blocks_##isa(const u32* pixels, u32 count, u8* out, std::size_t stride);
        SLOP_BC4_KERNEL(sse42)
        SLOP_BC4_KERNEL(avx2)
        SLOP_BC4_KERNEL(avxvnni)
        SLOP_BC4_KERNEL(avx512)
        SLOP_BC4_KERNEL(avx512vnni)
        SLOP_BC4_KERNEL(default)
#undef SLOP_BC4_KERNEL

        // The kernels work in chunks of up to `chunk` blocks. A chunk's blocks between their passes: the best pair over
        // both modes, of the 8-value mode (e0 > e1) and of the 6-value mode (e0 <= e1), each with its error. Plain
        // arrays: the kernels call no function of a shared type.
        inline constexpr u32 chunk = 256;
        struct ChunkState {
            i32 e0[3][chunk];
            i32 e1[3][chunk];
            i32 error[3][chunk];
        };
        // The AVX2 kernel's per-block search (Balanced and up; src/bc4_kernel.hpp, Search::run) over a chunk of n
        // blocks (block b is pixels[16 b ..]), for the blocks whose error is not 0 yet. pass 0: Balanced's regions;
        // otherwise every stage up to the tier's. The AVX-512 kernels run it for their own: its rows of base endpoints
        // and its candidate sets are short, and a 512-bit vector only half used costs as much as a full one.
        void search_chunk_avx2(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const SpanTablePointers& spans, ChunkState& state, u32 pass);

#if defined(SLOP_KERNEL_PROFILE)
        // Benchmarks only (CMake option SLOP_KERNEL_PROFILE): time-stamp counter cycles spent in each stage of the
        // kernels, summed over every call since the caller last zeroed profile_cycles. Not thread-safe.
        enum Stage : u32 {
            stage_load,  // the pixels, in every block-parallel pass
            stage_realtime,
            stage_fast,
            stage_regions,     // the search's regions, per block
            stage_refine,      // the search's least squares, block-parallel
            stage_hill_climb,  // the search's hill climb, per block
            stage_store,
            // Work inside the stages above (also counted there).
            stage_in_scan,
            stage_count,
        };
        extern u64 profile_cycles[stage_count];
        [[nodiscard]] auto stage_name(u32 stage) -> const char*;
#endif
    }

    // BC2's explicit alpha: 4 bits per pixel, each rounded to the nearest of the 16 levels. Scalar, one block: the
    // reference for encode_bc2_alpha_blocks.
    void encode_bc2_alpha(const u32* pixel16, u8* out8);
}
