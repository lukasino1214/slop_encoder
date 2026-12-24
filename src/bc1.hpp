#pragma once

#include "common.hpp"

namespace slop::detail {
    // Encodes the colour of `count` blocks as 8-byte BC1 colour blocks, block b to out + b * stride.
    //   pixels:          16 pixels per block, row-major, one u32 per pixel with R in the low byte (count * 16 values).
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
    // The work runs on SIMD vectors with one block per lane (src/bc1_kernel.hpp), on the widest instruction set the
    // CPU has. Every instruction set gives the same bytes, and a block's bytes do not depend on the other blocks.
    // Needs color_kernel_available().
    void encode_color_blocks(const u32* pixels, u32 count, const Settings& settings, bool four_color_only, u8* out, std::size_t stride);
    // Whether the CPU can run a kernel of this build: on x86-64 it needs SSE4.2.
    [[nodiscard]] auto color_kernel_available() -> bool;

    namespace bc1 {
        // The options as the kernels see them. Plain arrays: the kernels call no function of a shared type.
        struct KernelParams {
            f32 w[3] = {};      // error weight per channel
            f32 scale[3] = {};  // their square roots
            // The weights are integers 0..16 with a sum of at most 16. The weighted error of a block is then an integer
            // below 2^24 (16 pixels * 16 * 255^2), which the floats of the error hold exactly: the kernels may compute it
            // with integers and get the same bits.
            bool integer_weights = false;
            i32 iw[3] = {};  // the weights as integers, when integer_weights
            Tier tier = Tier::Realtime;
            bool four_color_only = false;
            bool allow_three_color = true;
            u8 alpha_threshold = 0;
        };

        // The instruction sets with a kernel. Default is the only one off x86-64: the compiler's own instruction set.
        // SSE4.2 is the lowest on x86-64: SSE2 lacks the 32-bit multiplies, blends, integer min/max and floor the kernel
        // uses everywhere, and emulates each with several instructions.
        enum class Isa : u8 { Sse42, Avx2, Avx512, Avx512Vnni, Default };

        [[nodiscard]] auto isa_name(Isa isa) -> const char*;
        // Whether this build has a kernel for isa and the CPU (and OS) can run it.
        [[nodiscard]] auto isa_available(Isa isa) -> bool;
        // The kernel encode_color_blocks uses: the widest available one. On an x86-64 CPU without SSE4.2 there is none,
        // and this returns Default, which isa_available() rejects there.
        [[nodiscard]] auto best_isa() -> Isa;
        [[nodiscard]] auto make_params(const Settings& settings, bool four_color_only) -> KernelParams;
        // One kernel, for tests and benchmarks; isa must be available.
        void encode_color_blocks_with(Isa isa, const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);

        // The kernels (src/bc1_kernel_<isa>.cpp), each compiled for its instruction set.
        void encode_color_blocks_sse42(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);
        void encode_color_blocks_avx2(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);
        void encode_color_blocks_avx512(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);
        void encode_color_blocks_avx512vnni(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);
        void encode_color_blocks_default(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride);

#if defined(SLOP_KERNEL_PROFILE)
        // Benchmarks only (CMake option SLOP_KERNEL_PROFILE): time-stamp counter cycles spent in each stage of the
        // kernels, summed over every call since the caller last zeroed profile_cycles. Not thread-safe.
        enum Stage : u32 {
            stage_load,  // the kernel's pixels and masks, in every pass
            stage_realtime,
            stage_fast,
            stage_balanced_front,
            stage_points,  // the first pass's points (later passes build theirs inside their stage)
            stage_cluster4,
            stage_cluster3,
            stage_high4,
            stage_high3,
            stage_production4,
            stage_production3_single,
            stage_production3_rounds,
            stage_hill_climb,
            stage_save_restore,  // State between passes
            stage_store,
            // Work inside the stages above (also counted there).
            stage_in_evaluate,
            stage_in_fit,
            stage_in_build_points,
            stage_in_sort_points,
            stage_in_prefix,
            stage_in_score,
            stage_count,
        };
        extern u64 profile_cycles[stage_count];
        [[nodiscard]] auto stage_name(u32 stage) -> const char*;
#endif
    }
}
