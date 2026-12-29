#pragma once

#include "common.hpp"
#include "kernel_isa.hpp"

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
    // The work runs on SIMD vectors (src/bc6h_kernel.hpp) where the CPU has kernels (kernels_available()): the fitting,
    // the quantization and the candidates' errors with one block per lane, the hill climbs one block at a time with its
    // 16 pixels in the lanes. Without them (an x86-64 CPU without SSE4.2), the same encoder runs a block at a time
    // (src/bc6h.cpp). Both give the same bytes.
    struct Bc6hParams {
        bool is_signed = false;
        Quality tier = Quality::Realtime;
        std::array<f32, 3> weights = {1, 1, 1};  // per channel, finite and >= 0
    };

    // Encodes count blocks as 16-byte BC6H blocks, block b to out + 16 * b. halves: 48 per block, pixel-major RGB,
    // already made representable (sanitize_half). Runs the kernel of the widest instruction set the CPU has (best_isa()),
    // or the scalar encoder without kernels. A block's bytes depend only on its own values, and not on the instruction
    // set.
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
        // Encodes one block like encode_bc6h_blocks() and returns the error the encoder judged its bytes by (the
        // scalar encoder).
        [[nodiscard]] auto encode_block(const u16* halves48, const Bc6hParams& params, u8* out16) -> f32;

        // The scalar encoder (src/bc6h.cpp), a block at a time; and one kernel, for tests and benchmarks (isa must be
        // available). Both give the bytes of encode_bc6h_blocks().
        void encode_blocks_scalar(const u16* halves, u32 count, const Bc6hParams& params, u8* out);
        void encode_blocks_with(Isa isa, const u16* halves, u32 count, const Bc6hParams& params, u8* out);

        // What the kernels read: plain values, as the kernels call no function of a shared type. root_w are the square
        // roots of the weights (for the principal axes), taken here; weighted: some weight is not 1.
        struct KernelParams {
            bool is_signed = false;
            Quality tier = Quality::Realtime;
            bool weighted = false;
            f32 w[3] = {1, 1, 1};
            f32 root_w[3] = {1, 1, 1};
        };
        [[nodiscard]] auto kernel_params(const Bc6hParams& params) -> KernelParams;

        // write_block() for the kernels, which store their blocks through it (it stays compiled for the baseline).
        void write_raw(u32 mode, u32 shape, const i32 (&fields)[4][3], const u8 (&index)[16], u8* out16);

        // The kernels (src/bc6h_kernel_<isa>.cpp), each compiled for its instruction set. Calls of up to `chunk` blocks
        // keep their state on the stack: 17 KB for the chunk, and the lanes' state, which grows with the vector width
        // (38 KB for AVX-512). A call peaks at about 106 KB of stack with AVX-512, 63 KB with AVX2, 42 KB with SSE4.2
        // (scalar: 10 KB).
        inline constexpr u32 chunk = 256;
        void encode_bc6h_blocks_sse42(const u16* halves, u32 count, const KernelParams& params, u8* out);
        void encode_bc6h_blocks_avx2(const u16* halves, u32 count, const KernelParams& params, u8* out);
        void encode_bc6h_blocks_avx512(const u16* halves, u32 count, const KernelParams& params, u8* out);
        void encode_bc6h_blocks_avx512vnni(const u16* halves, u32 count, const KernelParams& params, u8* out);
        void encode_bc6h_blocks_avxvnni(const u16* halves, u32 count, const KernelParams& params, u8* out);
        void encode_bc6h_blocks_default(const u16* halves, u32 count, const KernelParams& params, u8* out);

#if defined(SLOP_KERNEL_PROFILE)
        // Benchmarks only (CMake option SLOP_KERNEL_PROFILE): time-stamp counter cycles spent in each stage of the
        // kernels, summed over every call since the caller last zeroed profile_cycles. Not thread-safe.
        enum Stage : u32 {
            stage_load,
            stage_realtime,
            stage_fast,
            stage_balanced,
            stage_high,        // without its hill climbs
            stage_production,  // likewise
            stage_climb,       // the hill climbs of High and Production, a block at a time
            stage_store,
            // Work inside the stages above (also counted there).
            stage_in_evaluate,  // the candidates' errors, block-parallel
            stage_in_rank,      // the shape ranking
            stage_in_lines,     // principal axes and least squares
            stage_in_quantize,  // the fields and the modes that reach them
            stage_count,
        };
        extern u64 profile_cycles[stage_count];
        [[nodiscard]] auto stage_name(u32 stage) -> const char*;
#endif
    }
}
