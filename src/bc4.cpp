#include "bc4.hpp"

// Runs the channel kernel (src/bc4_kernel.hpp) of the widest instruction set the CPU and the OS support (best_isa(),
// src/kernel_isa.cpp). The kernels give the same bytes, so the choice changes only the speed. Also the span tables of
// the kernels' region search (filled here, at the build's baseline instruction set) and BC2's explicit alpha.

#include <algorithm>
#include <array>
#include <cstdlib>

namespace slop::detail {
    namespace {
        // D3D interpolation weights (out of 65536) of the 8-value and 6-value modes, as bcdec's precise path uses.
        constexpr std::array<u32, 6> w6 = {9363, 18724, 28086, 37450, 46812, 56173};
        constexpr std::array<u32, 4> w4 = {13107, 26215, 39321, 52429};

        // The palette of span d minus its base endpoint (e1 in the 8-value mode, e0 in the 6-value mode), without the
        // 6-value mode's fixed entries; that mode repeats offset 0 in the last two places.
        [[nodiscard]] auto offsets(bool eight, u32 d) -> std::array<i32, 8> {
            std::array<i32, 8> o = {};
            o[1] = static_cast<i32>(d);
            if(eight) {
                for(u32 k = 0; k < 6; ++k) { o[k + 2] = static_cast<i32>((w6[5 - k] * d + 32768) >> 16); }
            } else {
                for(u32 k = 0; k < 4; ++k) { o[k + 2] = static_cast<i32>((w4[k] * d + 32768) >> 16); }
            }
            return o;
        }

        // The span tables: row (mode, d) entry j is T(255 - j), T(u) = min(min_k |u - o_k|, 255)^2 over the offsets o_k of
        // span d (offsets()), for u in -255..255; the padding after it is all ones. The narrow table holds min(T, 255).
        struct SpanTables {
            u16 wide[2 * 256 * span_row];
            u8 narrow[2 * 256 * span_row];
            SpanTables() {
                for(u32 mode = 0; mode < 2; ++mode) {
                    for(u32 d = 0; d < 256; ++d) {
                        const std::array<i32, 8> o = offsets(mode == 1, d);
                        const u32 row = span_row_of(mode == 1, d);
                        for(u32 j = 0; j < span_row; ++j) {
                            if(j > 510) {
                                wide[row + j] = 0xFFFF;
                                narrow[row + j] = 0xFF;
                                continue;
                            }
                            const i32 u = 255 - static_cast<i32>(j);
                            i32 m = 255;
                            for(u32 k = 0; k < 8; ++k) { m = std::min(m, std::abs(u - o[k])); }
                            wide[row + j] = static_cast<u16>(m * m);
                            narrow[row + j] = static_cast<u8>(std::min(m * m, 255));
                        }
                    }
                }
            }
        };
    }

    auto span_tables() -> SpanTablePointers {
        static const SpanTables tables;
        return {.wide = tables.wide, .narrow = tables.narrow};
    }

    namespace bc4 {
#if defined(SLOP_KERNEL_PROFILE)
        u64 profile_cycles[stage_count] = {};

        auto stage_name(u32 stage) -> const char* {
            constexpr const char* names[stage_count] = {"load", "realtime", "fast", "search: regions", "search: least squares", "search: hill climb", "store", "(in) scan"};
            return stage < stage_count ? names[stage] : "";
        }
#endif

// Calls entry point `name` of the kernel for isa with the arguments that follow.
#if SLOP_KERNEL_SSE42
    #define SLOP_BC4_SSE42(name, ...) \
        if(isa == Isa::Sse42) { name##_sse42(__VA_ARGS__); }
#else
    #define SLOP_BC4_SSE42(name, ...)
#endif
#if SLOP_KERNEL_AVX2
    #define SLOP_BC4_AVX2(name, ...) \
        if(isa == Isa::Avx2 || (isa == Isa::AvxVnni && SLOP_KERNEL_AVXVNNI == 0)) { name##_avx2(__VA_ARGS__); }
#else
    #define SLOP_BC4_AVX2(name, ...)
#endif
#if SLOP_KERNEL_AVXVNNI
    #define SLOP_BC4_AVXVNNI(name, ...) \
        if(isa == Isa::AvxVnni) { name##_avxvnni(__VA_ARGS__); }
#else
    #define SLOP_BC4_AVXVNNI(name, ...)
#endif
#if SLOP_KERNEL_AVX512
    #define SLOP_BC4_AVX512(name, ...) \
        if(isa == Isa::Avx512) { name##_avx512(__VA_ARGS__); }
#else
    #define SLOP_BC4_AVX512(name, ...)
#endif
#if SLOP_KERNEL_AVX512VNNI
    #define SLOP_BC4_AVX512VNNI(name, ...) \
        if(isa == Isa::Avx512Vnni) { name##_avx512vnni(__VA_ARGS__); }
#else
    #define SLOP_BC4_AVX512VNNI(name, ...)
#endif
#if SLOP_KERNEL_DEFAULT
    #define SLOP_BC4_DEFAULT(name, ...) \
        if(isa == Isa::Default) { name##_default(__VA_ARGS__); }
#else
    #define SLOP_BC4_DEFAULT(name, ...)
#endif
#define SLOP_BC4_DISPATCH(name, ...)       \
    SLOP_BC4_SSE42(name, __VA_ARGS__)      \
    SLOP_BC4_AVX2(name, __VA_ARGS__)       \
    SLOP_BC4_AVXVNNI(name, __VA_ARGS__)    \
    SLOP_BC4_AVX512(name, __VA_ARGS__)     \
    SLOP_BC4_AVX512VNNI(name, __VA_ARGS__) \
    SLOP_BC4_DEFAULT(name, __VA_ARGS__)

        void encode_channel_blocks_with(Isa isa, const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
            SLOP_BC4_DISPATCH(encode_channel_blocks, pixels, count, channel, params, out, stride)
        }

        void encode_channel_pair_blocks_with(Isa isa, const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
            SLOP_BC4_DISPATCH(encode_channel_pair_blocks, pixels, count, params, out, stride)
        }

        void encode_bc2_alpha_blocks_with(Isa isa, const u32* pixels, u32 count, u8* out, std::size_t stride) {
            SLOP_BC4_DISPATCH(encode_bc2_alpha_blocks, pixels, count, out, stride)
        }

#undef SLOP_BC4_DISPATCH
#undef SLOP_BC4_SSE42
#undef SLOP_BC4_AVX2
#undef SLOP_BC4_AVXVNNI
#undef SLOP_BC4_AVX512
#undef SLOP_BC4_AVX512VNNI
#undef SLOP_BC4_DEFAULT
    }

    void encode_channel_blocks(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        bc4::encode_channel_blocks_with(best_isa(), pixels, count, channel, params, out, stride);
    }

    void encode_channel_pair_blocks(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        bc4::encode_channel_pair_blocks_with(best_isa(), pixels, count, params, out, stride);
    }

    void encode_bc2_alpha_blocks(const u32* pixels, u32 count, u8* out, std::size_t stride) {
        bc4::encode_bc2_alpha_blocks_with(best_isa(), pixels, count, out, stride);
    }

    void encode_bc2_alpha(const u32* pixel16, u8* out8) {
        u64 bits = 0;
        for(u32 i = 0; i < 16; ++i) {
            const u32 a4 = ((pixel16[i] >> 24) + 8) / 17;  // nearest multiple of 17
            bits |= static_cast<u64>(a4) << (4 * i);
        }
        store_u64le(out8, bits, 8);
    }
}
