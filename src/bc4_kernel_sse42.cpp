// The BC4/BC5 channel kernel for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at
// the build's own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt).
#include "bc4_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "bc4_kernel_sse42.cpp needs SSE4.2 code generation"
#endif

namespace slop::detail::bc4 {
    void encode_channel_blocks_sse42(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_blocks_on<xsimd::sse4_2>(pixels, count, channel, params, out, stride);
    }

    void encode_channel_pair_blocks_sse42(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_pair_blocks_on<xsimd::sse4_2>(pixels, count, params, out, stride);
    }

    void encode_bc2_alpha_blocks_sse42(const u32* pixels, u32 count, u8* out, std::size_t stride) {
        encode_bc2_alpha_blocks_on<xsimd::sse4_2>(pixels, count, out, stride);
    }
}
