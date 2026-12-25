// The BC4/BC5 channel kernel for AVX2 (compiled with that code generation, see CMakeLists.txt), and its per-block search
// passes, which the AVX-512 kernels run too.
#include "bc4_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "bc4_kernel_avx2.cpp needs AVX2 code generation"
#endif

namespace slop::detail::bc4 {
    void encode_channel_blocks_avx2(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_blocks_on<xsimd::avx2>(pixels, count, channel, params, out, stride);
    }

    void encode_channel_pair_blocks_avx2(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_pair_blocks_on<xsimd::avx2>(pixels, count, params, out, stride);
    }

    void encode_bc2_alpha_blocks_avx2(const u32* pixels, u32 count, u8* out, std::size_t stride) {
        encode_bc2_alpha_blocks_on<xsimd::avx2>(pixels, count, out, stride);
    }

    void search_chunk_avx2(const u32* pixels, u32 n, u32 channel, const ChannelParams& params, const SpanTablePointers& spans, ChunkState& state, u32 pass) {
        search_chunk_on<xsimd::avx2>(pixels, n, channel, params, spans, state, pass);
    }
}
