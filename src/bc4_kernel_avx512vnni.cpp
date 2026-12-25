// The BC4/BC5 channel kernel for AVX-512 with VNNI (the AVX-512 set plus VNNI; compiled with that code generation, see
// CMakeLists.txt): the integer error accumulates with vpdpwssd.
#include "bc4_kernel.hpp"

#if !XSIMD_WITH_AVX512VNNI_AVX512BW
    #error "bc4_kernel_avx512vnni.cpp needs AVX-512 BW and VNNI code generation"
#endif

namespace slop::detail::bc4 {
    void encode_channel_blocks_avx512vnni(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_blocks_on<xsimd::avx512vnni<xsimd::avx512bw>>(pixels, count, channel, params, out, stride);
    }

    void encode_channel_pair_blocks_avx512vnni(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_pair_blocks_on<xsimd::avx512vnni<xsimd::avx512bw>>(pixels, count, params, out, stride);
    }

    void encode_bc2_alpha_blocks_avx512vnni(const u32* pixels, u32 count, u8* out, std::size_t stride) {
        encode_bc2_alpha_blocks_on<xsimd::avx512vnni<xsimd::avx512bw>>(pixels, count, out, stride);
    }
}
