// The BC4/BC5 channel kernel for AVX-VNNI: AVX2 with the VEX-encoded vpdpwssd and vpdpbusd (Intel's cores from Alder
// Lake on, without AVX-512; compiled with that code generation, see CMakeLists.txt), with its own per-block search.
#include "bc4_kernel.hpp"

#if !XSIMD_WITH_AVX2 || !XSIMD_WITH_AVXVNNI
    #error "bc4_kernel_avxvnni.cpp needs AVX2 and AVX-VNNI code generation"
#endif

namespace slop::detail::bc4 {
    void encode_channel_blocks_avxvnni(const u32* pixels, u32 count, u32 channel, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_blocks_on<xsimd::avxvnni>(pixels, count, channel, params, out, stride);
    }

    void encode_channel_pair_blocks_avxvnni(const u32* pixels, u32 count, const ChannelParams& params, u8* out, std::size_t stride) {
        encode_channel_pair_blocks_on<xsimd::avxvnni>(pixels, count, params, out, stride);
    }

    void encode_bc2_alpha_blocks_avxvnni(const u32* pixels, u32 count, u8* out, std::size_t stride) {
        encode_bc2_alpha_blocks_on<xsimd::avxvnni>(pixels, count, out, stride);
    }
}
