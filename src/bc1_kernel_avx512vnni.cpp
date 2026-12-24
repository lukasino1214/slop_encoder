// The BC1-BC3 colour kernel for AVX-512 with VNNI (the AVX-512 set plus VNNI; compiled with that code generation, see
// CMakeLists.txt): the integer error accumulates with vpdpwssd.
#include "bc1_kernel.hpp"

#if !XSIMD_WITH_AVX512VNNI_AVX512BW
    #error "bc1_kernel_avx512vnni.cpp needs AVX-512 BW and VNNI code generation"
#endif

namespace slop::detail::bc1 {
    void encode_color_blocks_avx512vnni(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::avx512vnni<xsimd::avx512bw>>(pixels, count, params, out, stride);
    }
}
