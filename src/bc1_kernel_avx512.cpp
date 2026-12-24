// The BC1-BC3 colour kernel for AVX-512 (F, CD, BW, DQ and VL; compiled with that code generation, see CMakeLists.txt).
#include "bc1_kernel.hpp"

#if !XSIMD_WITH_AVX512BW
    #error "bc1_kernel_avx512.cpp needs AVX-512 BW code generation"
#endif

namespace slop::detail::bc1 {
    void encode_color_blocks_avx512(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::avx512bw>(pixels, count, params, out, stride);
    }
}
