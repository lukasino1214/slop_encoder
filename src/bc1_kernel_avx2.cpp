// The BC1-BC3 colour kernel for AVX2 (compiled with AVX2 code generation; see CMakeLists.txt).
#include "bc1_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "bc1_kernel_avx2.cpp needs AVX2 code generation"
#endif

namespace slop::detail::bc1 {
    void encode_color_blocks_avx2(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::avx2>(pixels, count, params, out, stride);
    }
}
