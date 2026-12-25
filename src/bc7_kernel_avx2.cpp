// The BC7 kernel for AVX2 (compiled with that code generation, see CMakeLists.txt).
#include "bc7_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "bc7_kernel_avx2.cpp needs AVX2 code generation"
#endif

namespace slop::detail::bc7 {
    void encode_bc7_blocks_avx2(const u32* pixels, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::avx2>(pixels, count, params, out); }
}
