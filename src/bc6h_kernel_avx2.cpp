// The BC6H kernel for AVX2 (compiled with that code generation, see CMakeLists.txt).
#include "bc6h_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "bc6h_kernel_avx2.cpp needs AVX2 code generation"
#endif

namespace slop::detail::bc6h {
    void encode_bc6h_blocks_avx2(const u16* halves, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::avx2>(halves, count, params, out); }
}
