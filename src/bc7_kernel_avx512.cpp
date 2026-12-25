// The BC7 kernel for AVX-512 (F, CD, BW, DQ and VL; compiled with that code generation, see CMakeLists.txt).
#include "bc7_kernel.hpp"

#if !XSIMD_WITH_AVX512BW
    #error "bc7_kernel_avx512.cpp needs AVX-512 BW code generation"
#endif

namespace slop::detail::bc7 {
    void encode_bc7_blocks_avx512(const u32* pixels, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::avx512bw>(pixels, count, params, out); }
}
