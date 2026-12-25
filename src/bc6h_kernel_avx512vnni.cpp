// The BC6H kernel for AVX-512 with VNNI (the AVX-512 set plus VNNI; compiled with that code generation, see
// CMakeLists.txt).
#include "bc6h_kernel.hpp"

#if !XSIMD_WITH_AVX512VNNI_AVX512BW
    #error "bc6h_kernel_avx512vnni.cpp needs AVX-512 BW and VNNI code generation"
#endif

namespace slop::detail::bc6h {
    void encode_bc6h_blocks_avx512vnni(const u16* halves, u32 count, const KernelParams& params, u8* out) {
        encode_blocks_on<xsimd::avx512vnni<xsimd::avx512bw>>(halves, count, params, out);
    }
}
