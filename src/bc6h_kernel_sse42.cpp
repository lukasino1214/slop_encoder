// The BC6H kernel for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at the build's
// own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt).
#include "bc6h_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "bc6h_kernel_sse42.cpp needs SSE4.2 code generation"
#endif

namespace slop::detail::bc6h {
    void encode_bc6h_blocks_sse42(const u16* halves, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::sse4_2>(halves, count, params, out); }
}
