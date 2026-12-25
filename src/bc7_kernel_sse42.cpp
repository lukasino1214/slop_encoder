// The BC7 kernel for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at the build's
// own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt).
#include "bc7_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "bc7_kernel_sse42.cpp needs SSE4.2 code generation"
#endif

namespace slop::detail::bc7 {
    void encode_bc7_blocks_sse42(const u32* pixels, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::sse4_2>(pixels, count, params, out); }
}
