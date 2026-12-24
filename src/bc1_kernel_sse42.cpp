// The BC1-BC3 colour kernel for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at the
// build's own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt). SSE2 lacks the 32-bit multiplies, blends,
// integer min/max and floor the kernel uses everywhere.
#include "bc1_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "bc1_kernel_sse42.cpp needs SSE4.2 code generation"
#endif

namespace slop::detail::bc1 {
    void encode_color_blocks_sse42(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::sse4_2>(pixels, count, params, out, stride);
    }
}
