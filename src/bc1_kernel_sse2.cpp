// The BC1-BC3 colour kernel for SSE2, the x86-64 baseline (compiled without extra flags; see CMakeLists.txt).
#include "bc1_kernel.hpp"

#if !XSIMD_WITH_SSE2
    #error "bc1_kernel_sse2.cpp needs SSE2 code generation"
#endif

namespace slop::detail::bc1 {
    void encode_color_blocks_sse2(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::sse2>(pixels, count, params, out, stride);
    }
}
