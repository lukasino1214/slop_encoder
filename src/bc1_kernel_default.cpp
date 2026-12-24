// The BC1-BC3 colour kernel off x86-64: one kernel, for the compiler's default instruction set (NEON on arm64).
#include "bc1_kernel.hpp"

namespace slop::detail::bc1 {
    void encode_color_blocks_default(const u32* pixels, u32 count, const KernelParams& params, u8* out, std::size_t stride) {
        encode_color_blocks_on<xsimd::default_arch>(pixels, count, params, out, stride);
    }
}
