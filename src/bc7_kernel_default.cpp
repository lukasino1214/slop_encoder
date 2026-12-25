// The BC7 kernel off x86-64: one kernel, for the compiler's default instruction set (NEON on arm64).
#include "bc7_kernel.hpp"

namespace slop::detail::bc7 {
    void encode_bc7_blocks_default(const u32* pixels, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::default_arch>(pixels, count, params, out); }
}
