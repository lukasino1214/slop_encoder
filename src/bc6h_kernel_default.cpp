// The BC6H kernel off x86-64: one kernel, for the compiler's default instruction set (NEON on arm64).
#include "bc6h_kernel.hpp"

namespace slop::detail::bc6h {
    void encode_bc6h_blocks_default(const u16* halves, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::default_arch>(halves, count, params, out); }
}
