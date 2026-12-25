// The BC7 kernel for AVX-VNNI: AVX2 with the VEX-encoded vpdpwssd (Intel's cores from Alder Lake on, without AVX-512;
// compiled with that code generation, see CMakeLists.txt). BC1-BC3 colour has no kernel of its own for it.
#include "bc7_kernel.hpp"

#if !XSIMD_WITH_AVX2 || !XSIMD_WITH_AVXVNNI
    #error "bc7_kernel_avxvnni.cpp needs AVX2 and AVX-VNNI code generation"
#endif

namespace slop::detail::bc7 {
    void encode_bc7_blocks_avxvnni(const u32* pixels, u32 count, const KernelParams& params, u8* out) { encode_blocks_on<xsimd::avxvnni>(pixels, count, params, out); }
}
