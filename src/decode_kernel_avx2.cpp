// The decoder's kernel for AVX2 (compiled with that code generation, see CMakeLists.txt); AVX-VNNI CPUs run it too.
#define SLOP_DECODE_KERNEL_AVX2 1
#include "decode_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "decode_kernel_avx2.cpp needs AVX2 code generation"
#endif

namespace slop::detail::decode {
    void decode_blocks_avx2(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch) {
        decode_blocks_on<Avx2>(format, type, blocks, count, out, pitch);
    }
}
