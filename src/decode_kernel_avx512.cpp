// The decoder's kernel for AVX-512 (F, CD, BW, DQ, VL; compiled with that code generation, see CMakeLists.txt);
// AVX-512 VNNI CPUs run it too.
#define SLOP_DECODE_KERNEL_AVX512 1
#include "decode_kernel.hpp"

#if !XSIMD_WITH_AVX512BW
    #error "decode_kernel_avx512.cpp needs AVX-512 BW code generation"
#endif

namespace slop::detail::decode {
    void decode_blocks_avx512(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch) {
        decode_blocks_on<Avx512>(format, type, blocks, count, out, pitch);
    }
}
