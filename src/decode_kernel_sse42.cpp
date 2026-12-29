// The decoder's kernel for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at the
// build's own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt).
#define SLOP_DECODE_KERNEL_SSE42 1
#include "decode_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "decode_kernel_sse42.cpp needs SSE4.2 code generation"
#endif

namespace slop::detail::decode {
    void decode_blocks_sse42(Format format, PixelType type, const u8* blocks, u32 count, u8* out, usize pitch) {
        decode_blocks_on<Sse>(format, type, blocks, count, out, pitch);
    }
}
