// downsample()'s filter kernels for SSE4.2 (x86-64-v2), the lowest on x86-64: compiled with -msse4.2, or with cl.exe at the build's own /arch with xsimd's SSE4.2 code turned on (see CMakeLists.txt).
#include "mip_kernel.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "mip_kernel_sse42.cpp needs sse42 code generation"
#endif

SLOP_MIP_KERNEL_ENTRIES(sse42, xsimd::sse4_2)
