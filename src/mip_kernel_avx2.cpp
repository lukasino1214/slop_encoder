// downsample()'s filter kernels for AVX2 (compiled with that code generation, see CMakeLists.txt); AVX-VNNI CPUs run it too.
#include "mip_kernel.hpp"

#if !XSIMD_WITH_AVX2
    #error "mip_kernel_avx2.cpp needs avx2 code generation"
#endif

SLOP_MIP_KERNEL_ENTRIES(avx2, xsimd::avx2)
