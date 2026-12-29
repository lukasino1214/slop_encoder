// downsample()'s filter kernels for AVX-512 (F, CD, BW, DQ, VL; compiled with that code generation, see CMakeLists.txt); AVX-512 VNNI CPUs run it too.
#include "mip_kernel.hpp"

#if !XSIMD_WITH_AVX512BW
    #error "mip_kernel_avx512.cpp needs avx512 code generation"
#endif

SLOP_MIP_KERNEL_ENTRIES(avx512, xsimd::avx512bw)
