// downsample()'s filter kernels for the compiler's default instruction set, off x86-64 (NEON on arm64).
#include "mip_kernel.hpp"

SLOP_MIP_KERNEL_ENTRIES(default, xsimd::default_arch)
