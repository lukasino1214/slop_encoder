// tests/bc4_judge.hpp for avx2, compiled like src/bc4_kernel_avx2.cpp (see CMakeLists.txt).
#include "bc4_judge.hpp"

#if !XSIMD_WITH_AVX2
    #error "bc4_judge_avx2.cpp needs the code generation of src/bc4_kernel_avx2.cpp"
#endif

namespace slop::detail::bc4 {
    auto judge_mismatches_avx2(u32 seed, u32 rounds) -> u32 { return judge_mismatches<xsimd::avx2>(seed, rounds); }
}
