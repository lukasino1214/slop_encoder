// tests/bc4_judge.hpp for avx512, compiled like src/bc4_kernel_avx512.cpp (see CMakeLists.txt).
#include "bc4_judge.hpp"

#if !XSIMD_WITH_AVX512BW
    #error "bc4_judge_avx512.cpp needs the code generation of src/bc4_kernel_avx512.cpp"
#endif

namespace slop::detail::bc4 {
    auto judge_mismatches_avx512(u32 seed, u32 rounds) -> u32 { return judge_mismatches<xsimd::avx512bw>(seed, rounds); }
}
