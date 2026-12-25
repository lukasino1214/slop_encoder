// tests/bc4_judge.hpp for avx512vnni, compiled like src/bc4_kernel_avx512vnni.cpp (see CMakeLists.txt).
#include "bc4_judge.hpp"

#if !XSIMD_WITH_AVX512VNNI_AVX512BW
    #error "bc4_judge_avx512vnni.cpp needs the code generation of src/bc4_kernel_avx512vnni.cpp"
#endif

namespace slop::detail::bc4 {
    auto judge_mismatches_avx512vnni(u32 seed, u32 rounds) -> u32 { return judge_mismatches<xsimd::avx512vnni<xsimd::avx512bw>>(seed, rounds); }
}
