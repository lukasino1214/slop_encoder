// tests/bc4_judge.hpp for sse42, compiled like src/bc4_kernel_sse42.cpp (see CMakeLists.txt).
#include "bc4_judge.hpp"

#if !XSIMD_WITH_SSE4_2
    #error "bc4_judge_sse42.cpp needs the code generation of src/bc4_kernel_sse42.cpp"
#endif

namespace slop::detail::bc4 {
    auto judge_mismatches_sse42(u32 seed, u32 rounds) -> u32 { return judge_mismatches<xsimd::sse4_2>(seed, rounds); }
}
