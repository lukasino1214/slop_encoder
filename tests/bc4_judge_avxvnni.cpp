// tests/bc4_judge.hpp for avxvnni, compiled like src/bc4_kernel_avxvnni.cpp (see CMakeLists.txt).
#include "bc4_judge.hpp"

#if !XSIMD_WITH_AVXVNNI
    #error "bc4_judge_avxvnni.cpp needs the code generation of src/bc4_kernel_avxvnni.cpp"
#endif

namespace slop::detail::bc4 {
    auto judge_mismatches_avxvnni(u32 seed, u32 rounds) -> u32 { return judge_mismatches<xsimd::avxvnni>(seed, rounds); }
}
