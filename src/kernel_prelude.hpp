#pragma once

// What every SIMD kernel header (src/bc1_kernel.hpp, src/bc4_kernel.hpp) includes first.
//
// A kernel header is compiled once per instruction set (src/<kernel>_<isa>.cpp, each with its own compiler flags), and
// the library runs the widest kernel the CPU supports. Two rules make that safe:
//   - The same bytes everywhere. A lane does exactly the arithmetic a block-at-a-time encoder does for its block, in
//     the same order: no fused multiply-add (the library builds with -ffp-contract=off and nothing here calls fma),
//     exact division only, and nothing crosses lanes except loop bounds and early exits.
//   - No shared code compiled for the wrong CPU. Everything in a kernel has internal linkage (an unnamed namespace) or
//     is a template on the instruction set, and it calls no function of a shared non-template type at run time (no
//     std::array, std::min, ...), nor xsimd batches of another instruction set than its own: the linker could otherwise
//     keep, say, the AVX-512 copy of such a function for the SSE4.2 kernel. The standard headers can still emit such
//     functions by themselves (with the DLL runtime, MSVC's <ostream>, which xsimd includes, emits
//     std::time_get<...>::_Getvals in every file), so they are compiled for the x86-64 baseline below whatever the
//     file's flags. cmake/check_kernel_objects.cmake (a test) checks the objects.

// Every standard header the kernels and xsimd include, for the x86-64 baseline (SSE2): functions declared between push
// and pop get target("no-sse3"), which also turns off everything built on SSE3 (SSSE3, SSE4, AVX, ...). They are first
// included here, so the later includes find them done. The intrinsics keep their own targets, so they come first. Only
// clang has the pragma; with other compilers, the check above is what guards the build.
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    #include <immintrin.h>
    #pragma clang attribute push(__attribute__((target("no-sse3"))), apply_to = function)
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <version>
#if defined(_WIN32)
    #include <malloc.h>
#endif
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
    #pragma clang attribute pop
#endif

#include "common.hpp"
#include "kernel_isa.hpp"

#include <xsimd/xsimd.hpp>

#if defined(_MSC_VER) && !defined(__clang__)
    #define SLOP_KERNEL_FORCE_INLINE __forceinline
#else
    #define SLOP_KERNEL_FORCE_INLINE [[gnu::always_inline]] inline
#endif

#if defined(SLOP_KERNEL_PROFILE) && (defined(__x86_64__) || defined(_M_X64)) && defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h>
#endif

namespace slop::detail::kernel {
    namespace {
        // SLOP_KERNEL_PROFILE: a kernel header's SLOP_PROFILE(stage) adds the cycles to the end of the enclosing scope
        // to its own profile counters (bc1.hpp, bc4.hpp).
#if defined(SLOP_KERNEL_PROFILE) && (defined(__x86_64__) || defined(_M_X64))
        [[nodiscard]] SLOP_KERNEL_FORCE_INLINE auto cycles() -> u64 {
    #if defined(_MSC_VER) && !defined(__clang__)
            return __rdtsc();
    #else
            return __builtin_ia32_rdtsc();
    #endif
        }

        struct ProfileScope {
            u64& counter;
            u64 start;
            explicit ProfileScope(u64& c) : counter{c}, start{cycles()} {}
            ProfileScope(const ProfileScope&) = delete;
            auto operator=(const ProfileScope&) -> ProfileScope& = delete;
            ~ProfileScope() { counter += cycles() - start; }
        };
    #define SLOP_KERNEL_PROFILE_SCOPE(counter) const ::slop::detail::kernel::ProfileScope profile_scope{counter}
#else
    #define SLOP_KERNEL_PROFILE_SCOPE(counter) static_cast<void>(0)
#endif
    }
}
