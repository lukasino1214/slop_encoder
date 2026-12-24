cmake_minimum_required(VERSION 4.0)
project(slop_coder VERSION 0.3.0 LANGUAGES C CXX)

include(cmake/warnings.cmake)
include(cmake/static_analysis.cmake)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# No C++20 modules here: skip the dependency scan (it also trips over the clang-cl standard flags).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Tune for the machine that runs the benchmark. Turn it off to compare encoders at a portable baseline (x86-64-v1).
option(SLOP_NATIVE "Compile with -march=native" ON)
option(SLOP_BUILD_BENCH "Build slopbench, the benchmark harness, and its reference encoders" ON)
option(SLOP_BUILD_TESTS "Build the library's unit tests" ON)

# ---- Code generation -------------------------------------------------------
# Applied to every target from here on (the library, the harness and every reference encoder), so all encoders are
# compiled for the same instruction set.
set(SLOP_ARCH_FLAGS "")
if(SLOP_NATIVE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(SLOP_ARCH_FLAGS "/clang:-march=native")
    elseif(MSVC)
        # cl.exe has no -march=native; AVX2 is the widest level every reference library is known to build with.
        set(SLOP_ARCH_FLAGS "/arch:AVX2")
    else()
        set(SLOP_ARCH_FLAGS "-march=native")
    endif()
    # C and C++ only: ISPC gets its targets from SLOP_ISPC_TARGETS.
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:${SLOP_ARCH_FLAGS}>")
endif()

# The project's own targets are written in C++26; the public header needs only C++20.
function(slop_use_cxx26 target)
    if(MSVC OR (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            # cxx_std_20 from slop::coder adds -std:c++20; the later C++26 flag wins.
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/clang:-std=c++26 -Wno-unused-command-line-argument>)
        else()
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/std:c++latest>)
        endif()
    else()
        target_compile_features(${target} PRIVATE cxx_std_26)
    endif()
endfunction()

# ---- The library -----------------------------------------------------------
# No allocation, no threads: <slop/bc.hpp> is the whole interface. The one dependency, xsimd, is private.
include(cmake/xsimd.cmake)

# The BC1-BC3 colour encoder is one kernel (src/bc1_kernel.hpp) compiled once per instruction set; src/bc1.cpp picks
# the widest one the CPU supports at run time. Every instruction set gives the same bytes. On x86-64 the kernels are
# SSE2 (the baseline), AVX2 and AVX-512; elsewhere there is one, for the compiler's default instruction set.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    set(SLOP_KERNELS_X86 1)
    set(SLOP_KERNEL_SOURCES "src/bc1_kernel_sse2.cpp" "src/bc1_kernel_avx2.cpp" "src/bc1_kernel_avx512.cpp")
    set(_slop_avx2 -mavx2)
    set(_slop_avx512 -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        list(TRANSFORM _slop_avx2 PREPEND "/clang:")
        list(TRANSFORM _slop_avx512 PREPEND "/clang:")
    elseif(MSVC)
        set(_slop_avx2 /arch:AVX2)
        set(_slop_avx512 /arch:AVX512)
    endif()
    set_source_files_properties("src/bc1_kernel_avx2.cpp" PROPERTIES COMPILE_OPTIONS "${_slop_avx2}")
    set_source_files_properties("src/bc1_kernel_avx512.cpp" PROPERTIES COMPILE_OPTIONS "${_slop_avx512}")
else()
    set(SLOP_KERNELS_X86 0)
    set(SLOP_KERNEL_SOURCES "src/bc1_kernel_default.cpp")
endif()

add_library(slop_coder STATIC
    "src/api.cpp"
    "src/bc1.cpp"
    ${SLOP_KERNEL_SOURCES}
    "src/bc4.cpp"
    "src/bc6h.cpp"
    "src/bc7.cpp"
)
add_library(slop::coder ALIAS slop_coder)
target_include_directories(slop_coder PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>" PRIVATE "src")
target_compile_features(slop_coder PUBLIC cxx_std_20)
target_compile_definitions(slop_coder PRIVATE SLOP_KERNELS_X86=${SLOP_KERNELS_X86})
target_link_libraries(slop_coder PRIVATE slop_xsimd)
# No fused multiply-add: an FMA rounds once where a multiply and an add round twice, and not every instruction set has
# one, so contracting would make the output depend on the instruction set. (MSVC does not contract by default.)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(slop_coder PRIVATE /clang:-ffp-contract=off)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(slop_coder PRIVATE -ffp-contract=off)
endif()
slop_use_cxx26(slop_coder)
set_project_warnings(slop_coder)

if(SLOP_BUILD_BENCH OR SLOP_BUILD_TESTS)
    include(cmake/deps.cmake)
endif()

# ---- Benchmark harness -----------------------------------------------------
if(SLOP_BUILD_BENCH)
    add_executable(slopbench
        "bench/main.cpp"
        "bench/platform/platform.cpp"
        "bench/image/image.cpp"
        "bench/bc/format.cpp"
        "bench/bc/decode.cpp"
        "bench/bc/dds.cpp"
        "bench/encoders/registry.cpp"
        "bench/encoders/common.cpp"
        "bench/encoders/slop.cpp"
        "bench/metrics/psnr.cpp"
        "bench/metrics/ssim.cpp"
        "bench/metrics/normal.cpp"
        "bench/metrics/hdr.cpp"
        "bench/metrics/blocks.cpp"
        "bench/metrics/deltae.cpp"
        "bench/metrics/flip.cpp"
        "bench/run/corpus.cpp"
        "bench/run/runner.cpp"
        "bench/run/parallel.cpp"
        "bench/run/dashboard.cpp"
        "bench/run/report.cpp"
        "bench/run/selftest.cpp"
        ${SLOP_REFERENCE_SOURCES}
    )
    target_precompile_headers(slopbench PRIVATE "bench/pch.hpp")
    set_project_warnings(slopbench)
    slop_use_cxx26(slopbench)
    target_include_directories(slopbench PRIVATE "bench")
    target_include_directories(slopbench SYSTEM PRIVATE ${SLOP_REFERENCE_INCLUDES} "${flip_SOURCE_DIR}/src/cpp")
    # FLIP.h comes in as a SYSTEM include: its warnings are not ours, and without OpenMP its "#pragma omp" loops stay
    # on the calling thread.
    target_compile_definitions(slopbench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN ${SLOP_REFERENCE_DEFINITIONS})

    # What the binary was built with, written into every results .json. Quotes are dropped so the flags fit in a literal.
    string(REPLACE "\"" "" _slop_flags "${CMAKE_CXX_FLAGS} ${SLOP_ARCH_FLAGS}")
    string(REPLACE "\"" "" _slop_flags_release "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "\"" "" _slop_flags_relwithdebinfo "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
    string(REPLACE "\"" "" _slop_flags_debug "${CMAKE_CXX_FLAGS_DEBUG}")
    string(STRIP "${_slop_flags}" _slop_flags)
    target_compile_definitions(slopbench PRIVATE
        SLOP_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
        SLOP_CXX_FLAGS="${_slop_flags}"
        "$<$<CONFIG:Release>:SLOP_CXX_FLAGS_CONFIG=\"${_slop_flags_release}\">"
        "$<$<CONFIG:RelWithDebInfo>:SLOP_CXX_FLAGS_CONFIG=\"${_slop_flags_relwithdebinfo}\">"
        "$<$<CONFIG:Debug>:SLOP_CXX_FLAGS_CONFIG=\"${_slop_flags_debug}\">"
        SLOP_BUILD_TYPE="$<CONFIG>"
        SLOP_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    )

    target_link_libraries(slopbench PRIVATE
        slop::coder
        libassert::assert
        fmt::fmt
        cxxopts::cxxopts
        wuffs
        slopbench_third_party
        ${SLOP_REFERENCE_LIBRARIES}
    )
endif()

# ---- Tests -----------------------------------------------------------------
if(SLOP_BUILD_TESTS OR SLOP_BUILD_BENCH)
    enable_testing()
endif()

if(SLOP_BUILD_TESTS)
    add_executable(slop_tests "tests/slop_tests.cpp")
    set_project_warnings(slop_tests)
    slop_use_cxx26(slop_tests)
    target_link_libraries(slop_tests PRIVATE slop::coder slop_bcdec)
    target_include_directories(slop_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
    target_compile_definitions(slop_tests PRIVATE NOMINMAX)
    add_test(NAME slop_tests COMMAND slop_tests)

    # The colour kernels through the library's internal entry points (src/bc1.hpp): every instruction set the CPU
    # has must give the same bytes, whatever the other blocks of a call.
    add_executable(slop_kernel_tests "tests/kernel_tests.cpp")
    set_project_warnings(slop_kernel_tests)
    slop_use_cxx26(slop_kernel_tests)
    target_link_libraries(slop_kernel_tests PRIVATE slop::coder)
    target_include_directories(slop_kernel_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_include_directories(slop_kernel_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
    target_compile_definitions(slop_kernel_tests PRIVATE NOMINMAX)
    add_test(NAME slop_kernel_tests COMMAND slop_kernel_tests)

    # The public header must compile as plain C++20, with nothing newer and no extensions.
    add_executable(slop_api_cxx20 "tests/api_cxx20.cpp")
    set_target_properties(slop_api_cxx20 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    set_project_warnings(slop_api_cxx20)
    target_link_libraries(slop_api_cxx20 PRIVATE slop::coder)
    add_test(NAME api_cxx20 COMMAND slop_api_cxx20)
endif()

if(SLOP_BUILD_BENCH)
    add_test(NAME slopbench_selftest COMMAND slopbench selftest)
endif()
