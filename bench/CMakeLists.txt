# slopbench, the benchmark harness, and its reference encoders (SLOP_BUILD_BENCH=ON). Everything the benchmark needs,
# its CMake included, is in bench/: the library and the tests never need it.

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps.cmake)

add_executable(slopbench
    "main.cpp"
    "platform/platform.cpp"
    "image/image.cpp"
    "bc/format.cpp"
    "bc/decode.cpp"
    "bc/bcdec_reference.cpp"
    "bc/dds.cpp"
    "encoders/registry.cpp"
    "encoders/common.cpp"
    "encoders/slop.cpp"
    "metrics/psnr.cpp"
    "metrics/ssim.cpp"
    "metrics/normal.cpp"
    "metrics/hdr.cpp"
    "metrics/blocks.cpp"
    "metrics/deltae.cpp"
    "metrics/flip.cpp"
    "run/corpus.cpp"
    "run/measure.cpp"
    "run/runner.cpp"
    "run/parallel.cpp"
    "run/dashboard.cpp"
    "run/report.cpp"
    "run/selftest.cpp"
    "run/kernels.cpp"
    "run/decode_bench.cpp"
    ${SLOP_REFERENCE_SOURCES}
)
# slopbench kernels and decode call the library's internal kernel entry points (src/bc1.hpp, src/bc4.hpp,
# src/decode.hpp), like slop_kernel_tests.
set_source_files_properties("run/kernels.cpp" "run/decode_bench.cpp" PROPERTIES INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/src")
target_precompile_headers(slopbench PRIVATE "pch.hpp")
set_project_warnings(slopbench)
slop_use_cxx26(slopbench)
target_include_directories(slopbench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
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
    slop_encoder_objects
    libassert::assert
    fmt::fmt
    cxxopts::cxxopts
    wuffs
    slopbench_third_party
    ${SLOP_REFERENCE_LIBRARIES}
)

# slopbench gpu: the CUDA encoders.
if(SLOP_CUDA)
    target_sources(slopbench PRIVATE "run/gpu_runner.cpp")
    target_link_libraries(slopbench PRIVATE slop::encoder_cuda CUDA::cudart_static)
    target_include_directories(slopbench SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(slopbench PRIVATE SLOPBENCH_CUDA=1)
endif()

add_test(NAME slopbench_selftest COMMAND slopbench selftest)
