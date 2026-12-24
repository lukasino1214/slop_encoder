include(FetchContent)
include(${CMAKE_CURRENT_LIST_DIR}/CPM.cmake)
set(FETCHCONTENT_FULLY_DISCONNECTED OFF)

# Everything here serves the tests and the harness. The library's one dependency, xsimd, is in xsimd.cmake.

# Third-party code: no warnings, the same Windows macros as the harness.
function(slop_third_party target)
    if(CMAKE_C_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-w>)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/w>)
    endif()
    if(WIN32)
        target_compile_definitions(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:NOMINMAX _CRT_SECURE_NO_WARNINGS>)
    endif()
endfunction()

# bcdec: the reference BCn decoder (BC1-BC7, BC6H). Every encoder's output, slop's included, is decoded with it, so
# quality numbers never depend on an encoder's own decoder. Used by the unit tests and the harness.
CPMAddPackage(
    NAME bcdec
    GIT_REPOSITORY https://github.com/iOrange/bcdec
    GIT_TAG        80859ed3b7afb1c527a2a99d70c61457bea72d0c
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)
add_library(slop_bcdec STATIC "${PROJECT_SOURCE_DIR}/bench/third_party/bcdec.c")
target_include_directories(slop_bcdec SYSTEM PUBLIC "${bcdec_SOURCE_DIR}")
slop_third_party(slop_bcdec)

if(SLOP_BUILD_TESTS)
    CPMAddPackage(
        NAME doctest
        GIT_REPOSITORY https://github.com/doctest/doctest
        GIT_TAG        v2.5.3
        GIT_SHALLOW    ON
        GIT_PROGRESS   TRUE
        DOWNLOAD_ONLY YES
    )
endif()

if(NOT SLOP_BUILD_BENCH)
    return()
endif()

# ---- Harness ---------------------------------------------------------------

CPMAddPackage(
    NAME libassert
    GIT_REPOSITORY https://github.com/jeremy-rifkin/libassert.git
    GIT_TAG        v2.2.1
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    EXCLUDE_FROM_ALL YES
)

CPMAddPackage(
    NAME fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt
    GIT_TAG        407c905e45ad75fc29bf0f9bb7c5c2fd3475976f
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    EXCLUDE_FROM_ALL YES
)

# cxxopts: command line parsing (header-only).
CPMAddPackage(
    NAME cxxopts
    GIT_REPOSITORY https://github.com/jarro2783/cxxopts
    GIT_TAG        v3.3.1
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    EXCLUDE_FROM_ALL YES
    SYSTEM YES
    OPTIONS
        "CXXOPTS_BUILD_EXAMPLES OFF"
        "CXXOPTS_BUILD_TESTS OFF"
        "CXXOPTS_ENABLE_INSTALL OFF"
)

# wuffs: LDR image decoding (PNG, JPEG, TGA, BMP, ...), compiled once as C++.
CPMAddPackage(
    NAME wuffs
    GIT_REPOSITORY https://github.com/google/wuffs
    GIT_TAG        v0.4.0-alpha.12
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)
set(WUFFS_SOURCE "${wuffs_SOURCE_DIR}/release/c/wuffs-unsupported-snapshot.c")
set_source_files_properties("${WUFFS_SOURCE}" PROPERTIES LANGUAGE CXX)
add_library(wuffs STATIC "${WUFFS_SOURCE}")
target_compile_definitions(wuffs PRIVATE WUFFS_IMPLEMENTATION)
target_include_directories(wuffs SYSTEM PUBLIC "${wuffs_SOURCE_DIR}/release/c")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(wuffs PRIVATE -w)
endif()

# tinyexr: EXR decoding for the BC6H sources. The 1.x single-header line; miniz comes with it.
CPMAddPackage(
    NAME tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr
    GIT_TAG        v1.0.13
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)

# stb: stb_image for Radiance .hdr files, stb_image_write for the decoded PNGs of --dump-dir.
CPMAddPackage(
    NAME stb
    GIT_REPOSITORY https://github.com/nothings/stb
    GIT_TAG        21866938dc8288aec83f31bb02e655a0d3847cd7
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)

# FLIP (NVlabs, BSD-3-Clause): the perceptual image difference metric, used through its single C++ header
# src/cpp/FLIP.h. The repository has no release tags, so a main-branch commit is pinned. Built without OpenMP.
CPMAddPackage(
    NAME flip
    GIT_REPOSITORY https://github.com/NVlabs/flip
    GIT_TAG        6540b718977062a930874cd054e82b866a2e8a70
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)
if(NOT EXISTS "${flip_SOURCE_DIR}/src/cpp/FLIP.h")
    message(FATAL_ERROR "FLIP: src/cpp/FLIP.h not found in ${flip_SOURCE_DIR}")
endif()

# One static library holding the single-header implementations, built without warnings.
add_library(slopbench_third_party STATIC
    "${PROJECT_SOURCE_DIR}/bench/third_party/stb.c"
    "${tinyexr_SOURCE_DIR}/tinyexr.cc"
    "${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c"
)
target_include_directories(slopbench_third_party SYSTEM PUBLIC
    "${stb_SOURCE_DIR}"
    "${tinyexr_SOURCE_DIR}"
    "${tinyexr_SOURCE_DIR}/deps/miniz"
)
target_link_libraries(slopbench_third_party PUBLIC slop_bcdec)
# No OpenMP or threads inside the loaders: the benchmark process stays single-threaded apart from what an encoder does.
target_compile_definitions(slopbench_third_party PUBLIC TINYEXR_USE_MINIZ=1 TINYEXR_USE_OPENMP=0 TINYEXR_USE_THREAD=0 PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_compile_features(slopbench_third_party PRIVATE cxx_std_17)
slop_third_party(slopbench_third_party)

# ---- Reference encoders ----------------------------------------------------
# One file per library in cmake/references/. Each adds an option SLOP_WITH_<NAME>, fetches the library with CPM
# (pinned), builds the parts it needs as a static library without warnings, and registers its adapter
# bench/encoders/<name>.cpp with slop_add_reference(). No library is built with OpenMP: every encoder must run on
# the calling thread only.
set(SLOP_REFERENCE_LIBRARIES "")
set(SLOP_REFERENCE_SOURCES "")
set(SLOP_REFERENCE_DEFINITIONS "")
set(SLOP_REFERENCE_INCLUDES "")

# slop_add_reference(NAME <name> VERSION <text> [LIBRARIES <targets...>] [INCLUDES <dirs...>])
# Compiles bench/encoders/<name>.cpp into slopbench with SLOP_WITH_<NAME> and SLOP_<NAME>_VERSION defined.
function(slop_add_reference)
    cmake_parse_arguments(ARG "" "NAME;VERSION" "LIBRARIES;INCLUDES" ${ARGN})
    string(TOUPPER "${ARG_NAME}" upper)
    set(SLOP_REFERENCE_SOURCES ${SLOP_REFERENCE_SOURCES} "bench/encoders/${ARG_NAME}.cpp" PARENT_SCOPE)
    set(SLOP_REFERENCE_LIBRARIES ${SLOP_REFERENCE_LIBRARIES} ${ARG_LIBRARIES} PARENT_SCOPE)
    set(SLOP_REFERENCE_INCLUDES ${SLOP_REFERENCE_INCLUDES} ${ARG_INCLUDES} PARENT_SCOPE)
    set(SLOP_REFERENCE_DEFINITIONS ${SLOP_REFERENCE_DEFINITIONS} "SLOP_WITH_${upper}" "SLOP_${upper}_VERSION=\"${ARG_VERSION}\"" PARENT_SCOPE)
endfunction()

# ISPC references (bc7e, ispc_tc). With SLOP_NATIVE the kernels are built for several instruction sets and the
# best one the CPU supports is picked at run time (AVX-512 on Zen 4); otherwise SSE2 only.
if(SLOP_NATIVE)
    set(_slop_ispc_default "sse4-i32x4;avx2-i32x8;avx512skx-x16")
else()
    set(_slop_ispc_default "sse2-i32x4")
endif()
set(SLOP_ISPC_TARGETS "${_slop_ispc_default}" CACHE STRING "ISPC instruction sets for the ISPC reference encoders")

set(SLOP_REFERENCE_LIST etcpak ispc_tc rgbcx zap basisu_bc7f bc7e)
foreach(_reference IN LISTS SLOP_REFERENCE_LIST)
    include(${CMAKE_CURRENT_LIST_DIR}/references/${_reference}.cmake)
endforeach()
