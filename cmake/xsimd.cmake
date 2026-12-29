# xsimd (BSD-3-Clause, header-only): the SIMD layer of the BC1-BC3 colour encoder, and the library's only dependency.
# It stays private: <slop/slop.hpp> does not include it, and linking slop::encoder adds nothing to a consumer's include
# path. Only the headers are used, through slop_xsimd, so xsimd's own CMake project (tests, install) never runs.
include(${CMAKE_CURRENT_LIST_DIR}/CPM.cmake)

CPMAddPackage(
    NAME xsimd
    GIT_REPOSITORY https://github.com/xtensor-stack/xsimd
    GIT_TAG        14.3.0
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY  YES
)
if(NOT EXISTS "${xsimd_SOURCE_DIR}/include/xsimd/xsimd.hpp")
    message(FATAL_ERROR "xsimd: include/xsimd/xsimd.hpp not found in ${xsimd_SOURCE_DIR}")
endif()

add_library(slop_xsimd INTERFACE)
target_include_directories(slop_xsimd SYSTEM INTERFACE "${xsimd_SOURCE_DIR}/include")
