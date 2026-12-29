# Shared by the tests (tests/) and the benchmark (bench/), so that neither needs the other.
include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/CPM.cmake)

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
# quality numbers never depend on an encoder's own decoder. BC4/BC5 use the precise path (exact 8-bit rounding of the
# interpolated values, as the D3D spec describes), so encoders are not penalised by decoder approximations.
CPMAddPackage(
    NAME bcdec
    GIT_REPOSITORY https://github.com/iOrange/bcdec
    GIT_TAG        80859ed3b7afb1c527a2a99d70c61457bea72d0c
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)
set(_slop_bcdec_source "${PROJECT_BINARY_DIR}/slop_bcdec/bcdec.c")
file(CONFIGURE OUTPUT "${_slop_bcdec_source}" CONTENT "#define BCDEC_IMPLEMENTATION\n#define BCDEC_BC4BC5_PRECISE\n#include <bcdec.h>\n")
# Global, so that tests/ and bench/ can both link it whichever of them created it.
add_library(slop_bcdec STATIC "${_slop_bcdec_source}")
target_include_directories(slop_bcdec SYSTEM PUBLIC "${bcdec_SOURCE_DIR}")
slop_third_party(slop_bcdec)
