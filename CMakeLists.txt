cmake_minimum_required(VERSION 4.0)
project(slop_encoder VERSION 0.8.0 LANGUAGES C CXX)

include(cmake/warnings.cmake)
include(cmake/static_analysis.cmake)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# No C++20 modules here: skip the dependency scan (it also trips over the clang-cl standard flags).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# By default only the library is built; the tests, the benchmark and the CUDA encoders are opt-in (SLOP_BUILD_TESTS,
# SLOP_BUILD_BENCH, SLOP_CUDA). As a subproject (add_subdirectory, FetchContent, CPM) it is also built for the baseline
# of the target: a consumer never gets -march=native unless it asks for it.
# SLOP_NATIVE tunes for the machine that runs the benchmark. Turn it off to compare encoders at a portable baseline
# (x86-64-v1); the BC1-BC7 kernels still use AVX2 / AVX-512 where the CPU has them (picked at run time).
option(SLOP_NATIVE "Compile with -march=native" ${PROJECT_IS_TOP_LEVEL})
option(SLOP_BUILD_BENCH "Build slopbench, the benchmark harness, and its reference encoders" OFF)
option(SLOP_BUILD_TESTS "Build the library's unit tests" OFF)
option(SLOP_BUILD_EXAMPLES "Build the examples (examples/)" OFF)
option(SLOP_INSTALL "Generate the install rules and the CMake package slop_encoder" ON)
option(SLOP_KERNEL_PROFILE "Count time-stamp cycles per stage of the BC1-BC6H kernels (for slopbench kernels; slower)" OFF)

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
            # cxx_std_20 from slop::encoder adds -std:c++20; the later C++26 flag wins.
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/clang:-std=c++26 -Wno-unused-command-line-argument>)
        else()
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/std:c++latest>)
        endif()
    else()
        target_compile_features(${target} PRIVATE cxx_std_26)
    endif()
endfunction()

# ---- The library -----------------------------------------------------------
# No allocation, no threads: <slop/slop.hpp> is the whole interface. The one dependency, xsimd, is private.
include(GNUInstallDirs)
include(cmake/xsimd.cmake)

# The BC1-BC3 colour encoder, the BC4/BC5 channel encoder (also BC3's alpha), the BC6H encoder and the BC7 encoder are
# each one kernel (src/bc1_kernel.hpp, src/bc4_kernel.hpp, src/bc6h_kernel.hpp, src/bc7_kernel.hpp) compiled once per
# instruction set; src/kernel_isa.cpp picks the widest one the CPU supports at run time. Every instruction set gives the
# same bytes. On x86-64 the kernels are SSE4.2, AVX2, AVX-512 and AVX-512 VNNI, and for BC4/BC5, BC6H and BC7 also
# AVX-VNNI (AVX2 with VEX vpdpwssd and vpdpbusd; BC1-BC3 colour runs its AVX2 kernel there). A CPU without SSE4.2 gets
# Status::UnsupportedCpu for BC1-BC5, and the scalar encoders of BC6H and BC7. Elsewhere there is one, for the
# compiler's default instruction set.
#
# The decoder's kernel (src/decode_kernel.hpp) is SSE4.2, AVX2 and AVX-512 only: AVX-VNNI runs the AVX2 one, AVX-512
# VNNI the AVX-512 one, and without SSE4.2 (or off x86-64) decode runs its scalar code.
set(SLOP_KERNELS bc1 bc4 bc6h bc7 mip decode)
# The kernels of an instruction set, when not all of them. BC1-BC3 colour runs AVX2's kernel on AVX-VNNI; downsample()'s
# filters (src/mip_kernel.hpp, no integer dot products) run AVX2's on AVX-VNNI and AVX-512's on AVX-512 VNNI.
set(SLOP_KERNELS_avxvnni bc4 bc6h bc7)
set(SLOP_KERNELS_avx512vnni bc1 bc4 bc6h bc7)
set(SLOP_KERNELS_default bc1 bc4 bc6h bc7 mip)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    set(SLOP_KERNELS_X86 1)
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # cl.exe compiles every kernel with the flags of the whole build. The standard headers emit shared functions
        # into every file that includes them (src/bc1_kernel.hpp), and cl.exe, unlike clang, cannot compile those for an
        # older CPU than the rest of the file: from a file with its own /arch, the linker could hand them to the whole
        # program. SSE4.2 needs no /arch, since cl.exe accepts the SSE4.1 intrinsics in any file; only xsimd has to be
        # told. AVX2 and AVX-512 need /arch, so they come only with SLOP_NATIVE (/arch:AVX2 for everything).
        set(SLOP_KERNEL_ISAS sse42)
        if(SLOP_NATIVE)
            list(APPEND SLOP_KERNEL_ISAS avx2)
        else()
            foreach(kernel ${SLOP_KERNELS})
                set_source_files_properties("src/${kernel}_kernel_sse42.cpp" PROPERTIES COMPILE_DEFINITIONS "__SSE4_1__;__SSE4_2__")
            endforeach()
        endif()
        set(SLOP_KERNEL_OWN_FLAGS OFF)
    else()
        set(SLOP_KERNEL_ISAS sse42 avx2 avxvnni avx512 avx512vnni)
        set(SLOP_KERNEL_OWN_FLAGS ON)
        set(_slop_flags_sse42 -msse4.2)
        set(_slop_flags_avx2 -mavx2)
        set(_slop_flags_avxvnni -mavx2 -mavxvnni)  # (no -mfma: xsimd's avxvnni is then avx2 plus vpdpwssd)
        set(_slop_flags_avx512 -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
        set(_slop_flags_avx512vnni ${_slop_flags_avx512} -mavx512vnni)
        foreach(isa sse42 avx2 avxvnni avx512 avx512vnni)
            if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")  # clang-cl, which has no /arch:SSE4.2
                list(TRANSFORM _slop_flags_${isa} PREPEND "/clang:")
            endif()
            set(_slop_kernels ${SLOP_KERNELS})
            if(DEFINED SLOP_KERNELS_${isa})
                set(_slop_kernels ${SLOP_KERNELS_${isa}})
            endif()
            foreach(kernel ${_slop_kernels})
                set_source_files_properties("src/${kernel}_kernel_${isa}.cpp" PROPERTIES COMPILE_OPTIONS "${_slop_flags_${isa}}")
            endforeach()
        endforeach()
    endif()
else()
    set(SLOP_KERNELS_X86 0)
    set(SLOP_KERNEL_ISAS default)
    set(SLOP_KERNEL_OWN_FLAGS OFF)
endif()
# SLOP_KERNEL_<ISA> tells src/kernel_isa.cpp and the encoders which kernels the build has.
set(SLOP_KERNEL_SOURCES "")
set(SLOP_KERNEL_DEFINITIONS "")
foreach(isa sse42 avx2 avxvnni avx512 avx512vnni default)
    string(TOUPPER "${isa}" _slop_isa)
    if(isa IN_LIST SLOP_KERNEL_ISAS)
        set(_slop_kernels ${SLOP_KERNELS})
        if(DEFINED SLOP_KERNELS_${isa})
            set(_slop_kernels ${SLOP_KERNELS_${isa}})
        endif()
        foreach(kernel ${_slop_kernels})
            list(APPEND SLOP_KERNEL_SOURCES "src/${kernel}_kernel_${isa}.cpp")
        endforeach()
        list(APPEND SLOP_KERNEL_DEFINITIONS "SLOP_KERNEL_${_slop_isa}=1")
    else()
        list(APPEND SLOP_KERNEL_DEFINITIONS "SLOP_KERNEL_${_slop_isa}=0")
    endif()
endforeach()

# The library's objects, compiled once: slop::encoder is made from them, and the tests and slopbench kernels, which call
# the internal entry points (src/*.hpp), link them directly. So those work with a shared slop::encoder too, which
# exports only the public interface.
add_library(slop_encoder_objects OBJECT
    "src/api.cpp"
    "src/kernel_isa.cpp"
    "src/bc1.cpp"
    ${SLOP_KERNEL_SOURCES}
    "src/bc4.cpp"
    "src/bc6h.cpp"
    "src/bc7.cpp"
    "src/mip.cpp"
    "src/decode.cpp"
)
# The generated <slop/version.hpp>.
configure_file("include/slop/version.hpp.in" "${PROJECT_BINARY_DIR}/include/slop/version.hpp" @ONLY)
target_include_directories(slop_encoder_objects
    PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>" "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
    PRIVATE "src")
target_compile_features(slop_encoder_objects PUBLIC cxx_std_20)
target_compile_definitions(slop_encoder_objects PRIVATE SLOP_KERNELS_X86=${SLOP_KERNELS_X86} ${SLOP_KERNEL_DEFINITIONS})
target_link_libraries(slop_encoder_objects PRIVATE "$<BUILD_INTERFACE:slop_xsimd>")
if(SLOP_KERNEL_PROFILE)
    target_compile_definitions(slop_encoder_objects PUBLIC "$<BUILD_INTERFACE:SLOP_KERNEL_PROFILE=1>")
endif()
# No fused multiply-add: an FMA rounds once where a multiply and an add round twice, and not every instruction set has
# one, so contracting would make the output depend on the instruction set. (MSVC does not contract by default.)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(slop_encoder_objects PRIVATE /clang:-ffp-contract=off)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(slop_encoder_objects PRIVATE -ffp-contract=off)
endif()
slop_use_cxx26(slop_encoder_objects)
set_project_warnings(slop_encoder_objects)

# slop::encoder: static by default, shared with BUILD_SHARED_LIBS (then only the public interface, SLOP_API, is exported).
add_library(slop_encoder $<TARGET_OBJECTS:slop_encoder_objects>)
add_library(slop::encoder ALIAS slop_encoder)
target_include_directories(slop_encoder PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>" "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>" "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(slop_encoder PUBLIC cxx_std_20)
set_target_properties(slop_encoder PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR} EXPORT_NAME encoder)
get_target_property(_slop_type slop_encoder TYPE)
if(_slop_type STREQUAL "SHARED_LIBRARY")
    set_target_properties(slop_encoder_objects PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_compile_definitions(slop_encoder_objects PRIVATE SLOP_SHARED SLOP_BUILDING)
    target_compile_definitions(slop_encoder INTERFACE SLOP_SHARED)
endif()

# The encoders on NVIDIA GPUs (slop::encoder_cuda), when SLOP_CUDA is on.
include(cmake/cuda.cmake)

# ---- Tests and benchmark ---------------------------------------------------
# Both opt-in, each self-contained in its directory: tests/ (doctest) and bench/ (slopbench, its dependencies and the
# reference encoders). enable_testing() is here so that ctest in the build directory sees the tests of both.
if(SLOP_BUILD_TESTS OR SLOP_BUILD_BENCH)
    enable_testing()
endif()
if(SLOP_BUILD_TESTS)
    add_subdirectory(tests)
endif()
if(SLOP_BUILD_BENCH)
    add_subdirectory(bench)
endif()

# ---- Examples ----------------------------------------------------------------
if(SLOP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ---- Install and the CMake package -------------------------------------------
# find_package(slop_encoder) gives slop::encoder, and slop::encoder_cuda when it was built (the component cuda).
if(SLOP_INSTALL)
    include(CMakePackageConfigHelpers)
    set(SLOP_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/slop_encoder")
    install(TARGETS slop_encoder EXPORT slop_encoder_targets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(FILES "include/slop/slop.hpp" "include/slop/base.hpp" "include/slop/types.hpp" "include/slop/encode.hpp" "include/slop/mip.hpp" "include/slop/decode.hpp" "include/slop/export.hpp"
        "${PROJECT_BINARY_DIR}/include/slop/version.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/slop")
    install(EXPORT slop_encoder_targets NAMESPACE slop:: DESTINATION "${SLOP_CMAKE_DIR}")
    if(SLOP_CUDA)
        install(TARGETS slop_encoder_cuda EXPORT slop_encoder_cuda_targets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
        install(FILES "include/slop/gpu.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/slop")
        install(EXPORT slop_encoder_cuda_targets NAMESPACE slop:: DESTINATION "${SLOP_CMAKE_DIR}")
    endif()
    configure_package_config_file("cmake/slop_encoderConfig.cmake.in" "${PROJECT_BINARY_DIR}/slop_encoderConfig.cmake"
        INSTALL_DESTINATION "${SLOP_CMAKE_DIR}")
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/slop_encoderConfigVersion.cmake" COMPATIBILITY SameMinorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/slop_encoderConfig.cmake" "${PROJECT_BINARY_DIR}/slop_encoderConfigVersion.cmake"
        DESTINATION "${SLOP_CMAKE_DIR}")
endif()
