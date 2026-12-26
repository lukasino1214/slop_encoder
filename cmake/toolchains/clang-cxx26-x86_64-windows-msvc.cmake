# clang-cl from the spwn02/clang-cxx26 fork (C++26 reflection, contracts) with its libc++.
# Everything (luna and all FetchContent deps) is compiled against libc++ instead of the MSVC STL,
# because <meta> only exists in the fork's libc++.

include(${CMAKE_CURRENT_LIST_DIR}/vcvars.cmake)

if(NOT DEFINED LUNA_CXX26_ROOT)
    if(DEFINED ENV{LUNA_CXX26_ROOT})
        set(LUNA_CXX26_ROOT "$ENV{LUNA_CXX26_ROOT}")
    else()
        set(LUNA_CXX26_ROOT "C:/dev/cxx26")
    endif()
endif()
file(TO_CMAKE_PATH "${LUNA_CXX26_ROOT}" LUNA_CXX26_ROOT)
set(LUNA_CXX26_ROOT "${LUNA_CXX26_ROOT}" CACHE PATH "Install prefix of the clang-cxx26 toolchain")
set(LUNA_CXX26 ON CACHE BOOL "Building with the clang-cxx26 toolchain" FORCE)

find_program(GPU_CLANG_CL clang-cl REQUIRED HINTS "${LUNA_CXX26_ROOT}/bin" NO_DEFAULT_PATH)
find_program(GPU_LLD_LINK lld-link REQUIRED HINTS "${LUNA_CXX26_ROOT}/bin" NO_DEFAULT_PATH)
# The fork install has no llvm-lib/rc/mt; take them from the stock LLVM on PATH.
find_program(GPU_LLVM_LIB llvm-lib REQUIRED)
find_program(GPU_LLVM_RC llvm-rc REQUIRED)
find_program(GPU_LLVM_MT llvm-mt REQUIRED)

set(CMAKE_C_COMPILER "${GPU_CLANG_CL}" CACHE FILEPATH "C compiler" FORCE)
set(CMAKE_CXX_COMPILER "${GPU_CLANG_CL}" CACHE FILEPATH "C++ compiler" FORCE)
set(CMAKE_LINKER "${GPU_LLD_LINK}" CACHE FILEPATH "Linker" FORCE)
set(CMAKE_AR "${GPU_LLVM_LIB}" CACHE FILEPATH "Librarian" FORCE)
set(CMAKE_RC_COMPILER "${GPU_LLVM_RC}" CACHE FILEPATH "Resource compiler" FORCE)
set(CMAKE_MT "${GPU_LLVM_MT}" CACHE FILEPATH "Manifest tool" FORCE)

# libc++ was built against the DLL CRT (/MD), so everything must use it.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING "" FORCE)

# Drop the MSVC STL from the search path; libc++ headers must come before the UCRT headers.
# Passed as -I (not -imsvc) so libc++'s wrapper headers (stddef.h, ...) win over clang's builtin ones.
# -fno-function-type-language-linkage is a local addition to the fork: it makes extern "C" and C++
# function types the same type again (like stock Clang/MSVC). Without it, third-party code (GLFW
# callbacks, wuffs, meshoptimizer, Tracy, ...) fails to compile or link.
set(CMAKE_CXX_FLAGS_INIT "/clang:-nostdinc++ \"-I${LUNA_CXX26_ROOT}/include/c++/v1\" -fno-function-type-language-linkage")

list(APPEND CMAKE_C_STANDARD_INCLUDE_DIRECTORIES ${MSVC_ENV_INCLUDE})
list(REMOVE_DUPLICATES CMAKE_C_STANDARD_INCLUDE_DIRECTORIES)
set(CMAKE_C_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_C_STANDARD_INCLUDE_DIRECTORIES} CACHE STRING "")

list(APPEND CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${MSVC_ENV_INCLUDE})
list(REMOVE_DUPLICATES CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES)
set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES} CACHE STRING "")

list(APPEND CMAKE_RC_STANDARD_INCLUDE_DIRECTORIES ${MSVC_ENV_INCLUDE})
list(REMOVE_DUPLICATES CMAKE_RC_STANDARD_INCLUDE_DIRECTORIES)
set(CMAKE_RC_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_RC_STANDARD_INCLUDE_DIRECTORIES} CACHE STRING "")

# Static libc++ plus compiler-rt builtins (_Float16 / __bf16 conversions used by libc++).
set(LUNA_CXX26_BUILTINS "${LUNA_CXX26_ROOT}/lib/clang/22/lib/windows/clang_rt.builtins-x86_64.lib")
# They go in the linker flags (before the objects) rather than the trailing standard libraries,
# so lld searches libc++ before msvcrt.lib; otherwise both provide std::nothrow -> duplicate symbol.
# msvcprt.lib provides the vcruntime exception_ptr helpers (__ExceptionPtr*) libc++ uses on Windows.
set(_luna_cxx26_libs "\"${LUNA_CXX26_ROOT}/lib/libc++.lib\" \"${LUNA_CXX26_BUILTINS}\" msvcprt.lib")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_luna_cxx26_libs}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${_luna_cxx26_libs}")
set(CMAKE_EXE_LINKER_FLAGS_INIT    "${_luna_cxx26_libs}")

foreach(libpath ${MSVC_ENV_LIBPATH} ${MSVC_ENV_LIB})
    set(CMAKE_SHARED_LINKER_FLAGS_INIT "${CMAKE_SHARED_LINKER_FLAGS_INIT} \"/LIBPATH:${libpath}\"")
    set(CMAKE_MODULE_LINKER_FLAGS_INIT "${CMAKE_MODULE_LINKER_FLAGS_INIT} \"/LIBPATH:${libpath}\"")
    set(CMAKE_EXE_LINKER_FLAGS_INIT    "${CMAKE_EXE_LINKER_FLAGS_INIT} \"/LIBPATH:${libpath}\"")
endforeach()

list(APPEND LINK_DIRECTORIES ${MSVC_ENV_LIB} ${MSVC_ENV_LIBPATH})
list(REMOVE_DUPLICATES LINK_DIRECTORIES)
set(LINK_DIRECTORIES ${LINK_DIRECTORIES} CACHE STRING "")
link_directories(BEFORE ${LINK_DIRECTORIES})

# nvcc compiles the CUDA encoders with cl.exe and the MSVC STL, which does not link with code built on libc++.
set(SLOP_CUDA OFF CACHE BOOL "Build the CUDA BC1, BC4, BC5 and BC6H encoders (slop::cuda)")

# No clang-scan-deps in the install; luna doesn't use modules.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF CACHE BOOL "" FORCE)

list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
    MSVC_ENV_INCLUDE
    MSVC_ENV_LIBPATH
    MSVC_ENV_VAR_NAMES
    MSVC_ENV_Path
    MSVC_ENV_LIB
    LUNA_CXX26_ROOT)

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
