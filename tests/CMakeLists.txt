# The unit tests (SLOP_BUILD_TESTS=ON). Nothing here is needed by the library or the benchmark.

include(${PROJECT_SOURCE_DIR}/cmake/bcdec.cmake)
CPMAddPackage(
    NAME doctest
    GIT_REPOSITORY https://github.com/doctest/doctest
    GIT_TAG        v2.5.3
    GIT_SHALLOW    ON
    GIT_PROGRESS   TRUE
    DOWNLOAD_ONLY YES
)

add_executable(slop_tests "slop_tests.cpp")
set_project_warnings(slop_tests)
slop_use_cxx26(slop_tests)
target_link_libraries(slop_tests PRIVATE slop::encoder slop_bcdec)
target_include_directories(slop_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_compile_definitions(slop_tests PRIVATE NOMINMAX)
add_test(NAME slop_tests COMMAND slop_tests)

# The BC1-BC3 colour and BC4/BC5 channel kernels through the library's internal entry points (src/bc1.hpp,
# src/bc4.hpp): every instruction set the CPU has must give the same bytes, whatever the other blocks of a call.
add_executable(slop_kernel_tests "kernel_tests.cpp")
set_project_warnings(slop_kernel_tests)
slop_use_cxx26(slop_kernel_tests)
target_link_libraries(slop_kernel_tests PRIVATE slop_encoder_objects)
target_include_directories(slop_kernel_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(slop_kernel_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_compile_definitions(slop_kernel_tests PRIVATE NOMINMAX)
add_test(NAME slop_kernel_tests COMMAND slop_kernel_tests)
# The channel kernel's byte judge against its 16-bit judge, compiled per instruction set with the kernels' own flags
# (bc4_judge.hpp); only where each kernel file has flags of its own.
if(SLOP_KERNELS_X86 AND SLOP_KERNEL_OWN_FLAGS)
    foreach(isa IN LISTS SLOP_KERNEL_ISAS)
        target_sources(slop_kernel_tests PRIVATE "bc4_judge_${isa}.cpp")
        set_source_files_properties("bc4_judge_${isa}.cpp" PROPERTIES COMPILE_OPTIONS "${_slop_flags_${isa}}")
    endforeach()
    target_link_libraries(slop_kernel_tests PRIVATE slop_xsimd)
    target_compile_definitions(slop_kernel_tests PRIVATE SLOP_JUDGE_TESTS=1 ${SLOP_KERNEL_DEFINITIONS})
endif()

# The CUDA encoders against the CPU encoder; skipped (exit code 77) on a machine without a CUDA device.
if(SLOP_CUDA)
    add_executable(slop_cuda_tests "cuda_tests.cpp" "cuda_bc23_tests.cpp" "cuda_bc45_tests.cpp" "cuda_bc6h_tests.cpp"
        "cuda_bc7_tests.cpp")
    set_project_warnings(slop_cuda_tests)
    slop_use_cxx26(slop_cuda_tests)
    target_link_libraries(slop_cuda_tests PRIVATE slop::encoder_cuda slop_encoder_objects CUDA::cudart_static)
    target_include_directories(slop_cuda_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_include_directories(slop_cuda_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}" ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(slop_cuda_tests PRIVATE NOMINMAX)
    # An entry per format, so that ctest -j runs them side by side; the test cases' names start with it.
    foreach(format IN ITEMS BC1 BC2 BC4 BC6H BC7)
        add_test(NAME slop_cuda_tests_${format} COMMAND slop_cuda_tests "--test-case=${format}*")
        set_tests_properties(slop_cuda_tests_${format} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

# The BC6H format and encoder through the library's internal entry points (src/bc6h.hpp), checked against bcdec.
add_executable(slop_bc6h_tests "bc6h_tests.cpp")
set_project_warnings(slop_bc6h_tests)
slop_use_cxx26(slop_bc6h_tests)
target_link_libraries(slop_bc6h_tests PRIVATE slop_encoder_objects slop_bcdec)
target_include_directories(slop_bc6h_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(slop_bc6h_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_compile_definitions(slop_bc6h_tests PRIVATE NOMINMAX)
add_test(NAME slop_bc6h_tests COMMAND slop_bc6h_tests)

add_executable(slop_bc7_tests "bc7_tests.cpp")
set_project_warnings(slop_bc7_tests)
slop_use_cxx26(slop_bc7_tests)
target_link_libraries(slop_bc7_tests PRIVATE slop_encoder_objects slop_bcdec)
target_include_directories(slop_bc7_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(slop_bc7_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_compile_definitions(slop_bc7_tests PRIVATE NOMINMAX)
add_test(NAME slop_bc7_tests COMMAND slop_bc7_tests)

# slop::decode against bcdec, every format bit for bit (BC3's alpha against bcdec's precise BC4 path), and every
# decode kernel against the scalar decoder.
add_executable(slop_decode_tests "decode_tests.cpp")
set_project_warnings(slop_decode_tests)
slop_use_cxx26(slop_decode_tests)
target_link_libraries(slop_decode_tests PRIVATE slop_encoder_objects slop_bcdec)
target_include_directories(slop_decode_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(slop_decode_tests SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_compile_definitions(slop_decode_tests PRIVATE NOMINMAX)
add_test(NAME slop_decode_tests COMMAND slop_decode_tests)

# The kernel objects compiled with their own instruction-set flags must share no function compiled above the x86-64
# baseline: the linker keeps one copy of such a function for the whole program (check_kernel_objects.cmake).
if(SLOP_KERNEL_OWN_FLAGS)
    get_filename_component(_slop_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(SLOP_LLVM_NM NAMES llvm-nm HINTS "${_slop_compiler_dir}")
    find_program(SLOP_LLVM_OBJDUMP NAMES llvm-objdump HINTS "${_slop_compiler_dir}")
    if(SLOP_LLVM_NM AND SLOP_LLVM_OBJDUMP)
        add_test(NAME slop_kernel_objects COMMAND "${CMAKE_COMMAND}" "-DNM=${SLOP_LLVM_NM}" "-DOBJDUMP=${SLOP_LLVM_OBJDUMP}"
            "-DOBJECTS=$<JOIN:$<TARGET_OBJECTS:slop_encoder_objects>,|>" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_kernel_objects.cmake")
    else()
        message(WARNING "No llvm-nm and llvm-objdump: the test slop_kernel_objects is not run.")
    endif()
endif()

# The public headers must compile as plain C++20, with nothing newer and no extensions.
add_executable(slop_api_cxx20 "api_cxx20.cpp")
set_target_properties(slop_api_cxx20 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
set_project_warnings(slop_api_cxx20)
target_link_libraries(slop_api_cxx20 PRIVATE slop::encoder)
add_test(NAME api_cxx20 COMMAND slop_api_cxx20)
