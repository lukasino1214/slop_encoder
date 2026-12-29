# The CUDA encoders (slop::encoder_cuda; include/slop/gpu.hpp): optional, and off where there is no nvcc. The library itself
# (slop::encoder) never needs CUDA.
#
#   SLOP_CUDA                  builds it. The default is on when slop_encoder is the top-level project and nvcc works.
#   CMAKE_CUDA_ARCHITECTURES   the GPUs to compile for. The default is the ones in this machine ("native"); for a binary
#                              that runs elsewhere name them, e.g. "75;80;86;89".
#
# On Windows nvcc compiles the host half of a .cu file with cl.exe, whatever compiles the C++: the clang-cl toolchain sets
# CMAKE_CUDA_HOST_COMPILER for that.

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA GPU architectures")
endif()

# nvcc from the CUDA installer when it is not on PATH. By the environment, as check_language takes a set
# CMAKE_CUDA_COMPILER for one that works.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND (PROJECT_IS_TOP_LEVEL OR SLOP_CUDA))
    find_program(SLOP_NVCC nvcc HINTS ENV CUDA_PATH PATH_SUFFIXES bin)
    if(SLOP_NVCC)
        set(ENV{CUDACXX} "${SLOP_NVCC}")
    endif()
endif()

set(_slop_cuda_default OFF)
if(NOT DEFINED SLOP_CUDA AND PROJECT_IS_TOP_LEVEL)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        set(_slop_cuda_default ON)
    else()
        message(STATUS "No working CUDA compiler: slop_encoder_cuda is not built (SLOP_CUDA=OFF)")
        unset(CMAKE_CUDA_COMPILER CACHE)  # so that SLOP_CUDA=ON looks again
    endif()
endif()
option(SLOP_CUDA "Build the CUDA encoders, BC1 to BC7 (slop::encoder_cuda)" ${_slop_cuda_default})
if(NOT SLOP_CUDA)
    return()
endif()

enable_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    message(FATAL_ERROR "SLOP_CUDA needs NVIDIA's nvcc as the CUDA compiler (found ${CMAKE_CUDA_COMPILER_ID})")
endif()
find_package(CUDAToolkit REQUIRED)

add_library(slop_encoder_cuda "src/cuda/encoder.cu" "src/cuda/bc1_cuda.cu" "src/cuda/bc23_cuda.cu" "src/cuda/bc4_cuda.cu"
    "src/cuda/bc6h_cuda.cu" "src/cuda/bc6h_uf16.cu" "src/cuda/bc6h_uf16_weighted.cu" "src/cuda/bc6h_sf16.cu" "src/cuda/bc6h_sf16_weighted.cu"
    "src/cuda/bc7_cuda.cu" "src/cuda/bc7_unit_steps.cu" "src/cuda/bc7_unit_refine.cu" "src/cuda/bc7_unit_climb.cu"
    "src/cuda/bc7_weighted_steps.cu" "src/cuda/bc7_weighted_refine.cu" "src/cuda/bc7_weighted_climb.cu")
add_library(slop::encoder_cuda ALIAS slop_encoder_cuda)
set_target_properties(slop_encoder_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Static
    EXPORT_NAME encoder_cuda VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
target_include_directories(slop_encoder_cuda PRIVATE "src")
target_link_libraries(slop_encoder_cuda PUBLIC slop::encoder PRIVATE CUDA::cudart_static)
get_target_property(_slop_cuda_type slop_encoder_cuda TYPE)
if(_slop_cuda_type STREQUAL "SHARED_LIBRARY")
    # A shared slop::encoder exports only the public interface, and these encoders also use its internals (src/*.hpp): they
    # get their own copy of its objects.
    target_link_libraries(slop_encoder_cuda PRIVATE "$<BUILD_INTERFACE:slop_encoder_objects>")
    set_target_properties(slop_encoder_cuda PROPERTIES CUDA_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
    target_compile_definitions(slop_encoder_cuda PRIVATE SLOP_BUILDING)
endif()
# The floats must round as the CPU kernels' do (src/bc1_kernel.hpp, bc6h_kernel.hpp, bc7_kernel.hpp): every multiply and add on
# its own, IEEE division and square root, denormals kept. The encoder fuses by hand only where every value is an exact integer.
target_compile_options(slop_encoder_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;-expt-relaxed-constexpr>")
if(MSVC)
    target_compile_options(slop_encoder_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3;-Xcompiler=/permissive-;-Xcompiler=/Zc:preprocessor>")
else()
    target_compile_options(slop_encoder_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>")
endif()
